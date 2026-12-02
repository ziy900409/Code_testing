"""Researcher-selected heading-frame metric: finger displacement on the mouse. New sealed research stage only.

Primary: all selected trials, M2 rigid-filled from M1/M3/M4 where occluded, raw mm².
Sensitivity: available-trial means, excluding Cortex:S10, log area. Formal global results are never altered.
"""
import argparse
import gc
import html
from pathlib import Path
import traceback
import warnings

import ezc3d
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from dispersion_statistics import subject_condition_table, condition_anova, paired_comparisons
from heading_analysis import rigid_fill, cousineau_morey
from mouse_frame_dispersion import cluster_window, analyse_mouse_frames
from reproduction_io import (REPO, ReproductionError, dump, load, new_archive, provenance, seal, sha,
                             snapshot, source, verify_archive)
from reproduction_synthetic import jsonable
from task_dispersion_run import TASKS, historical_config
from timing import SampleAxis, interval

CONDITIONS = ('I', 'B', 'HS', 'DA')
ROLES = (('M1', 'MOS1'), ('M2', 'MOS2'), ('M3', 'MOS3'), ('M4', 'MOS4'))
EXCLUDED_SUBJECT = 'Cortex:S10'
ANALYSES = (('primary', 'Primary: all trials, M2 rigid fill, mm²'),
            ('available_trials', 'Sensitivity: available-trial means (no fill), mm²'),
            ('exclude_S10', 'Sensitivity: exclude Cortex:S10, mm²'),
            ('log_area', 'Sensitivity: mean of log(area) per cell'))


def locate(c, job):
    labels = list(c['parameters']['POINT']['LABELS']['value'])
    found = {}
    for role, native in ROLES:
        hits = [i for i, s in enumerate(labels) if s.split(':')[-1] in (role, native)]
        if len(hits) > 1:
            raise ReproductionError('MOUSE_MARKER_AMBIGUOUS')
        found[role] = hits[0] if hits else None
    if any(found[r] is None for r in ('M1', 'M2', 'M3')):
        raise ReproductionError('MOUSE_MARKER_ABSENT')
    if found['M2'] != job['marker_indices'][0]:
        raise ReproductionError('M2_INDEX_DIFFERS_FROM_FORMAL_LINEAGE')
    return found, job['marker_indices'][1]


def invalid_mask(points, residuals):
    return ~np.isfinite(points).all(axis=-1) | ~np.isfinite(residuals) | (residuals < 0)


def analyse_job(root, job, config, prior, out):
    path = source(root, job['path'])
    if sha(path) != job['sha256']:
        raise ReproductionError('INPUT_HASH_CHANGED')
    c = ezc3d.c3d(str(path))
    found, finger = locate(c, job)
    order = [found['M1'], found['M2'], found['M3'], finger] + ([found['M4']] if found['M4'] is not None else [])
    points = c['data']['points'][:3, order, :].transpose(2, 1, 0).copy()
    residuals = c['data']['meta_points']['residuals'][0, order, :].T.copy()
    del c
    fs, start = job['fs'], job['start_1based']
    lo, hi = interval(SampleAxis(fs, len(points)), (start - 1) / fs, (start - 1) / fs + config['seconds'])
    if [lo, hi] != job['raw_indices']:
        raise ReproductionError('WINDOW_DIFFERS_FROM_FORMAL')
    bad = invalid_mask(points[lo:hi], residuals[lo:hi])
    if bad[:, 3].any():
        raise ReproductionError('FINGER_INVALID_IN_WINDOW')
    fill = dict(filled_frames=0)
    if bad[:, 1].any():
        if points.shape[1] < 5 or bad[:, [0, 2, 4]].any():
            raise ReproductionError('RIGID_FILL_ANCHORS_UNAVAILABLE')
        window = points[lo:hi]
        filled, fill = rigid_fill(window[:, 1], window[:, [0, 2, 4]], bad[:, 1])
        points[lo:hi, 1] = filled
        residuals[lo:hi, 1] = np.where(bad[:, 1], 0.0, residuals[lo:hi, 1])
    w = cluster_window(points[:, :4], residuals[:, :4], fs, start, config['seconds'])
    r = analyse_mouse_frames(w, fs, config['filter'], config['ellipse'])
    if fill['filled_frames'] == 0:
        if job['trial'] not in prior or not np.isclose(r['heading_area'], prior[job['trial']], rtol=1e-12, atol=0):
            raise ReproductionError('HEADING_AREA_DIFFERS_FROM_PRIOR_STAGE')
    noise = None
    if points.shape[1] == 5 and not bad[:, 4].any():
        n = analyse_mouse_frames(cluster_window(points[:, [0, 1, 2, 4]], residuals[:, [0, 1, 2, 4]], fs, start,
                                                config['seconds']), fs, config['filter'], config['ellipse'])
        noise = n['heading_area']
    record = dict(subject=job['subject'], system=job['system'], task=job['task'], condition=job['condition'],
                  capture_trial=job['capture_trial'], trial=job['trial'], formal_status=job['status'],
                  heading_area=r['heading_area'], global_area=r['global_area'], noise_floor_area=noise,
                  filled=fill['filled_frames'] > 0, fill=fill, raw_indices=[lo, hi],
                  lineage=dict(path=job['path'], sha256=job['sha256'], fs=fs, start_1based=start,
                               indices=order, roles=['M1', 'M2', 'M3', 'R.M.Finger1'] + (['M4'] if len(order) == 5 else [])))
    folder = out / 'trials' / job['trial']
    folder.mkdir(parents=True)
    np.savez_compressed(folder / 'heading.npz', raw=w['raw'], filtered=r['filtered'], heading_theta=r['heading_theta'],
                        heading_xy=r['heading_xy'], filled_mask=bad[:, 1] if fill['filled_frames'] else np.zeros(hi - lo, bool))
    dump(folder / 'metric.json', jsonable(record))
    return record


def as_metric(row, value):
    return dict(subject=row['subject'], condition=row['condition'], trial=row['trial'], task=row['task'],
                metric='heading_ellipse_area', unit='mm^2', method='heading_frame_researcher_selected',
                status='SUCCESS', lineage=row['lineage'], value=float(value))


def analysis_inputs(name, rows, expected):
    if name == 'primary':
        return [as_metric(r, r['heading_area']) for r in rows], expected
    if name == 'available_trials':
        kept = [r for r in rows if not r['filled']]
        if len(kept) == len(rows):
            return None, None
        keys = {(r['subject'], r['condition'], r['trial']) for r in kept}
        return [as_metric(r, r['heading_area']) for r in kept], [e for e in expected if (e['subject'], e['condition'], e['trial']) in keys]
    if name == 'exclude_S10':
        return ([as_metric(r, r['heading_area']) for r in rows if r['subject'] != EXCLUDED_SUBJECT],
                [e for e in expected if e['subject'] != EXCLUDED_SUBJECT])
    if name == 'log_area':
        return [as_metric(r, np.log(r['heading_area'])) for r in rows], expected
    raise ValueError(name)


def describe(table):
    m = table['matrix']
    means, half = cousineau_morey(m)
    return [dict(condition=c, n=len(m), mean=float(means[j]), sd=float(np.std(m[:, j], ddof=1)),
                 median=float(np.median(m[:, j])), q1=float(np.quantile(m[:, j], .25)), q3=float(np.quantile(m[:, j], .75)),
                 cm_ci_low=float(means[j] - half[j]), cm_ci_high=float(means[j] + half[j]))
            for j, c in enumerate(table['conditions'])]


def paired_figure(results, noise):
    fig = Figure(figsize=(12, 4.8), layout='constrained')
    axes = fig.subplots(1, len(TASKS))
    x = np.arange(4)
    for ax, task in zip(axes, TASKS):
        res = results.get((task, 'primary'))
        if res is None:
            ax.text(.5, .5, 'Statistics blocked', ha='center', transform=ax.transAxes)
            continue
        table, desc = res['table'], res['describe']
        if noise.get(task) is not None:
            ax.axhspan(0, noise[task], color='#BBBBBB', alpha=.45, lw=0, label='Rigid-marker noise floor (95th pct)')
        for values in table['matrix']:
            ax.plot(x, values, '-o', color='#888888', alpha=.45, lw=.8, ms=3)
        means = [d['mean'] for d in desc]
        err = [[d['mean'] - d['cm_ci_low'] for d in desc], [d['cm_ci_high'] - d['mean'] for d in desc]]
        ax.errorbar(x + .08, means, yerr=err, fmt='D', color='#0B3C8C', ms=7, capsize=5, lw=1.8, label='Mean ± within-subject 95% CI', zorder=5)
        ax.set_xticks(x, table['conditions'])
        ax.set(title=f'{task} (n={len(table["subjects"])})', xlabel='Condition', ylabel='Finger-on-mouse ellipse area (mm²)')
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, loc='upper right')
    fig.suptitle('Finger displacement on the mouse (heading frame): grey lines = subjects')
    return fig


def contrast_figure(results):
    fig = Figure(figsize=(12, 4.2), layout='constrained')
    axes = fig.subplots(1, len(TASKS))
    for ax, task in zip(axes, TASKS):
        res = results.get((task, 'primary'))
        if res is None:
            ax.text(.5, .5, 'Statistics blocked', ha='center', transform=ax.transAxes)
            continue
        cs = res['contrasts']
        y = np.arange(len(cs))[::-1]
        for yi, c in zip(y, cs):
            lo, hi = c['simultaneous_ci']
            color = '#C0392B' if c['p_bonf'] < .05 else '#0B3C8C'
            ax.plot([lo, hi], [yi, yi], color=color, lw=2)
            ax.plot(c['mean_difference'], yi, 'o', color=color, ms=6)
        ax.axvline(0, color='#777777', lw=.8, ls='--')
        ax.set_yticks(y, [f"{c['A']} − {c['B']}" for c in cs])
        ax.set(title=task, xlabel='Mean paired difference (mm²) with Bonferroni 95% CI')
    fig.suptitle('Pairwise condition differences (red = p_bonf < .05)')
    return fig


def fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ''
    if isinstance(v, (float, np.floating)):
        return f'{v:.4g}'
    return html.escape(str(v))


def html_table(rows):
    frame = pd.DataFrame(rows)
    head = ''.join(f'<th>{html.escape(str(c))}</th>' for c in frame.columns)
    body = ''.join('<tr>' + ''.join(f'<td>{fmt(v)}</td>' for v in row) + '</tr>' for row in frame.itertuples(index=False))
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def anova_row(task, name, label, res):
    if res is None:
        return dict(task=task, analysis=label, status='NOT_APPLICABLE (no filled trials)')
    if 'error' in res:
        return dict(task=task, analysis=label, status='BLOCKED: ' + res['error'])
    e, err = res['anova']['table'][0], res['anova']['table'][1]
    best = min(res['contrasts'], key=lambda c: c['p_bonf'])
    return dict(task=task, analysis=label, n=len(res['table']['subjects']), F=e['F'], df1=e['DF'], df2=err['DF'],
                eps=e.get('eps'), p=e[res['anova']['selected_p']], p_kind=res['anova']['selected_p'], ng2=e['ng2'],
                smallest_p_bonf=best['p_bonf'], pair=f"{best['A']}−{best['B']}")


def report(out, rows, results, failures, noise):
    filled = [r for r in rows if r['filled']]
    parts = ['<h1>手指在滑鼠上的位移（heading 座標）</h1>',
             '<p>研究者選定研究量：M2−手指水平向量轉入滑鼠 heading 座標後的 20 秒 covariance 橢圓面積。'
             '20 秒窗、濾波、係數、試次等權平均、rm-ANOVA（auto GG）與六對 Bonferroni 比較沿用正式設定；條件順序 I, B, HS, DA。'
             '方法狀態：<b>RESEARCHER_SELECTED_METRIC_PROVISIONAL_METHOD</b>。正式全域結果未改。</p>',
             f'<p>試次：{len(rows)} 完成、{len(failures)} 失敗；剛體補 M2 的試次 {len(filled)} 個。</p>']
    if filled:
        parts += ['<h2>剛體補值紀錄</h2>', html_table([dict(subject=r['subject'], task=r['task'], condition=r['condition'],
                  capture=r['capture_trial'], filled_frames=r['fill']['filled_frames'], longest_gap=r['fill']['longest_gap'],
                  rigidity_rms_mm=r['fill']['rigidity_rms'], rigidity_max_mm=r['fill']['rigidity_max'],
                  heading_area=r['heading_area']) for r in filled])]
    parts += ['<h2>主圖</h2><img src="paired_conditions.png"><img src="pairwise_differences.png">']
    for task in TASKS:
        res = results.get((task, 'primary'))
        parts.append(f'<h2>{task}（主分析）</h2>')
        if res is None or 'error' in res:
            parts.append('<p>主分析被阻擋：' + html.escape(str(res and res.get('error'))) + '</p>')
            continue
        parts += ['<h3>各條件（個體平均的描述；CI 為受試者內 Cousineau–Morey 95%）</h3>', html_table(res['describe']),
                  '<h3>六對比較（Bonferroni ×6，同時 95% CI）</h3>',
                  html_table([dict(pair=f"{c['A']}−{c['B']}", mean_difference=c['mean_difference'], ci_low=c['simultaneous_ci'][0],
                                   ci_high=c['simultaneous_ci'][1], t=c['t'], df=c['df'], p_unc=c['p_unc'], p_bonf=c['p_bonf'],
                                   dz=c['paired_dz']) for c in res['contrasts']])]
        if noise.get(task) is not None:
            parts.append(f'<p>剛性標記雜訊底限（M2−M4，未補值試次）第 95 百分位：{noise[task]:.3g} mm²；不含手指皮膚標記的軟組織誤差。</p>')
    parts += ['<h2>ANOVA 與敏感度分析總表</h2>',
              html_table([anova_row(task, name, label, results.get((task, name))) for task in TASKS for name, label in ANALYSES])]
    parts.append('<h2>判定界線</h2><p>heading 面積包含手指在滑鼠上的位移與手指標記軟組織誤差，本資料無法分離兩者。'
                 'log 尺度與補值規則是研究者看過初步結果後選定，已照實記錄。面積大小與表現優劣的關係需另有任務依據。</p>')
    style = ('body{font-family:Arial,sans-serif;max-width:1400px;margin:30px;line-height:1.55}table{border-collapse:collapse;font-size:12px;margin:8px 0}'
             'td,th{border:1px solid #ccc;padding:4px 6px;text-align:right}img{max-width:100%;display:block;margin:10px 0}')
    (out / 'REPORT.html').write_text(f'<!doctype html><meta charset="utf-8"><title>Heading-frame analysis</title><style>{style}</style>'
                                     + ''.join(parts), encoding='utf-8', newline='\n')


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--batch', required=True, type=Path)
    p.add_argument('--batch-seal-sha256', required=True)
    p.add_argument('--prior-stage', required=True, type=Path)
    p.add_argument('--prior-seal-sha256', required=True)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args(argv)
    root = a.data_root.absolute()
    try:
        if root.resolve().is_relative_to(REPO) or REPO.is_relative_to(root.resolve()):
            raise ReproductionError('SEPARATE_RESEARCH_ROOT_REQUIRED')
        batch = source(root, str(a.batch.absolute().relative_to(root)))
        prior_stage = source(root, str(a.prior_stage.absolute().relative_to(root)))
        out = new_archive(root, a.output)
    except Exception:
        print('REJECTED_BEFORE_START')
        return 2
    try:
        verify_archive(batch, a.batch_seal_sha256)
        verify_archive(prior_stage, a.prior_seal_sha256)
        code = provenance()
        config = load(batch / 'run.json')['config']
        if config != historical_config():
            raise ReproductionError('METHOD_CONFIG_DIFFERS_FROM_FIXED_PROTOCOL')
        prior = {r['trial']: r['heading_area'] for r in load(prior_stage / 'trial_comparison.json')}
        jobs = [j for j in load(batch / 'jobs.json') if j['task'] in TASKS and j['selected']]
        before = {n: snapshot(source(root, n)) for n in sorted({j['path'] for j in jobs if 'path' in j})}
        rows, failures = [], []
        for number, job in enumerate(jobs, 1):
            try:
                if job['status'] not in ('SUCCESS', 'CALCULATION_FAILED') or 'raw_indices' not in job:
                    raise ReproductionError('NOT_READY_IN_FORMAL_PREFLIGHT:' + job['status'])
                rows.append(analyse_job(root, job, config, prior, out))
            except Exception as exc:
                failures.append(dict(trial=job['trial'], subject=job['subject'], task=job['task'], condition=job['condition'],
                                     reason=getattr(exc, 'code', 'HEADING_EXCEPTION'), detail=traceback.format_exc()))
            if number % 48 == 0:
                gc.collect()
                print('TRIAL_STATUS_CHECKPOINT', flush=True)
        dump(out / 'trial_failures.json', failures)
        dump(out / 'trials.json', jsonable(rows))
        pd.DataFrame([{k: v for k, v in r.items() if k not in ('fill', 'lineage', 'raw_indices')} for r in rows]) \
            .to_csv(out / 'trials.csv', index=False, encoding='utf-8-sig')
        noise = {}
        for task in TASKS:
            values = [r['noise_floor_area'] for r in rows if r['task'] == task and not r['filled'] and r['noise_floor_area'] is not None]
            noise[task] = float(np.quantile(values, .95)) if values else None
        results, summary = {}, []
        for task in TASKS:
            expected = [j for j in jobs if j['task'] == task]
            task_rows = [r for r in rows if r['task'] == task]
            for name, label in ANALYSES:
                records, exp = analysis_inputs(name, task_rows, expected)
                if records is None:
                    results[(task, name)] = None
                    continue
                folder = out / task / name
                try:
                    table = subject_condition_table(records, exp)
                    if table['conditions'] != list(CONDITIONS):
                        raise ReproductionError('CONDITION_ORDER_CHANGED')
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        aov = condition_anova(table['matrix'], table['conditions'], config['correction'])
                        contrasts = paired_comparisons(table['matrix'], table['conditions'], config['confidence'],
                                                       config['adjustment'], config['family_size'])
                    res = dict(table=table, anova=aov, contrasts=contrasts, describe=describe(table),
                               warnings=[str(w.message) for w in caught])
                    folder.mkdir(parents=True)
                    for key in ('table', 'anova', 'contrasts', 'describe', 'warnings'):
                        dump(folder / f'{key}.json', jsonable(res[key]))
                except Exception as exc:
                    res = dict(error=getattr(exc, 'code', 'STATISTICS_EXCEPTION'), detail=traceback.format_exc())
                results[(task, name)] = res
                summary.append(anova_row(task, name, label, res))
        dump(out / 'statistics_summary.json', jsonable(summary))
        for name, maker in (('paired_conditions.png', lambda: paired_figure(results, noise)),
                            ('pairwise_differences.png', lambda: contrast_figure(results))):
            fig = maker()
            fig.savefig(out / name, dpi=170)
            fig.savefig(out / name.replace('.png', '.pdf'))
            fig.clear()
        report(out, rows, results, failures, noise)
        after = {n: snapshot(source(root, n)) for n in before}
        verify_archive(batch, a.batch_seal_sha256)
        verify_archive(prior_stage, a.prior_seal_sha256)
        if after != before or provenance()['tools'] != code['tools']:
            raise ReproductionError('SOURCE_OR_TOOL_CHANGED_DURING_RUN')
        dump(out / 'run.json', dict(provenance=code, config=config, conditions=list(CONDITIONS),
             prior_batch=dict(path=batch.relative_to(root).as_posix(), seal_sha256=a.batch_seal_sha256),
             prior_stage=dict(path=prior_stage.relative_to(root).as_posix(), seal_sha256=a.prior_seal_sha256),
             source_snapshots=before, source_snapshots_after=after, trials=len(rows), trial_failures=len(failures),
             filled_trials=sum(r['filled'] for r in rows), noise_floor_p95=noise,
             decisions=dict(metric='heading-frame finger-on-mouse ellipse area', fill='rigid M2 from M1/M3/M4 (primary)',
                            sensitivity=[n for n, _ in ANALYSES[1:]], scale='raw mm² primary; log sensitivity',
                            decided_after_viewing_preliminary_results=True),
             method_judge='RESEARCHER_SELECTED_METRIC_PROVISIONAL_METHOD'))
        seal(out)
        print('HEADING_ANALYSIS_STAGE_SEALED')
        return 0
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_STAGE')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
