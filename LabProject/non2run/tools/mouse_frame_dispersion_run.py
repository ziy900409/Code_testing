"""Re-run the 20-second dispersion analysis in mouse-following coordinates. Diagnostic only.

Reads the sealed formal batch and the original C3D files; writes one new sealed research stage.
The formal global-XY results, inclusion and statistics are recomputed only as a cross-check and never altered.
"""
import argparse
import gc
import html
import json
from pathlib import Path
import traceback
import warnings

import ezc3d
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pingouin as pg

from dispersion_statistics import subject_condition_table, condition_anova, paired_comparisons
from mouse_frame_dispersion import cluster_window, analyse_mouse_frames
from reproduction_io import (REPO, ReproductionError, dump, load, new_archive, provenance, seal, sha,
                             snapshot, source, verify_archive)
from reproduction_synthetic import jsonable
from task_dispersion_run import TASKS, historical_config

FAMILIES = ('global', 'heading', 'plane')
FAMILY_LABEL = dict(global_='Formal global XY', heading='Mouse heading frame (primary diagnostic)',
                    plane='Three-marker plane frame (comparison diagnostic)')
METRIC = dict(global_='historical_ellipse_area', heading='mouse_heading_ellipse_area', plane='mouse_plane_ellipse_area')
MOUSE_ROLES = (('M1', 'MOS1'), ('M2', 'MOS2'), ('M3', 'MOS3'))
CONDITIONS = ('I', 'B', 'HS', 'DA')
COLORS = dict(I='#0072B2', B='#D55E00', HS='#009E73', DA='#CC79A7')


def key(family):
    return 'global_' if family == 'global' else family


def mouse_indices(c, formal):
    labels = list(c['parameters']['POINT']['LABELS']['value'])
    found = []
    for role, native in MOUSE_ROLES:
        hits = [i for i, s in enumerate(labels) if s.split(':')[-1] in (role, native)]
        if len(hits) != 1:
            raise ReproductionError('MOUSE_MARKER_ABSENT_OR_AMBIGUOUS')
        found.append(hits[0])
    if found[1] != formal['lineage']['indices'][0]:
        raise ReproductionError('M2_INDEX_DIFFERS_FROM_FORMAL_LINEAGE')
    return found + [formal['lineage']['indices'][1]], [labels[i] for i in found]


def analyse_trial(root, formal, config, out):
    lineage = formal['lineage']
    path = source(root, lineage['path'])
    if sha(path) != lineage['sha256']:
        raise ReproductionError('INPUT_HASH_CHANGED')
    c = ezc3d.c3d(str(path))
    indices, mouse_labels = mouse_indices(c, formal)
    points = c['data']['points'][:3, indices, :].transpose(2, 1, 0).copy()
    residuals = c['data']['meta_points']['residuals'][0, indices, :].T.copy()
    del c
    window = cluster_window(points, residuals, lineage['fs'], lineage['start_1based'], config['seconds'])
    if window['raw_indices'] != formal['raw_indices']:
        raise ReproductionError('WINDOW_DIFFERS_FROM_FORMAL')
    r = analyse_mouse_frames(window, lineage['fs'], config['filter'], config['ellipse'])
    if not np.isclose(r['global_area'], formal['value'], rtol=1e-9, atol=0):
        raise ReproductionError('GLOBAL_AREA_DIFFERS_FROM_FORMAL')
    theta_deg = np.degrees(r['heading_theta'])
    raw_mouse = window['raw'][:, :3]
    distances = {f'{a}-{b}': float(np.median(np.linalg.norm(raw_mouse[:, i] - raw_mouse[:, j], axis=1)))
                 for (i, a), (j, b) in [((0, 'M1'), (1, 'M2')), ((0, 'M1'), (2, 'M3')), ((1, 'M2'), (2, 'M3'))]}
    record = dict(subject=formal['subject'], system=formal['system'], task=formal['task'], condition=formal['condition'],
        capture_trial=formal['capture_trial'], trial=formal['trial'],
        global_area=r['global_area'], formal_archived_area=formal['value'],
        heading_area=r['heading_area'], plane_area=r['plane_area'],
        heading_over_global=r['heading_area'] / r['global_area'], plane_over_global=r['plane_area'] / r['global_area'],
        yaw_range_deg=float(np.ptp(theta_deg)), yaw_sd_deg=float(np.std(theta_deg, ddof=1)),
        plane_normal_abs_z_median=float(np.median(r['plane_normal_abs_z'])),
        plane_normal_abs_z_min=float(np.min(r['plane_normal_abs_z'])),
        plane_tilt_deg_median=float(np.degrees(np.arccos(np.clip(np.median(r['plane_normal_abs_z']), -1, 1)))),
        finger_minus_m2_z_median=float(-np.median(r['relative_xyz'][:, 2])),
        **{'median_distance_' + k: v for k, v in distances.items()},
        mouse_labels=mouse_labels, mouse_indices=indices[:3], raw_indices=window['raw_indices'],
        n_samples=len(r['global_xy']), source=lineage)
    folder = out / 'trials' / formal['trial']
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder / 'frames.npz', raw=window['raw'], residuals=window['residuals'], times=window['times'],
        filtered=r['filtered'], relative_xyz=r['relative_xyz'], heading_theta=r['heading_theta'],
        global_xy=r['global_xy'], heading_xy=r['heading_xy'], plane_xyz=r['plane_xyz'], plane_normal=r['plane_normal'])
    dump(folder / 'metric.json', jsonable(record))
    return record, r


def family_records(formal_metrics, rows, family):
    by_trial = {r['trial']: r for r in rows}
    result = []
    for m in formal_metrics:
        if m['trial'] not in by_trial:
            continue
        item = dict(m)
        if family != 'global':
            item.update(metric=METRIC[key(family)], method='mouse_frame_diagnostic_' + family,
                        value=by_trial[m['trial']][family + '_area'])
        result.append(item)
    return result


def run_statistics(records, expected, config, folder):
    table = subject_condition_table(records, expected)
    folder.mkdir(parents=True)
    dump(folder / 'subject_condition.json', jsonable(table))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        aov = condition_anova(table['matrix'], table['conditions'], config['correction'])
        contrasts = paired_comparisons(table['matrix'], table['conditions'], config['confidence'],
                                       config['adjustment'], config['family_size'])
        frame = pd.DataFrame(table['matrix'], columns=table['conditions']).assign(subject=table['subjects'])
        long = frame.melt(id_vars='subject', var_name='condition', value_name='value')
        historical = pg.pairwise_tests(data=long, dv='value', within='condition', subject='subject', padjust='bonf')
    dump(folder / 'anova.json', aov)
    dump(folder / 'contrasts.json', contrasts)
    historical.to_csv(folder / 'historical_pairwise.csv', index=False, encoding='utf-8-sig')
    dump(folder / 'warnings.json', [str(w.message) for w in caught])
    return table, aov, contrasts


def paired_figure(tables, task):
    fig = Figure(figsize=(15, 4.2), layout='constrained')
    axes = fig.subplots(1, len(tables))
    x = np.arange(4)
    for ax, (family, table) in zip(axes, tables.items()):
        for values in table['matrix']:
            ax.plot(x, values, 'o-', alpha=.55, linewidth=.7, markersize=3)
        ax.set_xticks(x, table['conditions'])
        ax.set(title=FAMILY_LABEL[key(family)], xlabel='Condition', ylabel='Mean trial ellipse area (mm²)')
    fig.suptitle(f'{task}: subject means per condition (lines = subjects)')
    return fig


def scatter_figure(frame, task):
    part = frame[frame.task == task]
    fig = Figure(figsize=(11, 5), layout='constrained')
    axes = fig.subplots(1, 2)
    for ax, family in zip(axes, ('heading', 'plane')):
        for condition in CONDITIONS:
            sub = part[part.condition == condition]
            ax.scatter(sub.global_area, sub[family + '_area'], s=14, alpha=.75, color=COLORS[condition], label=condition)
        lim = [0, max(part.global_area.max(), part[family + '_area'].max()) * 1.05]
        ax.plot(lim, lim, color='#999999', lw=.8, ls='--')
        ax.set(xlim=lim, ylim=lim, xlabel='Formal global XY area (mm²)', ylabel=f'{family} frame area (mm²)',
               title=FAMILY_LABEL[key(family)])
        ax.set_aspect('equal', adjustable='box')
        ax.legend(title='Condition')
    fig.suptitle(f'{task}: each trial, formal vs mouse-following coordinates (dashed = equal)')
    return fig


def tilt_figure(frame, task):
    part = frame[frame.task == task]
    pivot = part.groupby(['subject', 'condition']).plane_tilt_deg_median.median().unstack()[list(CONDITIONS)]
    fig = Figure(figsize=(6, 6), layout='constrained')
    ax = fig.subplots()
    image = ax.imshow(pivot.values, cmap='viridis', vmin=0, vmax=90)
    ax.set_xticks(range(4), pivot.columns)
    ax.set_yticks(range(len(pivot)), pivot.index)
    for (i, j), v in np.ndenumerate(pivot.values):
        ax.text(j, i, f'{v:.0f}°', ha='center', va='center', color='white' if v < 50 else 'black', fontsize=8)
    fig.colorbar(image, ax=ax, label='Marker-plane tilt from horizontal (deg)')
    ax.set_title(f'{task}: M1–M3 plane tilt (median of trials)')
    return fig


def trial_figure(record, r, title):
    fig = Figure(figsize=(15, 4.8), layout='constrained')
    axes = fig.subplots(1, 4)
    t = np.arange(len(r['global_xy'])) / record['source']['fs']
    for ax, family, xy in zip(axes[:3], FAMILIES, (r['global_xy'], r['heading_xy'], r['plane_xy'])):
        geometry = r[family + '_geometry']
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=t, cmap='viridis', s=2, rasterized=True)
        ax.plot(geometry['vertices'][:, 0], geometry['vertices'][:, 1], color='#D55E00', lw=1.2)
        ax.set(title=f'{FAMILY_LABEL[key(family)]}\narea={record[family + "_area"]:.0f} mm²', xlabel='mm', ylabel='mm')
        ax.set_aspect('equal', adjustable='box')
    fig.colorbar(sc, ax=axes[2], label='Seconds')
    ax = axes[3]
    ax.plot(t, np.degrees(r['heading_theta']), color='#0072B2', lw=.8)
    ax.set(title='Mouse yaw relative to first frame', xlabel='Seconds', ylabel='deg')
    fig.suptitle(title)
    return fig


def fmt(v, digits=4):
    if v is None:
        return ''
    if isinstance(v, (float, np.floating)):
        return f'{v:.{digits}g}'
    return html.escape(str(v))


def html_table(frame):
    head = ''.join(f'<th>{html.escape(str(c))}</th>' for c in frame.columns)
    body = ''.join('<tr>' + ''.join(f'<td>{fmt(v)}</td>' for v in row) + '</tr>' for row in frame.itertuples(index=False))
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--batch', required=True, type=Path)
    p.add_argument('--batch-seal-sha256', required=True)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--targets-json', default='[]')
    a = p.parse_args(argv)
    root = a.data_root.absolute()
    try:
        if root.resolve().is_relative_to(REPO) or REPO.is_relative_to(root.resolve()):
            raise ReproductionError('SEPARATE_RESEARCH_ROOT_REQUIRED')
        batch = source(root, str(a.batch.absolute().relative_to(root)))
        out = new_archive(root, a.output)
    except Exception:
        print('REJECTED_BEFORE_START')
        return 2
    try:
        verify_archive(batch, a.batch_seal_sha256)
        code = provenance()
        config = load(batch / 'run.json')['config']
        if config != historical_config():
            raise ReproductionError('METHOD_CONFIG_DIFFERS_FROM_FIXED_PROTOCOL')
        targets = json.loads(a.targets_json)
        dump(out / 'request.json', dict(targets=targets, instruction='Use mouse-following coordinates as a diagnostic and re-run the analysis.'))
        formal_metrics = load(batch / 'trial_metrics.json')
        jobs = load(batch / 'jobs.json')
        names = sorted({m['lineage']['path'] for m in formal_metrics})
        before = {n: snapshot(source(root, n)) for n in names}
        rows, failures, kept = [], [], {}
        target_keys = {(t['subject'], t['condition']) for t in targets}
        for number, formal in enumerate(formal_metrics, 1):
            try:
                record, r = analyse_trial(root, formal, config, out)
                rows.append(record)
                if formal['task'] == 'LargeFlick' and (formal['subject'], formal['condition']) in target_keys:
                    kept[formal['trial']] = (record, r)
                else:
                    del r
            except Exception as exc:
                failures.append(dict(trial=formal['trial'], subject=formal['subject'], task=formal['task'],
                                     condition=formal['condition'], reason=getattr(exc, 'code', 'MOUSE_FRAME_EXCEPTION'),
                                     detail=traceback.format_exc()))
            if number % 48 == 0:
                gc.collect()
                print('TRIAL_STATUS_CHECKPOINT', flush=True)
        dump(out / 'trial_failures.json', failures)
        frame = pd.DataFrame([{k: v for k, v in r.items() if k not in ('source', 'mouse_labels', 'mouse_indices', 'raw_indices')}
                              for r in rows])
        frame.to_csv(out / 'trial_comparison.csv', index=False, encoding='utf-8-sig')
        dump(out / 'trial_comparison.json', jsonable(rows))
        statistics, comparison_tables = [], {}
        for task in TASKS:
            expected = [j for j in jobs if j['task'] == task and j['selected']]
            tables = {}
            for family in FAMILIES:
                records = family_records([m for m in formal_metrics if m['task'] == task], rows, family)
                entry = dict(task=task, family=family, label=FAMILY_LABEL[key(family)], status='NOT_EXECUTED')
                try:
                    table, aov, contrasts = run_statistics(records, expected, config, out / task / family)
                    if family == 'global':
                        archived = load(batch / task / 'anova.json')
                        if json.dumps(aov, sort_keys=True) != json.dumps(archived, sort_keys=True):
                            raise ReproductionError('FORMAL_STATISTICS_NOT_REPRODUCED')
                    tables[family] = table
                    entry.update(status='SUCCESS_DIAGNOSTIC' if family != 'global' else 'SUCCESS_FORMAL_REPRODUCED',
                                 anova=aov, contrasts=contrasts, n_subjects=len(table['subjects']))
                except Exception as exc:
                    entry.update(status='STATISTICS_BLOCKED', reason=getattr(exc, 'code', 'STATISTICS_EXCEPTION'),
                                 detail=traceback.format_exc())
                statistics.append(entry)
            if len(tables) == len(FAMILIES):
                fig = paired_figure(tables, task)
                fig.savefig(out / task / 'paired_conditions_by_frame.png', dpi=160)
                fig.clear()
                comparison = []
                for i, subject in enumerate(tables['global']['subjects']):
                    for j, condition in enumerate(tables['global']['conditions']):
                        row = dict(subject=subject, condition=condition, target=(subject, condition) in target_keys)
                        for family in FAMILIES:
                            assert tables[family]['subjects'][i] == subject
                            row[family + '_mean'] = float(tables[family]['matrix'][i, j])
                            column = tables[family]['matrix'][:, j]
                            row[family + '_rank_in_condition'] = int((column > column[i]).sum() + 1)
                        comparison.append(row)
                comparison_tables[task] = pd.DataFrame(comparison)
                comparison_tables[task].to_csv(out / task / 'subject_condition_comparison.csv', index=False, encoding='utf-8-sig')
            if (frame.task == task).any():
                for name, maker in (('trial_scatter.png', scatter_figure), ('plane_tilt.png', tilt_figure)):
                    (out / task).mkdir(exist_ok=True)
                    fig = maker(frame, task)
                    fig.savefig(out / task / name, dpi=160)
                    fig.clear()
        dump(out / 'statistics.json', jsonable(statistics))
        target_folder = out / 'targets'
        target_folder.mkdir()
        for trial, (record, r) in sorted(kept.items(), key=lambda kv: (kv[1][0]['subject'], kv[1][0]['condition'], kv[1][0]['capture_trial'])):
            fig = trial_figure(record, r, f"{record['subject']} / LargeFlick / {record['condition']} / capture {record['capture_trial']}")
            fig.savefig(target_folder / (trial + '.png'), dpi=140)
            fig.clear()
        report(out, frame, statistics, comparison_tables, kept, failures, targets)
        after = {n: snapshot(source(root, n)) for n in names}
        verify_archive(batch, a.batch_seal_sha256)
        if after != before or provenance()['tools'] != code['tools']:
            raise ReproductionError('SOURCE_OR_TOOL_CHANGED_DURING_RUN')
        dump(out / 'run.json', dict(provenance=code, config=config,
            prior_batch=dict(path=batch.relative_to(root).as_posix(), seal_sha256=a.batch_seal_sha256),
            source_snapshots=before, source_snapshots_after=after, trials=len(rows), trial_failures=len(failures),
            statistics_status={f"{s['task']}/{s['family']}": s['status'] for s in statistics},
            frames=dict(heading='2-D least-squares yaw of horizontal M1-M3 projections relative to frame 0; (M2-Finger) XY rotated by -yaw.',
                        plane='cluster_basis(M1, M2, M3) applied to (M2-Finger); in-plane rows 0 and 2.'),
            formal_results_unchanged=True, method_judge='PROVISIONAL_DIAGNOSTIC_ONLY'))
        seal(out)
        print('MOUSE_FRAME_STAGE_SEALED')
        return 0
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_STAGE')
        return 1


def report(out, frame, statistics, comparison_tables, kept, failures, targets):
    parts = ['<h1>隨滑鼠轉動座標：分散面積診斷重算</h1>',
             '<p>正式指標（全域 XY 的 M2−手指橢圓面積）、20 秒窗、濾波、係數、試次等權平均、納入與統計設定全部沿用，僅改變表達座標。'
             '所有結果為 <b>PROVISIONAL_DIAGNOSTIC_ONLY</b>，不取代正式結果。</p>',
             '<ul><li><b>heading（主要診斷）</b>：以 M1–M3 水平投影逐幀求滑鼠 yaw，將 M2−手指的水平向量轉回滑鼠朝向。只移除滑鼠在桌面上的轉動。</li>'
             '<li><b>plane（對照診斷）</b>：M1 原點、M2−M1 第一軸、三點平面法向；取面內兩軸。受貼點平面傾斜影響，平面傾斜另列。</li></ul>',
             f'<p>試次：{len(frame)} 個重算完成，{len(failures)} 個失敗。每個試次的全域面積均與封存正式值核對一致（rtol 1e−9）。</p>']
    for task in TASKS:
        parts.append(f'<h2>{task}</h2>')
        rows = []
        for s in statistics:
            if s['task'] != task:
                continue
            if s['status'].startswith('SUCCESS'):
                eff = s['anova']['table'][0]
                rows.append(dict(frame=s['label'], status=s['status'], n=s['n_subjects'], F=eff['F'],
                                 df1=eff['DF'], df2=s['anova']['table'][1]['DF'], p_unc=eff['p-unc'],
                                 p_GG=eff.get('p-GG-corr'), eps=eff.get('eps'), ng2=eff['ng2']))
            else:
                rows.append(dict(frame=s['label'], status=s['status'] + ': ' + s.get('reason', '')))
        parts += ['<h3>重複量數 ANOVA（條件 I/B/HS/DA）</h3>', html_table(pd.DataFrame(rows))]
        contrast_rows = []
        for s in statistics:
            if s['task'] == task and s['status'].startswith('SUCCESS'):
                for c in s['contrasts']:
                    contrast_rows.append(dict(frame=s['family'], pair=f"{c['A']}−{c['B']}", mean_difference=c['mean_difference'],
                                              t=c['t'], p_unc=c['p_unc'], p_bonf=c['p_bonf'], dz=c['paired_dz']))
        if contrast_rows:
            parts += ['<h3>配對比較（Bonferroni ×6）</h3>', html_table(pd.DataFrame(contrast_rows))]
        if task in comparison_tables:
            parts += [f'<img src="{task}/paired_conditions_by_frame.png">']
            means = comparison_tables[task].groupby('condition')[[f + '_mean' for f in FAMILIES]].mean().reindex(CONDITIONS).reset_index()
            parts += ['<h3>各條件 12 人平均（mm²）</h3>', html_table(means)]
            t = comparison_tables[task][comparison_tables[task].target]
            if len(t):
                parts += ['<h3>指定高面積組：平均與在同條件 12 人中的名次（1＝最大）</h3>', html_table(t.drop(columns='target'))]
        if (frame.task == task).any():
            part = frame[frame.task == task]
            ratio = part.groupby('condition')[['heading_over_global', 'plane_over_global', 'yaw_range_deg', 'plane_tilt_deg_median']] \
                .median().reindex(CONDITIONS).reset_index()
            parts += ['<h3>各條件試次中位數：面積比值、yaw 範圍、貼點平面傾斜</h3>', html_table(ratio),
                      f'<img src="{task}/trial_scatter.png"><img src="{task}/plane_tilt.png">']
    if kept:
        parts.append('<h2>指定組逐試次：全域／heading／plane 軌跡與 yaw</h2>')
        for trial, (record, _) in sorted(kept.items(), key=lambda kv: (kv[1][0]['subject'], kv[1][0]['condition'], kv[1][0]['capture_trial'])):
            parts.append(f'<img src="targets/{html.escape(trial)}.png">')
    parts.append('<h2>判定界線</h2><p>座標改變只回答「面積有多少來自滑鼠在桌面上的整體轉動」。heading 面積仍包含手指相對滑鼠的移動與標記雜訊；'
                 'plane 面積另受貼點平面傾斜與手指高度落差影響，跨條件（不同滑鼠）比較須謹慎。何者為研究量、是否取代正式指標，需研究者判定；本階段不刪除試次、不補值。</p>')
    style = ('body{font-family:Arial,sans-serif;max-width:1500px;margin:30px;line-height:1.55}table{border-collapse:collapse;font-size:12px;margin:8px 0}'
             'td,th{border:1px solid #ccc;padding:4px 6px;text-align:right}img{max-width:100%;display:block;margin:10px 0}')
    (out / 'REPORT.html').write_text(f'<!doctype html><meta charset="utf-8"><title>Mouse-frame dispersion</title><style>{style}</style>' + ''.join(parts),
                                     encoding='utf-8', newline='\n')


if __name__ == '__main__':
    raise SystemExit(main())
