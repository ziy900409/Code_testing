"""Derived presentation only: all six thresholds, both cohorts, no model fitting."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path

import numpy as np


KEY = ('task', 'outcome', 'metric', 'scenario_axis', 'scenario_id', 'threshold_mm_s', 'set_kind')
METRICS = ('low_speed_fraction', 'moving_speed_median')
COMMON = 'COMMON_ALL_THRESHOLDS'
STRESS_COMMON = 'COMMON_ALL_AXIS_AND_THRESHOLDS'
COLORS = ('#0072B2', '#D55E00')
LIMITS = [
    '動作窗20／150秒不是已確認的成績計分時長；不計每秒率，也不假設事件同步。',
    '全部結果是探索性關聯；不能推因果、瞄準能力或真實物理移動／停止狀態。沒有獨立速度／片段真值，方法未validated。',
    '受試者固定效應、人內置中、條件調整；CR1與t(G−1)在小群聚下是近似，至少六人只是既有工程可估門檻。',
    'accuracy為bounded端點、hittcount為count端點，本輪仍作線性描述；預測可能超出0–100或成為負count，完整診斷保留，沒有自動改GLM或刪離群。',
    '兩cohorts與各metric／endpoint各自缺失可改變名單；COMMON與AVAILABLE並列，不能把名單改變當作純參數效應。',
    '儀器與原生fs共變，受試者FE吸收人間固定差異；不能分辨獨立儀器或fs因果效果。',
    '所有T、rules、marker subsets、filters重用原錄製；設定數、影格數與片段數都不是新增獨立n。',
    '沒有三時間段表現模型、B contrasts、M2重建或舊主分析重跑；沒有依Score選T、投票顯著格數或設定研究通過閾值。',
    'beta為原端點／原metric單位，各task與metric分面；partial_r只是nuisance殘差相關點估計，沒有Fisher或cluster-t反推r區間。',
    'Score主要家族96、輔助accuracy／hittcount家族144，涵蓋兩cohorts及全部六T；不可估不縮家族。stress只描述效應，設定範圍不是信賴區間。',
    '舊Score gate保持原值；本輪僅USER_AUTHORIZED_EXPLORATORY_ONLY。method PROVISIONAL、researcher judge=null與最終保留判定留白。',
]


def _dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def _table(out, name, rows):
    _dump(out/(name+'.json'), rows)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})


def _rows(value, name):
    return value.get(name, []) if isinstance(value, dict) else list(value)


def _counts(models):
    groups = Counter(tuple(row.get(k) for k in ('scenario_axis', 'task', 'outcome', 'metric', 'family', 'status')) for row in models)
    counts = [dict(zip(('scenario_axis', 'task', 'outcome', 'metric', 'family', 'status'), key), count=count)
              for key, count in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0]))]
    roles = ('BASELINE_EXPLORATORY', 'DESCRIPTIVE_STRESS')
    estimated = {role: sum(row['status'] == 'ESTIMATED' and row['analysis_role'] == role for row in models) for role in roles}
    nonestimable = {role: sum(row['status'] != 'ESTIMATED' and row['analysis_role'] == role for row in models) for role in roles}
    baseline = [row for row in models if row['scenario_axis'] == 'baseline']
    fixed = all(row['family'] == (96 if row['outcome'] == 'Score' else 144) for row in baseline)
    return dict(total_models=len(models), baseline_models=len(baseline), stress_models=len(models)-len(baseline),
        counts=counts, estimated_counts_by_role=estimated, nonestimable_counts_by_role=nonestimable,
        family_fixed=dict(Score=96, auxiliary=144, baseline_matches_fixed=fixed,
                          nonestimable_do_not_shrink=True),
        method_status='PROVISIONAL', researcher_status_judge=None,
        score_gate='USER_AUTHORIZED_EXPLORATORY_ONLY', independent_measurement_validated=False)


def _coefficient(row):
    return (row.get('coefficients') or {}).get(row['metric']+'_W', {})


def build_report(out, models, diagnostics, cohorts, sensitivity, manifest, c):
    """Produce files beneath out from the supplied model objects; never fit/read raw data."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = _rows(models, 'models')
    diagnostics = _rows(diagnostics, 'diagnostics')
    sensitivity = _rows(sensitivity, 'sensitivity')
    cells = _rows(cohorts, 'cells')
    index = {}
    for row in models:
        key = tuple(row[name] for name in KEY)
        if key in index:
            raise ValueError('DUPLICATE_REPORT_MODEL_KEY')
        index[key] = row
        if row['status'] != 'ESTIMATED' and (row.get('beta') is not None or row.get('partial_r') is not None):
            raise ValueError('NONESTIMABLE_REPORT_EFFECT_MUST_BE_NULL')
    expected = {(task, outcome, metric, axis, scenario['id'], threshold, kind)
        for task in c['tasks'] for outcome in c['endpoints'][task] for metric in c['metrics']
        for axis, scenarios in c['axes'].items() for scenario in scenarios for threshold in c['thresholds_mm_s']
        for kind in ((COMMON if axis == 'baseline' else STRESS_COMMON), 'AVAILABLE')}
    if set(index) != expected:
        raise ValueError('REPORT_REQUIRES_ALL_FIXED_MODEL_CELLS')
    facts = _counts(models)
    if not facts['family_fixed']['baseline_matches_fixed']:
        raise ValueError('REPORT_FIXED_FAMILY_MISMATCH')
    # Source table links bind directly to the root's complete result tables.
    for source in ('models.csv', 'sensitivity.csv'):
        if not (out/source).is_file():
            raise ValueError('MISSING_REPORT_SOURCE_TABLE:'+source)
    effects = []
    for row in models:
        effect = {key: row.get(key) for key in (*KEY, 'analysis_role', 'status', 'reason',
            'beta', 'partial_r', 'beta_units', 'n_observations', 'n_subjects', 'recording_ids', 'subject_ids')}
        if row['scenario_axis'] == 'baseline':
            coefficient = _coefficient(row)
            effect.update(family=row['family'], simultaneous_ci_low=coefficient.get('simultaneous_ci_low'),
                          simultaneous_ci_high=coefficient.get('simultaneous_ci_high'))
        effects.append(effect)
    _table(out, 'report_effects', effects)
    _table(out, 'report_cohort_changes', sensitivity)
    reasons = sorted({row.get('reason') or 'NOT_ESTIMABLE_UNSPECIFIED' for row in models if row['status'] != 'ESTIMATED'})
    reason_codes = {reason: 'R'+str(i+1) for i, reason in enumerate(reasons)}
    _table(out, 'report_reason_codes', [dict(code=code, reason=reason) for reason, code in reason_codes.items()])
    figfolder = out/'figures'
    figfolder.mkdir(exist_ok=True)
    figures = []
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False})
    ts = c['thresholds_mm_s']
    xvalues = np.arange(len(ts), dtype=float)

    def get(task, outcome, metric, axis, scenario, threshold, kind):
        return index[task, outcome, metric, axis, scenario, threshold, kind]

    def save(fig, identifier, title, source):
        fig.savefig(figfolder/(identifier+'.png'), dpi=150, facecolor='white')
        fig.savefig(figfolder/(identifier+'.svg'), facecolor='white')
        plt.close(fig)
        with Image.open(figfolder/(identifier+'.png')) as im:
            nonblank = float(np.asarray(im.convert('RGB')).std()) > 1.
        svg = (figfolder/(identifier+'.svg')).read_text(encoding='utf-8')
        if not nonblank or '<svg' not in svg or len(svg) < 1000:
            raise AssertionError('EMPTY_REPORT_FIGURE:'+identifier)
        figures.append(dict(id=identifier, title=title, png=f'figures/{identifier}.png',
                            svg=f'figures/{identifier}.svg', source_table=source, nonblank=True))

    def count_table(ax, panel_rows):
        table = [[f"{row['n_observations']}/{row['n_subjects']}"+((' '+reason_codes[row.get('reason') or 'NOT_ESTIMABLE_UNSPECIFIED'])
                    if row['status'] != 'ESTIMATED' else '') for row in values] for values in panel_rows]
        tab = ax.table(cellText=table, colLabels=[str(t) for t in ts], rowLabels=['C n/G', 'A n/G'],
                       cellLoc='center', bbox=[0, -.52, 1, .27])
        tab.auto_set_font_size(False)
        tab.set_fontsize(6)
        for cell in tab.get_celld().values(): cell.set_linewidth(.25)

    for outcome in ('Score', 'accuracy', 'hittcount'):
        tasks = [task for task in c['tasks'] if outcome in c['endpoints'][task]]
        for field in ('beta', 'partial_r'):
            height = 4.1*len(tasks)+1
            fig, axes = plt.subplots(len(tasks), len(METRICS), figsize=(14, height), squeeze=False)
            for i, task in enumerate(tasks):
                for j, metric in enumerate(METRICS):
                    ax = axes[i, j]
                    sets = [[get(task, outcome, metric, 'baseline', 'baseline', t, kind) for t in ts]
                            for kind in (COMMON, 'AVAILABLE')]
                    any_estimated = False
                    for k, values in enumerate(sets):
                        y = np.array([row[field] if row[field] is not None else np.nan for row in values], float)
                        xx = xvalues+(-.04 if k == 0 else .04)
                        ax.plot(xx, y, marker=('o', '^')[k], color=COLORS[k], lw=1., ms=4,
                                label=('C: COMMON_ALL_THRESHOLDS', 'A: AVAILABLE')[k])
                        if field == 'beta':
                            for point, row in zip(xx, values):
                                coefficient = _coefficient(row)
                                lo, hi = coefficient.get('simultaneous_ci_low'), coefficient.get('simultaneous_ci_high')
                                if row['beta'] is not None and lo is not None and hi is not None:
                                    ax.vlines(point, lo, hi, color=COLORS[k], lw=1.)
                                    ax.plot([point-.035, point+.035], [lo, lo], color=COLORS[k], lw=.8)
                                    ax.plot([point-.035, point+.035], [hi, hi], color=COLORS[k], lw=.8)
                        any_estimated |= bool(np.isfinite(y).any())
                    if not any_estimated: ax.text(.5, .52, 'NOT ESTIMABLE\nSee n/G and reason codes below', transform=ax.transAxes, ha='center', va='center')
                    ax.axhline(0, color='#888888', lw=.6, ls=':')
                    ax.set_xticks(xvalues, ts)
                    ax.set_xlabel('Operational T (mm/s); all six thresholds')
                    ax.set_ylabel('partial r (point estimate only)' if field == 'partial_r' else outcome+'/'+('fraction' if metric == 'low_speed_fraction' else '(mm/s)'))
                    if field == 'partial_r': ax.set_ylim(-1.05, 1.05)
                    ax.set_title(task+' | '+outcome+' | '+metric)
                    ax.legend(fontsize=6, loc='best')
                    count_table(ax, sets)
            title = outcome+' | '+field+' | low_speed_fraction / moving_speed_median | baseline 6T | COMMON / AVAILABLE'
            fig.suptitle(title+'\nPROVISIONAL; '+('Bonferroni simultaneous 95% CI; family '+str(96 if outcome == 'Score' else 144) if field == 'beta' else 'partial r has no confidence interval'), fontsize=11, y=1-.12/height)
            legend = '; '.join(code+'='+reason for reason, code in reason_codes.items()) or 'All cells estimable'
            fig.text(.02, .15/height, 'n/G = recordings/subjects; C=COMMON; A=AVAILABLE. '+legend, fontsize=6, wrap=True)
            fig.subplots_adjust(left=.09, right=.98, top=1-1.05/height, bottom=1.85/height, hspace=1.05, wspace=.28)
            save(fig, 'baseline_'+outcome+'_'+field, title, 'models.csv')

    stress_ranges = []
    for axis in c['stress']['axes']:
        scenario_ids = [scenario['id'] for scenario in c['axes'][axis]]
        baseline_id = 'min_0.1_gap_0.05' if axis == 'rule_grid' else 'baseline'
        for outcome in ('Score', 'accuracy', 'hittcount'):
            tasks = [task for task in c['tasks'] if outcome in c['endpoints'][task]]
            height = 2.65*len(tasks)*len(METRICS)+1
            fig, axes = plt.subplots(len(tasks)*len(METRICS), 2, figsize=(14, height), squeeze=False)
            for i, (task, metric) in enumerate((task, metric) for task in tasks for metric in METRICS):
                for j, kind in enumerate((STRESS_COMMON, 'AVAILABLE')):
                    ax = axes[i, j]
                    panel = []
                    for t in ts:
                        values = [get(task, outcome, metric, axis, scenario, t, kind) for scenario in scenario_ids]
                        finite = [row['partial_r'] for row in values if row['partial_r'] is not None]
                        baseline = get(task, outcome, metric, axis, baseline_id, t, kind)
                        same_ids = sum(set(row['recording_ids']) == set(baseline['recording_ids']) for row in values)
                        result = dict(task=task, outcome=outcome, metric=metric, scenario_axis=axis,
                            threshold_mm_s=t, set_kind=kind, configured_scenarios=len(scenario_ids),
                            estimated_scenarios=len(finite), partial_r_min=min(finite) if finite else None,
                            partial_r_median=float(np.median(finite)) if finite else None,
                            partial_r_max=max(finite) if finite else None, baseline_scenario_id=baseline_id,
                            baseline_partial_r=baseline['partial_r'], scenarios_with_baseline_recording_ids=same_ids,
                            n_observations_min=min(row['n_observations'] for row in values),
                            n_observations_max=max(row['n_observations'] for row in values),
                            n_subjects_min=min(row['n_subjects'] for row in values),
                            n_subjects_max=max(row['n_subjects'] for row in values),
                            reason_counts=dict(Counter(row.get('reason') or 'NOT_ESTIMABLE_UNSPECIFIED' for row in values if row['status'] != 'ESTIMATED')),
                            range_kind='SCENARIO_RANGE_NOT_CONFIDENCE_INTERVAL', method_status='PROVISIONAL')
                        panel.append(result)
                        stress_ranges.append(result)
                    values = lambda key: np.array([row[key] if row[key] is not None else np.nan for row in panel], float)
                    ax.fill_between(xvalues, values('partial_r_min'), values('partial_r_max'), color=COLORS[j], alpha=.2, label='Scenario min-max (NOT CI)')
                    ax.plot(xvalues, values('partial_r_median'), 'o-', color=COLORS[j], ms=3, label='Scenario median (NOT pooled data)')
                    ax.plot(xvalues, values('baseline_partial_r'), 's--', color='#222222', ms=3, label='Same-axis baseline / same cohort kind')
                    if not any(row['estimated_scenarios'] for row in panel): ax.text(.5, .5, 'NOT ESTIMABLE\nReasons retained in report_stress_ranges', transform=ax.transAxes, ha='center')
                    ax.set_ylim(-1.05, 1.05)
                    ax.axhline(0, color='#888888', lw=.5, ls=':')
                    ax.set_xticks(xvalues, ts)
                    ax.set_ylabel('partial r; no CI')
                    ax.set_title(task+' | '+metric+' | '+('COMMON axis x 6T' if j == 0 else 'AVAILABLE'))
                    notes = '  '.join(f"{t}: {row['estimated_scenarios']}/{row['configured_scenarios']} est, IDs {row['scenarios_with_baseline_recording_ids']}/{row['configured_scenarios']}" for t, row in zip(ts, panel))
                    ax.annotate(notes, xy=(0, 0), xycoords='axes fraction', xytext=(0, -32),
                                textcoords='offset points', va='top', fontsize=5.5)
                    if i == 0: ax.legend(fontsize=6, loc='lower left')
                    if i == len(tasks)*len(METRICS)-1: ax.set_xlabel('Operational T (mm/s); all six thresholds')
            title = axis+' | '+outcome+' | partial_r | low_speed_fraction / moving_speed_median | 6T | COMMON / AVAILABLE'
            fig.suptitle(title+'\nDESCRIPTIVE_STRESS / PROVISIONAL; range is across scenarios, NOT CI or independent n', fontsize=10, y=1-.12/height)
            fig.text(.04, .15/height, 'IDs count scenarios sharing the same-axis baseline recording set. AVAILABLE differences may include cohort changes. See exact IDs/effects and reasons in linked tables.', fontsize=7)
            fig.subplots_adjust(left=.08, right=.98, top=1-1.05/height, bottom=1.0/height, hspace=.85, wspace=.22)
            save(fig, 'stress_'+axis+'_'+outcome, title, 'sensitivity.csv')
    _table(out, 'report_stress_ranges', stress_ranges)
    _dump(out/'facts.json', facts)
    _dump(out/'report_facts.json', facts)
    _dump(out/'figure_manifest.json', figures)
    diagnostic_facts = dict(rows=len(diagnostics), cohort_cells=len(cells),
        accuracy_fitted_outside_0_100=sum(row.get('fitted_outside_0_100', 0) or 0 for row in models),
        hittcount_fitted_negative=sum(row.get('fitted_negative_counts', 0) or 0 for row in models),
        interpretation='COUNTS_REUSE_RECORDINGS_ACROSS_MODEL_SETTINGS_NOT_UNIQUE_EVENTS')
    _dump(out/'report_diagnostic_facts.json', diagnostic_facts)
    # Link only to existing root files. Derived files above always exist.
    candidates = ['models.json', 'models.csv', 'diagnostics.json', 'diagnostics.csv', 'cohorts.json',
                  'cohort_audit.json', 'sensitivity.json', 'sensitivity.csv', 'manifest.json',
                  'facts.json', 'report_facts.json', 'figure_manifest.json', 'report_effects.json',
                  'report_effects.csv', 'report_cohort_changes.json', 'report_cohort_changes.csv',
                  'report_stress_ranges.json', 'report_stress_ranges.csv', 'report_reason_codes.json',
                  'report_diagnostic_facts.json']
    links = [name for name in candidates if (out/name).is_file()]
    summary = f"固定模型共{facts['total_models']}格：baseline {facts['baseline_models']}、stress {facts['stress_models']}。所有六T與兩cohorts完整呈現；沒有主要T或最佳設定。"
    md = '# 動作時間結構與表現：探索性關聯\n\n'+summary+'\n\n'
    md += '方法PROVISIONAL；researcher judge=null。工程檢核與來源封存不能當作方法或研究結論已通過。\n\n'
    md += 'Score主要；accuracy及原欄名hittcount輔助。beta圖為Bonferroni同時95%CI，partial_r只有點估計。stress陰影是設定範圍，不是CI。\n\n'
    md += '## 完整資料與可重算facts\n\n'+'\n'.join('- ['+name+']('+name+')' for name in links)+'\n\n'
    md += '## 全部圖\n\n'
    for figure in figures:
        md += '### '+figure['title']+'\n\n'
        md += '!['+figure['title']+']('+figure['png']+')\n\n'
        md += '[SVG]('+figure['svg']+') · [綁定來源表]('+figure['source_table']+')\n\n'
    md += '## 不可估原因\n\n'+'\n'.join('- '+code+'：'+reason for reason, code in reason_codes.items())+'\n\n'
    md += '## 方法限制與研究者判定\n\n'+'\n'.join('- '+text for text in LIMITS)+'\n\n研究者最終保留判定：＿＿＿＿。\n'
    (out/'REPORT.md').write_text(md, encoding='utf-8')
    body = '<h1>動作時間結構與表現：探索性關聯</h1><p>'+html.escape(summary)+'</p>'
    body += '<p>PROVISIONAL；researcher judge=null。beta為Bonferroni同時95%CI；partial_r無CI；stress設定範圍不是CI。</p>'
    body += '<h2>完整資料與可重算facts</h2><ul>'+''.join('<li><a href="'+name+'">'+name+'</a></li>' for name in links)+'</ul>'
    for figure in figures:
        body += '<section><h2>'+html.escape(figure['title'])+'</h2><img loading="lazy" src="'+figure['png']+'" alt="'+html.escape(figure['title'], quote=True)+'"><p><a href="'+figure['svg']+'">SVG</a> · <a href="'+figure['source_table']+'">綁定來源表</a></p></section>'
    body += '<h2>不可估原因</h2><ul>'+''.join('<li>'+html.escape(code+'：'+reason)+'</li>' for reason, code in reason_codes.items())+'</ul>'
    body += '<h2>方法限制與研究者判定</h2><ul>'+''.join('<li>'+html.escape(text)+'</li>' for text in LIMITS)+'</ul><p>研究者最終保留判定：＿＿＿＿。</p>'
    (out/'REPORT.html').write_text('<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>動作時間結構與表現：探索性關聯</title><style>body{font-family:system-ui,sans-serif;max-width:1450px;margin:2rem auto;padding:0 1rem;line-height:1.6;color:#17212b}img{width:100%;height:auto}section{border-top:1px solid #ccc;padding-top:1rem}a{color:#006d99}li{margin:.4rem 0}</style><main>'+body+'</main></html>', encoding='utf-8')
    return facts
