"""Hand-computed known-answer checks for the association report (pure synthetic).

Run: .venv-analysis/Scripts/python.exe verification/motion_time_association/reporting/checks.py
(PYTHONPATH must contain tools). The 6480 model dicts are written by hand
here, not produced by the model module, so every expected number below is
known before build_report runs. Prints one JSON line; exit 0 only if all pass.
Assertion failures and errors (crashes) are reported separately.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'tools'))

import matplotlib
matplotlib.use('Agg')
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

KEY = ('task', 'outcome', 'metric', 'scenario_axis', 'scenario_id', 'threshold_mm_s', 'set_kind')
COMMON, STRESS_COMMON = 'COMMON_ALL_THRESHOLDS', 'COMMON_ALL_AXIS_AND_THRESHOLDS'
TS = (1, 2, 5, 10, 20, 50)


def config():
    return json.loads((ROOT/'verification/motion_time_association/analysis_config.json').read_text(encoding='utf-8-sig'))


def hand_models(c):
    models = []
    for task in c['tasks']:
        for outcome in c['endpoints'][task]:
            for metric in c['metrics']:
                for axis, scenarios in c['axes'].items():
                    for j, scenario in enumerate(scenarios):
                        for i, t in enumerate(c['thresholds_mm_s']):
                            kinds = (COMMON if axis == 'baseline' else STRESS_COMMON, 'AVAILABLE')
                            for kind in kinds:
                                m = dict(zip(KEY, (task, outcome, metric, axis, scenario['id'], t, kind)))
                                m.update(status='NOT_ESTIMABLE', reason='HAND_NOT_ESTIMABLE', beta=None, partial_r=None,
                                         family=96 if outcome == 'Score' else 144, n_observations=0, n_subjects=0,
                                         analysis_role='BASELINE_EXPLORATORY' if axis == 'baseline' else 'DESCRIPTIVE_STRESS',
                                         beta_units=outcome+'/x', recording_ids=[], subject_ids=[],
                                         method_status='PROVISIONAL', researcher_status_judge=None)
                                target = task == 'LargeFlick' and outcome == 'Score' and metric == 'low_speed_fraction'
                                if target and axis == 'baseline':
                                    # C: beta 10..60, asymmetric CI (-1.5, +2.5); A: beta -(i+1), CI (-1, +1)
                                    beta = 10.*(i+1) if kind == COMMON else -(i+1.)
                                    lo, hi = (beta-1.5, beta+2.5) if kind == COMMON else (beta-1., beta+1.)
                                    m.update(status='ESTIMATED', reason=None, beta=beta,
                                             partial_r=round(.1*(i+1)-.3, 10) if kind == COMMON else -.2,
                                             n_observations=12+i, n_subjects=6,
                                             coefficients={metric+'_W': dict(estimate=beta, simultaneous_ci_low=lo,
                                                                             simultaneous_ci_high=hi)})
                                if target and axis == 'rule_grid' and t == 1 and kind == 'AVAILABLE':
                                    m['recording_ids'] = ['r1', 'r2'] if j % 2 == 0 else ['r1', 'r3']
                                    m['n_observations'] = 20+j
                                    m['n_subjects'] = 6
                                    if j not in (3, 7):
                                        m.update(status='ESTIMATED', reason=None, beta=float(j), partial_r=(j-5)/20)
                                models.append(m)
    return models


def capture_build(out, models, c):
    from motion_time_association_report import build_report
    captured = {}
    original = Figure.savefig

    def savefig(fig, fname, *a, **k):
        if str(fname).endswith('.png'):
            captured[Path(fname).stem] = [dict(
                title=ax.get_title(),
                lines={str(l.get_label()): [float(v) for v in l.get_ydata()] for l in ax.lines},
                xs={str(l.get_label()): [float(v) for v in l.get_xdata()] for l in ax.lines},
                segments=sorted(tuple(float(v) for v in (s[0][0], s[0][1], s[1][1]))
                                for coll in ax.collections if isinstance(coll, LineCollection) for s in coll.get_segments()),
                table={f'{r},{col}': cell.get_text().get_text() for tab in ax.tables for (r, col), cell in tab.get_celld().items()},
                texts=[t.get_text() for t in ax.texts]) for ax in fig.axes]
        return original(fig, fname, *a, **k)

    Figure.savefig = savefig
    try:
        facts = build_report(out, models, [], dict(cells=[]), [], {}, c)
    finally:
        Figure.savefig = original
    return facts, captured


def main():
    c = config()
    models = hand_models(c)
    results = []
    with tempfile.TemporaryDirectory(prefix='association_report_checks_') as temp:
        out = Path(temp)/'report'
        out.mkdir()
        (out/'models.csv').write_text('hand\n', encoding='utf-8')
        (out/'sensitivity.csv').write_text('hand\n', encoding='utf-8')
        state = {}

        def check(name, call):
            try:
                call()
            except AssertionError as exc:
                results.append(dict(check=name, passed=False, error=False, detail=str(exc)[:500]))
            except Exception as exc:
                results.append(dict(check=name, passed=False, error=True,
                                    detail=type(exc).__name__+': '+str(exc)[:300]+' | '+traceback.format_exc()[-300:]))
            else:
                results.append(dict(check=name, passed=True, error=False))

        def build():
            state['facts'], state['figures'] = capture_build(out, models, c)
        check('K0 build_report on hand 6480 models', build)

        def panel(figure, title):
            return next(ax for ax in state['figures'][figure] if ax['title'] == title)

        def k1():
            ax = panel('baseline_Score_beta', 'LargeFlick | Score | low_speed_fraction')
            assert ax['lines']['C: COMMON_ALL_THRESHOLDS'] == [10., 20., 30., 40., 50., 60.], ax['lines']
            assert ax['lines']['A: AVAILABLE'] == [-1., -2., -3., -4., -5., -6.]
            assert [round(x, 12) for x in ax['xs']['C: COMMON_ALL_THRESHOLDS']] == [-.04, .96, 1.96, 2.96, 3.96, 4.96]
        check('K1 beta series equal hand values for both cohorts at six T', k1)

        def k2():
            ax = panel('baseline_Score_beta', 'LargeFlick | Score | low_speed_fraction')
            expected = sorted([(round(i-.04, 12), 10.*(i+1)-1.5, 10.*(i+1)+2.5) for i in range(6)]
                              + [(round(i+.04, 12), -(i+1.)-1., -(i+1.)+1.) for i in range(6)])
            actual = [(round(x, 12), lo, hi) for x, lo, hi in ax['segments']]
            assert actual == expected, actual
        check('K2 stored asymmetric simultaneous CI drawn exactly (no recomputed symmetric CI)', k2)

        def k3():
            ax = panel('baseline_Score_partial_r', 'LargeFlick | Score | low_speed_fraction')
            expected = [round(.1*(i+1)-.3, 10) for i in range(6)]
            assert ax['lines']['C: COMMON_ALL_THRESHOLDS'] == expected, ax['lines']
            assert ax['lines']['A: AVAILABLE'] == [-.2]*6
            assert ax['segments'] == [], 'partial_r must not have interval'
        check('K3 partial_r point estimates only', k3)

        def k4():
            ax = panel('baseline_Score_beta', 'LargeFlick | Score | low_speed_fraction')
            assert [ax['table'][f'1,{i}'] for i in range(6)] == [f'{12+i}/6' for i in range(6)], ax['table']
            other = panel('baseline_Score_beta', 'LargeFlick | Score | moving_speed_median')
            assert [other['table'][f'2,{i}'] for i in range(6)] == ['0/0 R1']*6, other['table']
            assert all(math.isnan(v) for v in other['lines']['C: COMMON_ALL_THRESHOLDS']), 'None must stay a gap, not 0'
            assert any('NOT ESTIMABLE' in t for t in other['texts'])
        check('K4 n/G table, reason code and None gap', k4)

        def k5():
            rows = json.loads((out/'report_stress_ranges.json').read_text(encoding='utf-8'))
            row = next(r for r in rows if (r['task'], r['outcome'], r['metric'], r['scenario_axis'], r['threshold_mm_s'], r['set_kind'])
                       == ('LargeFlick', 'Score', 'low_speed_fraction', 'rule_grid', 1, 'AVAILABLE'))
            assert row['estimated_scenarios'] == 14 and row['configured_scenarios'] == 16, row
            assert row['partial_r_min'] == -.25 and row['partial_r_max'] == .5, row
            assert abs(row['partial_r_median']-.175) < 1e-15, row
            assert row['baseline_scenario_id'] == 'min_0.1_gap_0.05' and row['baseline_partial_r'] == .25, row
            assert row['scenarios_with_baseline_recording_ids'] == 8, row
            assert row['n_observations_min'] == 20 and row['n_observations_max'] == 35, row
            assert row['reason_counts'] == {'HAND_NOT_ESTIMABLE': 2}, row
            empty = next(r for r in rows if (r['task'], r['outcome'], r['metric'], r['scenario_axis'], r['threshold_mm_s'], r['set_kind'])
                         == ('LargeFlick', 'Score', 'low_speed_fraction', 'rule_grid', 2, 'AVAILABLE'))
            assert empty['partial_r_min'] is None and empty['partial_r_median'] is None and empty['estimated_scenarios'] == 0, empty
        check('K5 stress scenario range min/median/max, baseline line and same-ID count', k5)

        def k6():
            ax = panel('stress_rule_grid_Score', 'LargeFlick | low_speed_fraction | AVAILABLE')
            median = ax['lines']['Scenario median (NOT pooled data)']
            assert abs(median[0]-.175) < 1e-15 and all(math.isnan(v) for v in median[1:]), median
            base = ax['lines']['Same-axis baseline / same cohort kind']
            assert base[0] == .25 and all(math.isnan(v) for v in base[1:]), base
        check('K6 stress figure median and same-axis baseline bound to hand values', k6)

        def k7():
            facts = state['facts']
            assert facts['total_models'] == 6480 and facts['baseline_models'] == 240 and facts['stress_models'] == 6240
            assert facts['estimated_counts_by_role'] == dict(BASELINE_EXPLORATORY=12, DESCRIPTIVE_STRESS=14), facts['estimated_counts_by_role']
            assert facts['nonestimable_counts_by_role'] == dict(BASELINE_EXPLORATORY=228, DESCRIPTIVE_STRESS=6226)
            counts = {tuple(r[k] for k in ('scenario_axis', 'task', 'outcome', 'metric', 'family', 'status')): r['count'] for r in facts['counts']}
            assert counts[('baseline', 'LargeFlick', 'Score', 'low_speed_fraction', 96, 'ESTIMATED')] == 12
            assert ('baseline', 'LargeFlick', 'Score', 'low_speed_fraction', 96, 'NOT_ESTIMABLE') not in counts
            assert counts[('rule_grid', 'LargeFlick', 'Score', 'low_speed_fraction', 96, 'NOT_ESTIMABLE')] == 178
            assert counts[('baseline', 'GridShot', 'accuracy', 'moving_speed_median', 144, 'NOT_ESTIMABLE')] == 12
            assert ('baseline', 'GridShot', 'hittcount', 'low_speed_fraction', 144, 'NOT_ESTIMABLE') not in counts
            assert sum(counts.values()) == 6480 and len(counts) == len(facts['counts'])
            on_disk = json.loads((out/'facts.json').read_text(encoding='utf-8'))
            assert on_disk == json.loads((out/'report_facts.json').read_text(encoding='utf-8')) == facts
        check('K7 facts counts by hand', k7)

        def k8():
            manifest = json.loads((out/'figure_manifest.json').read_text(encoding='utf-8'))
            assert len(manifest) == 15
            sizes = {f['id']: len(state['figures'][f['id']]) for f in manifest}
            for outcome, n in (('Score', 8), ('accuracy', 8), ('hittcount', 4)):
                assert sizes['baseline_'+outcome+'_beta'] == n and sizes['baseline_'+outcome+'_partial_r'] == n, sizes
                for axis in ('rule_grid', 'marker_subset', 'filter'):
                    assert sizes['stress_'+axis+'_'+outcome] == 2*n, sizes
        check('K8 fifteen figures with fixed facet counts (hittcount two Flick tasks only)', k8)

        def k9():
            sys.path.insert(0, str(ROOT/'verification/motion_time_association/validation'))
            from motion_time_association_validate import presentation_oracle
            presentation_oracle(out, models)
        check('K9 independent presentation_oracle', k9)

    passed = sum(r['passed'] for r in results)
    summary = dict(checks=len(results), passed=passed,
                   assertion_failures=[r['check'] for r in results if not r['passed'] and not r['error']],
                   errors=[r['check'] for r in results if r['error']], details=[r for r in results if not r['passed']])
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if passed == len(results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
