"""Pure synthetic acceptance for the exploratory association report.

Contract: verification/motion_time_association/reporting/SPEC.md. Inputs are
formula-generated rows passed through the real producer chain
(prepare_cohorts -> fit_models -> summarize_sensitivity); no participant data.
Expected values are recomputed here from the model objects, never read back
from report outputs. Figure contents are captured at savefig time so data
binding (series, simultaneous CI segments, n/G tables) and text overlap are
checked on the actual Matplotlib artists.

MTA_REPORT_TEST_CACHE (optional): directory for pickled producer outputs. Only
the reporting mutation runner sets it, because report.py mutants cannot change
producer outputs; normal runs always recompute.
"""
from collections import Counter
from copy import deepcopy
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))

import matplotlib
matplotlib.use('Agg')
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from PIL import Image

from motion_time_association_models import prepare_cohorts, fit_models, summarize_sensitivity
from motion_time_association_report import build_report
from motion_time_association_validate import presentation_oracle

_spec = importlib.util.spec_from_file_location('association_acceptance_inputs',
    ROOT/'verification/motion_time_association/validation/inputs.py')
_inputs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inputs)

KEY = ('task', 'outcome', 'metric', 'scenario_axis', 'scenario_id', 'threshold_mm_s', 'set_kind')
METRICS = ('low_speed_fraction', 'moving_speed_median')
OUTCOMES = ('Score', 'accuracy', 'hittcount')
COMMON = 'COMMON_ALL_THRESHOLDS'
STRESS_COMMON = 'COMMON_ALL_AXIS_AND_THRESHOLDS'
STRESS_AXES = ('rule_grid', 'marker_subset', 'filter')
ROLES = ('BASELINE_EXPLORATORY', 'DESCRIPTIVE_STRESS')


def config():
    return json.loads((ROOT/'verification/motion_time_association/analysis_config.json').read_text(encoding='utf-8-sig'))


def estimable_rows(c):
    """Seven synthetic people, LargeFlick only; other tasks stay empty slots.

    Two people lose moving_speed_median in filter/cutoff_20 (filter COMMON
    median cohort drops below six people; AVAILABLE only that scenario), and one
    baseline T=50 recording loses the median (COMMON differs from AVAILABLE).
    """
    rows = []
    for p in range(7):
        for ci, condition in enumerate(('B', 'I', 'DA', 'HS')):
            for capture in (1, 2):
                job = f'synthetic_{p}_{condition}_{capture}'
                v = math.sin(1.7*(p+1)*(capture+1)+ci)
                score = 1000-40*p+6*ci+25*v+3*math.cos(p+capture*ci)
                accuracy = 60+5*v+ci+.5*math.sin(3*p+capture)
                hits = 100+p+capture+ci+(2 if v > 0 else 0)
                for axis, scenarios in c['axes'].items():
                    for si, scenario in enumerate(scenarios):
                        for ti, threshold in enumerate(c['thresholds_mm_s']):
                            w = math.sin(.9*(p+2)*(capture+ci+1)+.3*ti+.2*si)
                            fraction = min(1., max(0., .3+.1*v+.02*w+.01*ti+.005*p))
                            median = 20+3*v+.5*w+.2*ti+p
                            if p == 0 and condition == 'B' and capture == 1 and axis == 'baseline' and threshold == 50:
                                median = None
                            if p in (5, 6) and axis == 'filter' and scenario['id'] == 'cutoff_20':
                                median = None
                            rows.append(dict(job_id=job, subject=f'synthetic_{p}', task='LargeFlick',
                                condition=condition, system='Vicon' if p < 4 else 'Cortex',
                                fs=100. if p < 4 else 120., capture_trial=capture,
                                scenario_axis=axis, scenario_id=scenario['id'], threshold_mm_s=threshold,
                                low_speed_fraction=fraction, moving_speed_median=median,
                                low_speed_fraction_status='COMPUTED_PROVISIONAL',
                                moving_speed_median_status='COMPUTED_PROVISIONAL' if median is not None else 'NOT_ESTIMABLE_NO_MOVING_INTERVALS',
                                low_speed_fraction_reason=None,
                                moving_speed_median_reason=None if median is not None else 'NO_RETAINED_MOVING_INTERVALS',
                                Score=score, accuracy=accuracy, hittcount=hits,
                                Score_status='VALID', accuracy_status='VALID', hittcount_status='VALID',
                                original_status='COMPUTED_PROVISIONAL', original_reason=None,
                                row_source=dict(file='synthetic.json', row_index=len(rows))))
    return rows


def produce(name, c):
    cache = os.environ.get('MTA_REPORT_TEST_CACHE')
    path = Path(cache)/(name+'.pickle') if cache else None
    if path is not None and path.is_file():
        with path.open('rb') as stream:
            return pickle.load(stream)
    rows = _inputs.cohort_case()[0] if name == 'all_nonestimable' else estimable_rows(c)
    prepared = prepare_cohorts(rows, c)
    fitted = fit_models(prepared, c)
    sensitivity = summarize_sensitivity(fitted, c)
    result = (prepared, fitted, sensitivity)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as stream:
            pickle.dump(result, stream)
    return result


def write_root_tables(out, models, sensitivity, diagnostics, prepared):
    """Stand-in for the root writer: complete JSON/CSV result tables in out."""
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (('models', models), ('sensitivity', sensitivity)):
        (out/(name+'.json')).write_text(json.dumps(rows, allow_nan=False), encoding='utf-8')
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (out/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                                 for k, v in row.items()})
    (out/'diagnostics.json').write_text(json.dumps(diagnostics, allow_nan=False), encoding='utf-8')
    (out/'cohorts.json').write_text(json.dumps(prepared, allow_nan=False), encoding='utf-8')


def _extent(artist, renderer):
    if hasattr(artist, 'get_text') and not artist.get_text():
        return None
    if hasattr(artist, 'get_visible') and not artist.get_visible():
        return None
    box = artist.get_window_extent(renderer)
    return box if box.width > 0 and box.height > 0 else None


def _snapshot(fig):
    """Plain-data view of a figure plus text overlap/clipping problems."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    figure_box = fig.bbox
    problems = []
    fig_texts = [t for t in [fig._suptitle, *fig.texts] if t is not None]
    fig_boxes = [(t.get_text()[:40], _extent(t, renderer)) for t in fig_texts]
    axes = []
    owned = []
    for index, ax in enumerate(fig.axes):
        elements = [('title', ax.title), ('xlabel', ax.xaxis.label), ('ylabel', ax.yaxis.label),
                    *(('table', t) for t in ax.tables), *(('text', t) for t in ax.texts),
                    *(('xtick', t) for t in ax.get_xticklabels())]
        for kind, artist in elements:
            box = _extent(artist, renderer)
            if box is not None:
                owned.append((index, kind, box))
        tables = []
        for table in ax.tables:
            tables.append({f'{r},{c}': cell.get_text().get_text() for (r, c), cell in table.get_celld().items()})
        axes.append(dict(
            title=ax.get_title(),
            xticklabels=[t.get_text() for t in ax.get_xticklabels()],
            lines=[dict(label=str(l.get_label()), x=np.asarray(l.get_xdata(), float).tolist(),
                        y=np.asarray(l.get_ydata(), float).tolist()) for l in ax.lines],
            segments=[np.asarray(s, float).tolist() for coll in ax.collections
                      if isinstance(coll, LineCollection) for s in coll.get_segments()],
            line_collections=sum(isinstance(coll, LineCollection) for coll in ax.collections),
            collections=len(ax.collections),
            texts=[t.get_text() for t in ax.texts],
            tables=tables, ylim=list(ax.get_ylim())))
    tolerance = 1.
    for label, box in fig_boxes:
        if box is None:
            continue
        if box.x0 < -tolerance or box.y0 < -tolerance or box.x1 > figure_box.x1+tolerance or box.y1 > figure_box.y1+tolerance:
            problems.append('FIGURE_TEXT_CLIPPED:'+label)
        for index, kind, other in owned:
            if box.overlaps(other):
                problems.append(f'FIGURE_TEXT_OVERLAPS_AXES:{label}|{index}:{kind}')
    for index, kind, box in owned:
        if kind in ('table', 'title', 'xlabel', 'text') and (box.y0 < -tolerance or box.x0 < -tolerance
                or box.x1 > figure_box.x1+tolerance or box.y1 > figure_box.y1+tolerance):
            problems.append(f'AXES_ELEMENT_CLIPPED:{index}:{kind}')
    for i, kind_a, box_a in owned:
        if kind_a in ('xlabel', 'xtick'):
            for j, kind_b, box_b in owned:
                if i == j and kind_b in ('table', 'text') and box_a.overlaps(box_b):
                    problems.append(f'AXES_LABEL_OVERLAP:{i}:{kind_a}|{kind_b}')
        if kind_a != 'title':
            continue
        for j, kind_b, box_b in owned:
            if i != j and kind_b in ('title', 'table', 'text', 'xlabel', 'xtick') and box_a.overlaps(box_b):
                problems.append(f'AXES_TITLE_OVERLAP:{i}:title|{j}:{kind_b}')
    return dict(suptitle=fig._suptitle.get_text() if fig._suptitle else '',
                fig_texts=[t.get_text() for t in fig.texts], axes=axes, problems=problems)


def build_with_capture(out, *args):
    captured = {}
    original = Figure.savefig

    def savefig(fig, fname, *a, **k):
        if str(fname).endswith('.png'):
            captured[Path(fname).stem] = _snapshot(fig)
        return original(fig, fname, *a, **k)

    Figure.savefig = savefig
    try:
        facts = build_report(out, *args)
    finally:
        Figure.savefig = original
    return facts, captured


def strict_load(path):
    def reject(token):
        raise ValueError('NONSTANDARD_JSON_CONSTANT:'+token)
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=reject)


def nan_list(rows, field):
    return [math.nan if row[field] is None else row[field] for row in rows]


def expected_facts(models):
    fields = ('scenario_axis', 'task', 'outcome', 'metric', 'family', 'status')
    counts = Counter(tuple(m[f] for f in fields) for m in models)
    baseline = [m for m in models if m['scenario_axis'] == 'baseline']
    return dict(total_models=len(models), baseline_models=len(baseline), stress_models=len(models)-len(baseline),
        counts=sorted((dict(zip(fields, k), count=v) for k, v in counts.items()), key=lambda d: json.dumps(d, sort_keys=True)),
        estimated_counts_by_role={r: sum(m['analysis_role'] == r and m['status'] == 'ESTIMATED' for m in models) for r in ROLES},
        nonestimable_counts_by_role={r: sum(m['analysis_role'] == r and m['status'] != 'ESTIMATED' for m in models) for r in ROLES},
        family_fixed=dict(Score=96, auxiliary=144, baseline_matches_fixed=True, nonestimable_do_not_shrink=True),
        method_status='PROVISIONAL', researcher_status_judge=None,
        score_gate='USER_AUTHORIZED_EXPLORATORY_ONLY', independent_measurement_validated=False)


def expected_figure_ids():
    return ({f'baseline_{o}_{f}' for o in OUTCOMES for f in ('beta', 'partial_r')}
            | {f'stress_{a}_{o}' for a in STRESS_AXES for o in OUTCOMES})


_STATE = {}


def setUpModule():
    c = config()
    _STATE['config'] = c
    _STATE['temp'] = tempfile.TemporaryDirectory(prefix='association_report_test_')
    base = Path(_STATE['temp'].name)
    for name in ('all_nonestimable', 'estimable'):
        prepared, fitted, sensitivity = produce(name, c)
        models, diagnostics = fitted['models'], fitted['diagnostics']
        out = base/name
        write_root_tables(out, models, sensitivity, diagnostics, prepared)
        before = json.dumps([models, sensitivity], sort_keys=True, allow_nan=False)
        # The list form for one case and dict(models=...) form for the other.
        model_arg = fitted if name == 'estimable' else models
        facts, figures = build_with_capture(out, model_arg, fitted, prepared, sensitivity,
                                            dict(synthetic=True), c)
        after = json.dumps([models, sensitivity], sort_keys=True, allow_nan=False)
        _STATE[name] = dict(out=out, models=models, sensitivity=sensitivity, facts=facts,
                            figures=figures, inputs_unchanged=before == after)


def tearDownModule():
    if 'temp' in _STATE:
        _STATE['temp'].cleanup()


class _ReportCase:
    """Shared acceptance applied to each synthetic fixture."""
    name = None

    @property
    def s(self):
        return _STATE[self.name]

    @property
    def c(self):
        return _STATE['config']

    def index(self):
        return {tuple(m[k] for k in KEY): m for m in self.s['models']}

    def test_fixed_6480_universe_and_inputs_not_mutated(self):
        models = self.s['models']
        self.assertEqual(len(models), 6480)
        self.assertEqual(len(self.index()), 6480)
        self.assertEqual(sum(m['scenario_axis'] == 'baseline' for m in models), 240)
        self.assertTrue(self.s['inputs_unchanged'])

    def test_facts_recomputed_from_models_and_identical_files(self):
        out = self.s['out']
        facts = strict_load(out/'facts.json')
        self.assertEqual((out/'facts.json').read_bytes(), (out/'report_facts.json').read_bytes())
        self.assertEqual(facts, strict_load(out/'report_facts.json'))
        self.assertEqual(facts, json.loads(json.dumps(self.s['facts'])))
        expected = expected_facts(self.s['models'])
        actual = dict(facts, counts=sorted(facts['counts'], key=lambda d: json.dumps(d, sort_keys=True)))
        self.assertEqual(actual, expected)
        self.assertEqual(sum(row['count'] for row in facts['counts']), 6480)
        self.assertIsNone(facts['researcher_status_judge'])
        self.assertIs(facts['independent_measurement_validated'], False)
        for forbidden in ('significant', 'pass', 'PASS', 'best', 'primary_threshold'):
            self.assertNotIn(forbidden, json.dumps(facts))

    def test_strict_json_everywhere(self):
        files = sorted(self.s['out'].rglob('*.json'))
        self.assertGreaterEqual(len(files), 10)
        for path in files:
            with self.subTest(path=path.name):
                strict_load(path)

    def test_exactly_fifteen_figures_manifest_and_files(self):
        out = self.s['out']
        manifest = strict_load(out/'figure_manifest.json')
        self.assertEqual(len(manifest), 15)
        self.assertEqual({f['id'] for f in manifest}, expected_figure_ids())
        self.assertEqual(set(self.s['figures']), expected_figure_ids())
        for figure in manifest:
            with self.subTest(figure=figure['id']):
                self.assertEqual(set(figure), {'id', 'title', 'png', 'svg', 'source_table', 'nonblank'})
                self.assertIs(figure['nonblank'], True)
                self.assertEqual(figure['png'], f"figures/{figure['id']}.png")
                self.assertEqual(figure['svg'], f"figures/{figure['id']}.svg")
                self.assertEqual(figure['source_table'],
                                 'models.csv' if figure['id'].startswith('baseline_') else 'sensitivity.csv')
                self.assertTrue((out/figure['source_table']).is_file())
                with Image.open(out/figure['png']) as image:
                    pixels = np.asarray(image.convert('RGB'), float)
                self.assertGreater(min(pixels.shape[:2]), 200)
                self.assertGreater(float(pixels.std()), 1.)
                svg = ET.parse(out/figure['svg']).getroot()
                self.assertTrue(svg.tag.endswith('svg'))
                self.assertGreater(len(list(svg.iter())), 50)
                self.assertIn(self.s['figures'][figure['id']]['suptitle'].split('\n')[0], figure['title'])

    def test_no_text_overlap_or_clipping(self):
        for identifier, snapshot in sorted(self.s['figures'].items()):
            with self.subTest(figure=identifier):
                self.assertEqual(snapshot['problems'], [])

    def test_local_links_exist(self):
        out = self.s['out']
        page = (out/'REPORT.html').read_text(encoding='utf-8')
        markdown = (out/'REPORT.md').read_text(encoding='utf-8')
        html_links = re.findall(r'(?:href|src)=["\']([^"\']+)["\']', page)
        md_links = re.findall(r'\]\(([^)\s]+)\)', markdown)
        manifest = strict_load(out/'figure_manifest.json')
        for links in (html_links, md_links):
            for figure in manifest:
                self.assertIn(figure['png'], links)
                self.assertIn(figure['svg'], links)
            for name in ('models.csv', 'sensitivity.csv', 'facts.json', 'report_facts.json', 'figure_manifest.json',
                         'report_effects.json', 'report_stress_ranges.json', 'report_reason_codes.json'):
                self.assertIn(name, links)
            for link in links:
                with self.subTest(link=link):
                    self.assertFalse(link.startswith(('http:', 'https:', '/')) or ':' in link or '..' in link)
                    self.assertTrue((out/link.split('#')[0]).is_file(), link)

    def test_report_text_states_boundaries(self):
        page = (self.s['out']/'REPORT.html').read_text(encoding='utf-8')
        markdown = (self.s['out']/'REPORT.md').read_text(encoding='utf-8')
        self.assertTrue(page.startswith('<!doctype html>'))
        for text in ('PROVISIONAL', 'USER_AUTHORIZED_EXPLORATORY_ONLY', 'judge=null', '20／150秒',
                     '因果', '沒有獨立速度', 'CR1', 'bounded', '儀器', '不是新增獨立n', '三時間段',
                     '96', '144', 'hittcount', '研究者最終保留判定', 'Bonferroni', '不是CI'):
            with self.subTest(text=text):
                self.assertIn(text, page)
                self.assertIn(text, markdown)

    def test_reason_codes_complete(self):
        codes = strict_load(self.s['out']/'report_reason_codes.json')
        reasons = {m['reason'] or 'NOT_ESTIMABLE_UNSPECIFIED' for m in self.s['models'] if m['status'] != 'ESTIMATED'}
        self.assertEqual({row['reason'] for row in codes}, reasons)
        self.assertEqual(len({row['code'] for row in codes}), len(codes))
        page = (self.s['out']/'REPORT.html').read_text(encoding='utf-8')
        for row in codes:
            self.assertIn(row['code']+'：'+row['reason'], page)

    def test_effects_table_keeps_none_and_binds_values(self):
        effects = strict_load(self.s['out']/'report_effects.json')
        self.assertEqual(len(effects), 6480)
        index = self.index()
        seen = set()
        for row in effects:
            key = tuple(row[k] for k in KEY)
            seen.add(key)
            model = index[key]
            for field in ('status', 'reason', 'beta', 'partial_r', 'n_observations', 'n_subjects',
                          'recording_ids', 'analysis_role'):
                self.assertEqual(row[field], model.get(field), field)
            if model['status'] != 'ESTIMATED':
                self.assertIsNone(row['beta'])
                self.assertIsNone(row['partial_r'])
            if model['scenario_axis'] == 'baseline':
                coefficient = (model.get('coefficients') or {}).get(model['metric']+'_W', {})
                self.assertEqual(row['simultaneous_ci_low'], coefficient.get('simultaneous_ci_low'))
                self.assertEqual(row['simultaneous_ci_high'], coefficient.get('simultaneous_ci_high'))
                self.assertEqual(row['family'], 96 if model['outcome'] == 'Score' else 144)
            else:
                self.assertFalse({'simultaneous_ci_low', 'simultaneous_ci_high', 'p', 'se', 'covariance'} & set(row))
        self.assertEqual(seen, set(index))
        changes = strict_load(self.s['out']/'report_cohort_changes.json')
        self.assertEqual(changes, json.loads(json.dumps(self.s['sensitivity'])))

    def test_baseline_figures_bind_all_cells(self):
        index = self.index()
        codes = {row['reason']: row['code'] for row in strict_load(self.s['out']/'report_reason_codes.json')}
        ts = self.c['thresholds_mm_s']
        for outcome in OUTCOMES:
            tasks = [t for t in self.c['tasks'] if outcome in self.c['endpoints'][t]]
            if outcome == 'hittcount':
                self.assertEqual(tasks, ['LargeFlick', 'SmallFlick'])
            for field in ('beta', 'partial_r'):
                snapshot = self.s['figures'][f'baseline_{outcome}_{field}']
                self.assertEqual(len(snapshot['axes']), len(tasks)*2)
                family = 96 if outcome == 'Score' else 144
                if field == 'beta':
                    self.assertIn(f'Bonferroni simultaneous 95% CI; family {family}', snapshot['suptitle'])
                else:
                    self.assertIn('no confidence interval', snapshot['suptitle'])
                panels = iter(snapshot['axes'])
                for task in tasks:
                    for metric in METRICS:
                        ax = next(panels)
                        with self.subTest(outcome=outcome, field=field, task=task, metric=metric):
                            self.assertEqual(ax['title'], f'{task} | {outcome} | {metric}')
                            self.assertEqual(ax['xticklabels'], [str(t) for t in ts])
                            sets = {kind: [index[task, outcome, metric, 'baseline', 'baseline', t, kind] for t in ts]
                                    for kind in (COMMON, 'AVAILABLE')}
                            series = {line['label'][0]: line for line in ax['lines'] if line['label'] in
                                      ('C: COMMON_ALL_THRESHOLDS', 'A: AVAILABLE')}
                            self.assertEqual(set(series), {'C', 'A'})
                            for letter, kind, offset in (('C', COMMON, -.04), ('A', 'AVAILABLE', .04)):
                                np.testing.assert_allclose(series[letter]['x'], np.arange(len(ts))+offset)
                                np.testing.assert_array_equal(series[letter]['y'], nan_list(sets[kind], field))
                            expected_segments = []
                            for kind, offset in ((COMMON, -.04), ('AVAILABLE', .04)):
                                for i, model in enumerate(sets[kind]):
                                    if model['status'] == 'ESTIMATED':
                                        coefficient = model['coefficients'][metric+'_W']
                                        expected_segments.append((i+offset, coefficient['simultaneous_ci_low'],
                                                                  coefficient['simultaneous_ci_high']))
                            if field == 'beta':
                                actual = sorted((s[0][0], s[0][1], s[1][1]) for s in ax['segments'])
                                self.assertEqual(len(actual), len(expected_segments))
                                np.testing.assert_allclose(actual, sorted(expected_segments), rtol=1e-12, atol=1e-12)
                            else:
                                self.assertEqual(ax['line_collections'], 0)
                                self.assertEqual(ax['ylim'], [-1.05, 1.05])
                            table = ax['tables'][0]
                            for row_number, kind in ((1, COMMON), (2, 'AVAILABLE')):
                                for column, model in enumerate(sets[kind]):
                                    text = f"{model['n_observations']}/{model['n_subjects']}"
                                    if model['status'] != 'ESTIMATED':
                                        text += ' '+codes[model['reason'] or 'NOT_ESTIMABLE_UNSPECIFIED']
                                    self.assertEqual(table[f'{row_number},{column}'], text)
                            nothing = all(m['status'] != 'ESTIMATED' for kind in sets for m in sets[kind])
                            self.assertEqual(any('NOT ESTIMABLE' in t for t in ax['texts']), nothing)
                legend = ' '.join(snapshot['fig_texts'])
                for reason, code in codes.items():
                    self.assertIn(code+'='+reason, legend)

    def test_stress_figures_and_ranges_bind_all_cells(self):
        index = self.index()
        ts = self.c['thresholds_mm_s']
        ranges = {(r['task'], r['outcome'], r['metric'], r['scenario_axis'], r['threshold_mm_s'], r['set_kind']): r
                  for r in strict_load(self.s['out']/'report_stress_ranges.json')}
        self.assertEqual(len(ranges), 3*(4*2+4*2+2*2)*6*2)
        for axis in STRESS_AXES:
            scenarios = [s['id'] for s in self.c['axes'][axis]]
            baseline_id = 'min_0.1_gap_0.05' if axis == 'rule_grid' else 'baseline'
            for outcome in OUTCOMES:
                tasks = [t for t in self.c['tasks'] if outcome in self.c['endpoints'][t]]
                snapshot = self.s['figures'][f'stress_{axis}_{outcome}']
                self.assertEqual(len(snapshot['axes']), len(tasks)*len(METRICS)*2)
                self.assertIn('NOT CI', snapshot['suptitle'])
                panels = iter(snapshot['axes'])
                for task in tasks:
                    for metric in METRICS:
                        for kind in (STRESS_COMMON, 'AVAILABLE'):
                            ax = next(panels)
                            with self.subTest(axis=axis, outcome=outcome, task=task, metric=metric, kind=kind):
                                label = 'COMMON axis x 6T' if kind == STRESS_COMMON else 'AVAILABLE'
                                self.assertEqual(ax['title'], f'{task} | {metric} | {label}')
                                self.assertEqual(ax['line_collections'], 0)
                                medians, references = [], []
                                for t in ts:
                                    cells = [index[task, outcome, metric, axis, s, t, kind] for s in scenarios]
                                    reference = index[task, outcome, metric, axis, baseline_id, t, kind]
                                    finite = [m['partial_r'] for m in cells if m['partial_r'] is not None]
                                    row = ranges[task, outcome, metric, axis, t, kind]
                                    self.assertEqual(row['configured_scenarios'], len(scenarios))
                                    self.assertEqual(row['estimated_scenarios'], len(finite))
                                    self.assertEqual(row['partial_r_min'], min(finite) if finite else None)
                                    self.assertEqual(row['partial_r_max'], max(finite) if finite else None)
                                    median = float(np.median(finite)) if finite else None
                                    self.assertEqual(row['partial_r_median'], median)
                                    self.assertEqual(row['baseline_scenario_id'], baseline_id)
                                    self.assertEqual(row['baseline_partial_r'], reference['partial_r'])
                                    self.assertEqual(row['scenarios_with_baseline_recording_ids'],
                                        sum(set(m['recording_ids']) == set(reference['recording_ids']) for m in cells))
                                    self.assertEqual(row['n_observations_min'], min(m['n_observations'] for m in cells))
                                    self.assertEqual(row['n_subjects_max'], max(m['n_subjects'] for m in cells))
                                    self.assertEqual(row['reason_counts'], dict(Counter(
                                        m['reason'] or 'NOT_ESTIMABLE_UNSPECIFIED' for m in cells if m['status'] != 'ESTIMATED')))
                                    self.assertEqual(row['range_kind'], 'SCENARIO_RANGE_NOT_CONFIDENCE_INTERVAL')
                                    medians.append(math.nan if median is None else median)
                                    references.append(math.nan if reference['partial_r'] is None else reference['partial_r'])
                                lines = {line['label']: line for line in ax['lines']}
                                np.testing.assert_array_equal(lines['Scenario median (NOT pooled data)']['y'], medians)
                                np.testing.assert_array_equal(lines['Same-axis baseline / same cohort kind']['y'], references)
                                nothing = all(math.isnan(v) for v in medians)
                                self.assertEqual(any('NOT ESTIMABLE' in t for t in ax['texts']), nothing)

    def test_presentation_oracle_passes(self):
        presentation_oracle(self.s['out'], self.s['models'])


class AllNonestimableReportTests(_ReportCase, unittest.TestCase):
    name = 'all_nonestimable'

    def test_every_cell_not_estimable_and_plotted_as_gap(self):
        self.assertTrue(all(m['status'] == 'NOT_ESTIMABLE' for m in self.s['models']))
        for identifier, snapshot in self.s['figures'].items():
            for ax in snapshot['axes']:
                with self.subTest(figure=identifier, panel=ax['title']):
                    self.assertTrue(any('NOT ESTIMABLE' in t for t in ax['texts']))
                    for line in ax['lines']:
                        if not line['label'].startswith('_'):
                            self.assertTrue(all(math.isnan(v) for v in line['y']), line['label'])
                    self.assertEqual(ax['segments'], [])
        facts = strict_load(self.s['out']/'facts.json')
        self.assertEqual(facts['estimated_counts_by_role'], {r: 0 for r in ROLES})
        self.assertEqual(facts['nonestimable_counts_by_role'], {'BASELINE_EXPLORATORY': 240, 'DESCRIPTIVE_STRESS': 6240})


class EstimableReportTests(_ReportCase, unittest.TestCase):
    name = 'estimable'

    def test_fixture_is_discriminating(self):
        index = self.index()
        estimated = [m for m in self.s['models'] if m['status'] == 'ESTIMATED']
        self.assertGreater(sum(m['scenario_axis'] == 'baseline' for m in estimated), 50)
        # The T=50 missing median removes that recording from COMMON at every T.
        common = index['LargeFlick', 'Score', 'moving_speed_median', 'baseline', 'baseline', 1, COMMON]
        available = index['LargeFlick', 'Score', 'moving_speed_median', 'baseline', 'baseline', 1, 'AVAILABLE']
        self.assertEqual(common['status'], 'ESTIMATED')
        self.assertEqual(set(available['recording_ids'])-set(common['recording_ids']), {'synthetic_0_B_1'})
        self.assertNotEqual(common['beta'], available['beta'])
        mixed = [index['LargeFlick', 'Score', 'moving_speed_median', 'filter', s['id'], 1, 'AVAILABLE']['status']
                 for s in self.c['axes']['filter']]
        self.assertIn('ESTIMATED', mixed)
        self.assertIn('NOT_ESTIMABLE', mixed)

    def test_beta_simultaneous_ci_uses_fixed_family_bonferroni(self):
        checked = 0
        for model in self.s['models']:
            if model['scenario_axis'] != 'baseline' or model['status'] != 'ESTIMATED':
                continue
            coefficient = model['coefficients'][model['metric']+'_W']
            family = 96 if model['outcome'] == 'Score' else 144
            critical = stats.t.ppf(1-.05/(2*family), model['clusters_df'])
            self.assertEqual(model['beta'], coefficient['estimate'])
            np.testing.assert_allclose([coefficient['simultaneous_ci_low'], coefficient['simultaneous_ci_high']],
                [model['beta']-critical*coefficient['se'], model['beta']+critical*coefficient['se']], rtol=1e-12, atol=1e-12)
            self.assertLess(coefficient['simultaneous_ci_low'], coefficient['ci_low'])
            checked += 1
        self.assertEqual(checked, 72)

    def test_partial_r_point_estimate_drawn_without_interval(self):
        snapshot = self.s['figures']['baseline_Score_partial_r']
        ax = snapshot['axes'][0]
        model = self.index()['LargeFlick', 'Score', 'low_speed_fraction', 'baseline', 'baseline', 1, COMMON]
        self.assertEqual(model['status'], 'ESTIMATED')
        series = next(line for line in ax['lines'] if line['label'].startswith('C:'))
        self.assertEqual(series['y'][0], model['partial_r'])
        self.assertTrue(-1 <= model['partial_r'] <= 1)
        self.assertEqual(ax['segments'], [])
        self.assertEqual(snapshot['axes'][2]['title'], 'SmallFlick | Score | low_speed_fraction')
        self.assertTrue(any('NOT ESTIMABLE' in t for t in snapshot['axes'][2]['texts']))


class ReportGuardTests(unittest.TestCase):
    """Fast refusal paths; raise before any figure is drawn."""

    @classmethod
    def setUpClass(cls):
        cls.c = config()
        prepared, fitted, sensitivity = produce('all_nonestimable', cls.c)
        cls.models, cls.sensitivity, cls.prepared = fitted['models'], sensitivity, prepared

    def _attempt(self, models, write_tables=True):
        with tempfile.TemporaryDirectory(prefix='association_report_guard_') as temp:
            out = Path(temp)/'out'
            out.mkdir()
            if write_tables:
                (out/'models.csv').write_text('x\n', encoding='utf-8')
                (out/'sensitivity.csv').write_text('x\n', encoding='utf-8')
            build_report(out, models, [], self.prepared, self.sensitivity, {}, self.c)

    def test_missing_cell_rejected(self):
        with self.assertRaisesRegex(ValueError, 'REPORT_REQUIRES_ALL_FIXED_MODEL_CELLS'):
            self._attempt(self.models[1:])

    def test_duplicate_cell_rejected(self):
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_REPORT_MODEL_KEY'):
            self._attempt(self.models+[self.models[0]])

    def test_nonestimable_zero_effect_rejected(self):
        for field in ('beta', 'partial_r'):
            models = deepcopy(self.models)
            models[0][field] = 0.
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'NONESTIMABLE_REPORT_EFFECT_MUST_BE_NULL'):
                self._attempt(models)

    def test_shrunk_family_rejected(self):
        models = deepcopy(self.models)
        baseline = next(m for m in models if m['scenario_axis'] == 'baseline' and m['outcome'] == 'Score')
        baseline['family'] = 95
        with self.assertRaisesRegex(ValueError, 'REPORT_FIXED_FAMILY_MISMATCH'):
            self._attempt(models)

    def test_missing_source_tables_rejected(self):
        with self.assertRaisesRegex(ValueError, 'MISSING_REPORT_SOURCE_TABLE'):
            self._attempt(self.models, write_tables=False)


if __name__ == '__main__':
    unittest.main()
