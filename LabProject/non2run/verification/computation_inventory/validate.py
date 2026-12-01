"""Synthetic M0/mutation runner. Mutates disposable copies, never the worktree."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from preflight import sha
from scaffold import TARGETS

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
MUTANTS = {
 'filtering': [
  ('cutoff_shift', "sos = signal.butter(order, cutoff if count == 2 else cutoff[0]", "sos = signal.butter(order, cutoff * .9 if count == 2 else cutoff[0] * .9"),
  ('one_way_phase', "output = signal.sosfiltfilt(sos, data, axis=0, padtype=padtype, padlen=padlen)", "output = signal.sosfilt(sos, data, axis=0)")],
 'mvc_preprocess': [
  ('omit_rectification', 'return np.abs(finite_array(data, 2))', 'return finite_array(data, 2)'),
  ('window_sum', 'mean = np.mean(windows, axis=1)', 'mean = np.sum(windows, axis=1)'),
  ('mean_square_not_rms', 'rms = np.sqrt(np.mean(np.square(windows), axis=1))', 'rms = np.mean(np.square(windows), axis=1)'),
  ('point_minimum', 'return np.max(finite_array(data, 2), axis=0)', 'return np.min(finite_array(data, 2), axis=0)'),
  ('cross_trial_minimum', 'return np.max(finite_array(maxima, 2), axis=0)', 'return np.min(finite_array(maxima, 2), axis=0)')],
 'calibration': [
  ('origin_sign', 'result = basis @ (point - origin)', 'result = basis @ (point + origin)'),
  ('inverse_transpose', 'result = basis.T @ point + origin', 'result = basis @ point + origin'),
  ('zup_sign', 'np.array([1, 1, -1])', 'np.array([1, 1, 1])')],
 'segment_frames': [
  ('cross_direction', 'x = np.cross(y, cross_seed / lengths[1])', 'x = np.cross(cross_seed / lengths[1], y)'),
  ('left_as_right', 'return _triad(ulnar - (lateral + medial) / 2, ulnar - radial)', 'return _triad((lateral + medial) / 2 - ulnar, radial - ulnar)')],
 'joint_rotation': [
  ('distal_transpose', 'relative = proximal @ np.swapaxes(distal, -1, -2)', 'relative = proximal @ distal'),
  ('offset_direction', 'relative = offset.T @ relative', 'relative = offset @ relative')],
 'kinematic_angles': [
  ('angle_unit', 'return np.degrees(np.arccos(cosine))', 'return np.arccos(cosine)'),
  ('ignore_intrinsic', "seq = sequence.upper() if convention == 'intrinsic' else sequence", 'seq = sequence')],
 'normalization': [
  ('positional', 'aligned = np.array([denominators[denominator_channels.index(c)] for c in channels])', 'aligned = denominators'),
  ('signed_percent', 'values = np.abs(data) / aligned * 100', 'values = data / aligned * 100'),
  ('promote_formal', 'formal_usable=False', 'formal_usable=True')],
 'peak_detection': [
  ('drop_search_origin', 'return indices + lo', 'return indices'),
  ('ignore_polarity', "search_data = data[lo:hi] if polarity == 'positive' else -data[lo:hi]", 'search_data = data[lo:hi]'),
  ('exclude_equal_height', 'find_peaks(search_data, height=height)', 'find_peaks(search_data, height=np.nextafter(float(height), np.inf))')],
 'peak_windows': [
  ('include_right_endpoint', "indices = np.searchsorted(times, bounds, side='left')", "indices = np.column_stack([np.searchsorted(times, bounds[:, 0], side='left'), np.searchsorted(times, bounds[:, 1], side='right')])"),
  ('window_mean_sum', 'mean = np.array([np.mean(data[lo:hi]) for lo, hi in indices])', 'mean = np.array([np.sum(data[lo:hi]) for lo, hi in indices])'),
  ('clip_incomplete', "if np.any(bounds[:, 0] < times[0]) or np.any(bounds[:, 1] > times[-1] + 1 / fs):", 'if False:')],
 'spectral_metrics': [
  ('exchange_mass', "mass = magnitude if weighting == 'amplitude' else magnitude ** 2", "mass = magnitude ** 2 if weighting == 'amplitude' else magnitude"),
  ('erase_candidate_grid', 'frequencies = np.linspace(0, np.ceil(fs / 2), count)', 'frequencies = np.fft.fftfreq(len(data), 1 / fs)[:count]'),
  ('slope_intercept', 'float(linregress(x, y).slope)', 'float(linregress(x, y).intercept)')],
 'window_summary': [
  ('sample_not_population_sd', 'np.std(data, axis=0, ddof=0)', 'np.std(data, axis=0, ddof=1)'),
  ('event_mean_max', 'mean=np.mean(means, axis=0)', 'mean=np.max(means, axis=0)'),
  ('event_max_mean', 'max=np.max(maxima, axis=0)', 'max=np.mean(maxima, axis=0)'),
  ('group_sum', 'np.mean(values[[k == g for k in keys]], axis=0)', 'np.sum(values[[k == g for k in keys]], axis=0)')],
 'ellipse_metrics': [
  ('population_covariance', 'np.cov(points, rowvar=False, ddof=1)', 'np.cov(points, rowvar=False, ddof=0)'),
  ('area_without_sqrt', 'area_factor * np.pi * np.sqrt(np.prod(eigenvalues))', 'area_factor * np.pi * np.prod(eigenvalues)'),
  ('inverse_axis_ratio', 'np.sqrt(max(eigenvalues) / min(eigenvalues))', 'np.sqrt(min(eigenvalues) / max(eigenvalues))')],
}


def sources():
    paths = [UNIT / 'tools' / (n + '.py') for n in TARGETS]
    paths += [UNIT / 'tools/scientific_contracts.py', UNIT / 'tests/test_scientific_units.py']
    paths += [p for p in HERE.glob('*.py')]
    paths += [UNIT / 'verification' / n / f for n in TARGETS for f in ['SPEC.md', 'inputs.py', 'checks.py', 'impact.py']]
    return {p.relative_to(UNIT).as_posix(): sha(p) for p in sorted(paths)}


def child(column, unit):
    sys.path.insert(0, str(HERE))
    from checks_catalog import CLASSES
    measured = {}
    class Result(unittest.TextTestResult):
        def stopTest(self, test):
            measured[test.id()] = getattr(test, 'measurement', {})
            super().stopTest(test)
    suite = unittest.defaultTestLoader.discover('tests') if column == 'repo' else unittest.defaultTestLoader.loadTestsFromTestCase(CLASSES[unit])
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, resultclass=Result).run(suite)
    record = dict(run=result.testsRun, failures=[t.id() for t, _ in result.failures],
        errors=[t.id() for t, _ in result.errors], skipped=len(result.skipped), measurements=measured if column != 'repo' else {})
    if not result.wasSuccessful():
        record['detail'] = stream.getvalue().replace(str(UNIT), '<unit>').replace(str(REPO), '<repo>')
    print(json.dumps(record))
    return 0 if result.wasSuccessful() else 1


def run(work, column, unit):
    p = subprocess.run([sys.executable, '-B', str(work / 'verification/computation_inventory/validate.py'),
                        '--child', column, unit], cwd=work, capture_output=True, text=True, encoding='utf-8')
    try:
        result = json.loads(p.stdout)
    except (ValueError, TypeError):
        result = dict(run=0, failures=[], errors=['runner_crash'], skipped=0, detail=p.stderr)
    result['exit_code'] = p.returncode
    return result


def copy_tree(work):
    for folder in ['tools', 'tests', 'verification']:
        shutil.copytree(UNIT / folder, work / folder, ignore=shutil.ignore_patterns('__pycache__'))
    for filename in ['candidate.py', 'repro_audit.py']:
        path = work / 'tools' / filename
        content = path.read_text(encoding='utf-8')
        path.write_text(content.replace('REPO = Path(__file__).resolve().parents[3]', 'REPO = Path(' + repr(str(REPO)) + ')'), encoding='utf-8')


def main():
    before = sources()
    baselines = {}
    with tempfile.TemporaryDirectory(prefix='asymmetry_M0_') as td:
        work = Path(td)
        copy_tree(work)
        repo = run(work, 'repo', 'filtering')
        for unit in TARGETS:
            baselines[unit] = dict(repo=repo, checks=run(work, 'checks', unit))
    for unit, baseline in baselines.items():
        # Failed M0 is saved independently and stops mutation, never silently replaced.
        if any(baseline[c]['exit_code'] for c in ['repo', 'checks']):
            path = UNIT / 'verification' / unit / 'M0_PRECHECK.json'
            assert not path.exists()
            path.write_text(json.dumps(baseline, indent=2) + '\n', encoding='utf-8', newline='\n')
            print('FAIL M0', unit, flush=True)
            return 1
    for unit in TARGETS:
        results = []
        # A fresh unit copy; fresh subprocesses for every mutant/column. Restore the
        # one changed source after each run instead of copying immutable evidence again.
        with tempfile.TemporaryDirectory(prefix='asymmetry_mutation_') as td:
            work = Path(td)
            copy_tree(work)
            for name, old, new in MUTANTS[unit]:
                path = work / 'tools' / (unit + '.py')
                original_bytes = path.read_bytes()
                content = path.read_text(encoding='utf-8')
                assert content.count(old) == 1, (unit, name)
                path.write_text(content.replace(old, new), encoding='utf-8')
                result = dict(name=name, repo=run(work, 'repo', unit), checks=run(work, 'checks', unit))
                for column in ['repo', 'checks']:
                    result[column]['new_failures'] = sorted(set(result[column]['failures']) - set(baselines[unit][column]['failures']))
                    result[column]['new_errors'] = sorted(set(result[column]['errors']) - set(baselines[unit][column]['errors']))
                result['killed_by_assertion'] = (any(result[c]['new_failures'] for c in ['repo', 'checks'])
                    and all(not result[c]['new_errors'] for c in ['repo', 'checks'])
                    and all(result[c]['exit_code'] in (0, 1) for c in ['repo', 'checks']))
                results.append(result)
                print(unit, name, 'assertions', len(result['repo']['new_failures']), len(result['checks']['new_failures']),
                      'errors', len(result['repo']['new_errors']), len(result['checks']['new_errors']), flush=True)
                path.write_bytes(original_bytes)
        record = dict(baseline=baselines[unit], mutants=results,
            all_discriminated=all(r['killed_by_assertion'] for r in results), sources_stable=before == sources(),
            m0_reds_subtracted=True, sources=before,
            scope='Unmodified full repo suite and independent per-unit checks, disposable complete tools/tests/verification copies.')
        (UNIT / 'verification' / unit / 'CHECKS.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8', newline='\n')
        if not record['all_discriminated'] or not record['sources_stable']:
            return 1
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--child':
        raise SystemExit(child(sys.argv[2], sys.argv[3]))
    raise SystemExit(main())
