"""Pure synthetic evidence, scalar/BA crosscheck, scratch mutants, repository regression."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import dump, sha
from checks import CONFIG, scan_oracle
from inputs import build
import motion_time_validation as m


def suite(command, cwd):
    p = subprocess.run([sys.executable, '-B', *command], cwd=cwd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    log = p.stdout+p.stderr
    ran = re.search(r'Ran (\d+) tests?', log)
    failure, error = re.search(r'failures=(\d+)', log), re.search(r'errors=(\d+)', log)
    return dict(exit_code=p.returncode, tests=int(ran[1]) if ran else None,
        assertion_failures=int(failure[1]) if failure else 0,
        errors=int(error[1]) if error else (1 if ran is None or 'Traceback' in log and failure is None else 0), log=log)


def mutants(out):
    changes = [
        ('speed_fs', 'motion_time_validation.py', 'axis=1)*fs', 'axis=1)/fs'),
        ('unit_scale', 'motion_time_validation.py', 'raw*length_to_mm', 'raw'),
        ('centroid_sum', 'motion_time_validation.py', '[:, :, :2].mean(axis=1)', '[:, :, :2].sum(axis=1)'),
        ('z_horizontal', 'motion_time_validation.py', 'filtered[:, :, :2]', 'filtered[:, :, 1:]'),
        ('double_filter', 'motion_time_validation.py', 'xy = filtered', "filtered = signal.sosfiltfilt(sos, filtered, axis=0, padtype=f['padtype'], padlen=f['padlen'])\n    xy = filtered"),
        ('validity', 'motion_time_validation.py', '(residual < 0).any()', 'False'),
        ('identity_gate', 'motion_time_validation.py', "ref.get('c3d_sha256') != meta.get('c3d_sha256')", 'False'),
        ('evidence_gate', 'motion_time_validation.py', "ref.get('evidence_verified') is not True", 'False'),
        ('sync_gate', 'motion_time_validation.py', "max(abs(x) for x in residuals) > ref['sync_uncertainty_s']+1e-12", 'False'),
        ('precision_gate', 'motion_time_validation.py', 'ref[key] > limit', 'False'),
        ('split_leakage', 'motion_time_validation.py', 'if setting & acceptance:', 'if False:'),
        ('time_uncertainty', 'motion_time_validation.py', "u = ref['sync_uncertainty_s']+abs(a)*ref['time_resolution_s']/2", 'u = 0.'),
        ('clock_mapping', 'motion_time_validation.py', "a*seg['start_s']+b, a*seg['end_s']+b", "seg['start_s'], seg['end_s']"),
        ('reference_velocity', 'motion_time_validation.py', "target[nominal & confident] = seg['speed_mm_s']", "target[nominal & confident] = seg['speed_mm_s']*2"),
        ('boundary_sign', 'motion_time_validation.py', '(c-a)/fs', '(a-c)/fs'),
        ('fraction', 'motion_time_structure.py', 'float((~moving).mean())', 'float(moving.mean())'),
        ('equality', 'motion_time_structure.py', 'moving = s > threshold', 'moving = s >= threshold'),
        ('minimum', 'motion_time_structure.py', '(b-a)/fs < minimum-1e-12', '(b-a)/fs > minimum+1e-12'),
        ('gap', 'motion_time_structure.py', '(b-a)/fs < gap-1e-12', '(b-a)/fs > gap+1e-12'),
        ('origin', 'motion_time_structure.py', '[offset+a, offset+b]', '[a, b]'),
        ('denominator', 'motion_time_structure.py', 'exposure_s=len(s)/fs', 'exposure_s=(len(s)+1)/fs'),
        ('median', 'motion_time_structure.py', 'np.median(s[moving])', 'np.mean(s[moving])')]
    rows = [];baseline_sources = {}
    with tempfile.TemporaryDirectory(prefix='motion_validation_mutants_') as tmp:
        scratch = Path(tmp)/'unit'
        shutil.copytree(UNIT/'tools', scratch/'tools', ignore=shutil.ignore_patterns('__pycache__'))
        for folder in ('motion_time_validation', 'motion_time_structure'):
            shutil.copytree(UNIT/'verification'/folder, scratch/'verification'/folder,
                ignore=shutil.ignore_patterns('__pycache__', 'evidence_*', 'BASELINE.json'))
        shutil.copytree(UNIT/'tests', scratch/'tests', ignore=shutil.ignore_patterns('__pycache__'))
        originals = {name:(scratch/'tools'/name).read_bytes() for name in {x[1] for x in changes}}
        import hashlib
        baseline_sources = {name:hashlib.sha256(value).hexdigest() for name,value in originals.items()}
        for label, name, old, new in [('M0', '', '', ''), *changes]:
            if name:
                content = originals[name].decode('utf-8')
                assert old in content, label
                (scratch/'tools'/name).write_text(content.replace(old, new), encoding='utf-8', newline='\n')
            check = suite(['verification/motion_time_validation/checks.py'], scratch)
            repo = suite(['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_motion_*.py'], scratch)
            rows.append(dict(mutant=label, checks=check, repository=repo))
            if name: (scratch/'tools'/name).write_bytes(originals[name])
    for row in rows:
        row['classification'] = ('baseline' if row['mutant'] == 'M0' else
            'assertion_killed' if row['checks']['assertion_failures'] > 0 and row['checks']['errors'] == 0
            and row['repository']['assertion_failures'] > 0 and row['repository']['errors'] == 0 else 'SURVIVED_OR_ERROR')
    dump(out/'mutations.json', dict(rows=rows, baseline_sources_sha256=baseline_sources, shared_repo_acceptance_cases=True,
        related_test_files=['test_motion_time_structure.py', 'test_motion_time_validation.py', 'test_motion_reference_inventory.py']))
    assert rows[0]['checks']['exit_code'] == rows[0]['repository']['exit_code'] == 0
    assert all(r['classification'] == 'assertion_killed' for r in rows[1:])
    return rows


def synthetic(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none', 'font.family':'DejaVu Sans'})
    (out/'figures').mkdir()
    results, independent, examples = [], [], []
    for case in build():
        meta = case['meta'];fs = meta['fs'];lo, hi = meta['raw_indices']
        raw = m.raw_speed(case['points'], case['residual'], fs, lo, hi, 1, CONFIG)
        # Independent transfer-function implementation on the raw centroid.
        b, a = signal.butter(2, CONFIG['filter']['cutoff_hz'], fs=fs)
        xy = signal.filtfilt(b, a, case['points'][lo:hi, :, :2].mean(axis=1), axis=0, padtype='odd', padlen=9)
        oracle_speed = np.array([fs*np.hypot(*(xy[i+1]-xy[i])) for i in range(len(xy)-1)])
        max_error = float(np.max(abs(raw['speed']-oracle_speed)))
        assert max_error < 1e-8
        for threshold in CONFIG['thresholds_mm_s']:
            result = m.compare(raw, case['reference'], meta, threshold, CONFIG)
            mask = scan_oracle(oracle_speed, fs, threshold)
            z = result['summary']
            # At exact threshold, round-off can change a synthetic constant; compare
            # the segmentation oracle on the same numeric values separately.
            same_values = scan_oracle(raw['speed'], fs, threshold)
            np.testing.assert_array_equal(m.segment_speed(raw['speed'], fs, threshold, .1, .05), same_values)
            assert abs(z['low_speed_fraction']-sum(not x for x in same_values)/len(same_values)) < 1e-12
            pooled = sorted(float(v) for v, moving in zip(raw['speed'], same_values) if moving)
            mid = len(pooled)//2
            median = (pooled[mid] if len(pooled) % 2 else (pooled[mid-1]+pooled[mid])/2) if pooled else None
            assert z['moving_speed_median'] == median
            segments = z['segments']
            assert segments[0]['raw_interval'][0] == lo and segments[-1]['raw_interval'][1] == hi-1
            assert all(x['raw_interval'][1] == y['raw_interval'][0] for x,y in zip(segments, segments[1:]))
            assert abs(sum(s['duration_s'] for s in segments)-(hi-lo-1)/fs) < 1e-10
            result.update(recording_id=case['name'], fs=fs, tracking_quality=case['quality'], data_kind='SYNTHETIC')
            results.append(result)
            independent.append(dict(recording_id=case['name'], threshold_mm_s=threshold,
                ba_speed_max_difference=max_error, ba_mask_disagreement_intervals=int((mask != same_values).sum()),
                scalar_summary_partition_passed=True, same_values_mask_oracle_passed=True,
                exact_threshold_roundoff_caution=case['name'].startswith('equal')))
        if case['name'].startswith(('switch_', 'short_', 'stationary_')) and case['quality'] != 'independent':
            summary = m.summarize(raw['speed'], fs, 5, CONFIG, lo)
            t = (lo+np.arange(len(raw['speed'])))/fs
            truth = np.zeros(len(t))
            for s in case['reference']['segments']:
                truth[(t >= s['start_s']) & (t < s['end_s'])] = s['speed_mm_s']
            fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7), constrained_layout=True)
            axes[0].plot(t, raw['speed'], label='Estimated speed')
            axes[0].step(t, truth, where='post', label='Analytic reference', alpha=.7)
            axes[0].axhline(5, color='black', ls='--', label='Illustration T=5 (unvalidated)')
            axes[0].set_ylabel('mm/s'); axes[0].legend(fontsize=8, loc='upper right')
            axes[1].step(t, raw['speed'] > 5, where='post', label='Before rules')
            axes[1].step(t, m.segment_speed(raw['speed'], fs, 5, .1, .05), where='post', label='After rules', alpha=.7)
            axes[1].set_ylabel('Moving (0/1)');axes[1].legend(fontsize=8)
            axes[2].plot(np.arange(lo, hi)/fs, raw['centroid_xy_mm'][:, 0]);axes[2].set_ylabel('Centroid X (mm)')
            axes[2].set_xlabel('Original sample / native fs (s)')
            fig.suptitle('SYNTHETIC ONLY: '+case['name']+'; noise sigma=0.1 mm if present')
            for ext in ('png', 'svg'):fig.savefig(out/'figures'/f"{case['name']}.{ext}", dpi=150)
            plt.close(fig)
            examples.append(dict(recording_id=case['name'], raw_indices=[lo, hi], fs=fs,
                summary_T5=summary, figure=f"figures/{case['name']}.png"))
    dump(out/'synthetic_results.json', results)
    dump(out/'independent_checks.json', independent)
    dump(out/'examples.json', examples)
    dump(out/'impact.json', [dict(recording_id=r['recording_id'], threshold_mm_s=r['threshold_mm_s'],
        signal_rule_impact=r['signal_rule_impact'], nominal_reference_rule_impact=r.get('nominal_reference_rule_impact'),
        nominal_fraction_error=r.get('nominal_fraction_error'), low_fraction_error=r['low_fraction_error'],
        speed_error_mm_s=r['speed_error_mm_s']) for r in results])
    from PIL import Image
    acceptance = []
    for p in (out/'figures').glob('*.png'):
        im = np.asarray(Image.open(p).convert('RGB'))
        assert float(im.std()) > 1 and p.with_suffix('.svg').stat().st_size > 1000
        acceptance.append(dict(file=p.name, png_nonblank=True, svg_contains_synthetic='SYNTHETIC ONLY' in p.with_suffix('.svg').read_text(encoding='utf-8')))
    assert all(x['svg_contains_synthetic'] for x in acceptance)
    dump(out/'figure_acceptance.json', acceptance)
    return dict(recordings=len(build()), comparisons=len(results), figures=len(examples), independent_checks=len(independent))


def main():
    ap = argparse.ArgumentParser();ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args();out = args.output.resolve();out.mkdir(exist_ok=False)
    versioned = [UNIT/'tools/motion_time_validation.py', UNIT/'tools/motion_time_structure.py',
        UNIT/'tools/motion_time_validation_run.py', UNIT/'tools/motion_reference_inventory.py',
        UNIT/'tests/test_motion_time_validation.py', *HERE.glob('*.py'),
        UNIT/'tests/test_motion_reference_inventory.py', HERE/'SPEC_02.md', HERE/'analysis_config_02.json',
        HERE/'SPEC.md', HERE/'analysis_config.json', HERE/'template.json', HERE/'FORMAT.md', HERE/'README.md']
    before = {p.relative_to(UNIT).as_posix():sha(p) for p in versioned}
    counts = synthetic(out)
    check = suite(['verification/motion_time_validation/checks.py'], UNIT)
    dump(out/'checks.json', check);assert check['exit_code'] == 0
    rows = mutants(out)
    regression = suite(['-m', 'unittest', 'discover', '-s', 'tests'], UNIT)
    dump(out/'regression.json', regression);assert regression['exit_code'] == 0
    assert before == {p.relative_to(UNIT).as_posix():sha(p) for p in versioned}, 'ENGINEERING_SOURCE_CHANGED_DURING_RUN'
    dump(out/'run.json', dict(status='PASS_SYNTHETIC_ENGINEERING', **counts,
        checks=check['tests'], mutants=len(rows)-1, regression_tests=regression['tests'],
        method_status='PROVISIONAL', sources=before))
    print('PASS_SYNTHETIC_ENGINEERING', counts)


if __name__ == '__main__':main()
