"""M0 baseline and 6-mutation verification suite for GridShot 150 s JASA (SPEC.md §7).

Copies `tools/` and `tests/` into isolated temporary directories, runs M0 (unmutated)
and 6 targeted mutations (one at a time) across all 3 synthetic Wave 1 unit test suites:
  - test_gridshot_jasa_signal
  - test_gridshot_jasa_kinematics_stats
  - test_gridshot_jasa_pipeline

Records `tests_run`, `failures`, `errors`, `exit_code`, `patch_applied`, and
`killed_by_assertion` (`errors == 0 and failures >= 1`). `errors` NEVER count as kills.
Writes pure-synthetic `MUTATION.json` (no temp paths, usernames, real IDs, or study data).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

VERIF_DIR = Path(__file__).resolve().parent
UNIT_DIR = VERIF_DIR.parents[1]
TOOLS_SRC = UNIT_DIR / 'tools'
TESTS_SRC = UNIT_DIR / 'tests'

TEST_MODULES: tuple[str, ...] = (
    'test_gridshot_jasa_signal',
    'test_gridshot_jasa_kinematics_stats',
    'test_gridshot_jasa_pipeline',
)


@dataclass(frozen=True)
class PatchSpec:
    rel_file: str
    target: str
    replacement: str


@dataclass(frozen=True)
class MutationCase:
    name: str
    description: str
    patches: tuple[PatchSpec, ...]


MUTATION_CASES: tuple[MutationCase, ...] = (
    MutationCase(
        name='M0_baseline_unmutated',
        description='Unmutated baseline across all 3 synthetic Wave 1 unit test suites',
        patches=(),
    ),
    MutationCase(
        name='M1_omit_extended_zero_mask',
        description='Disable contiguous exact-zero run masking (zero_min_samples check) in gridshot_jasa_signal.py',
        patches=(
            PatchSpec(
                rel_file='tools/gridshot_jasa_signal.py',
                target=(
                    '    for s, e in _true_runs(zero_mask):\n'
                    '        if (e - s) >= zero_min_samples:\n'
                    '            raw_bad_mask[s:e] = True'
                ),
                replacement=(
                    '    for s, e in _true_runs(zero_mask):\n'
                    '        if False and (e - s) >= zero_min_samples:\n'
                    '            raw_bad_mask[s:e] = True'
                ),
            ),
        ),
    ),
    MutationCase(
        name='M2_omit_guard_buffer_and_cross_gap_filter',
        description='Disable ±0.05s guard buffer expansion and filter whole signal across raw bad gaps in gridshot_jasa_signal.py',
        patches=(
            PatchSpec(
                rel_file='tools/gridshot_jasa_signal.py',
                target='    guard_samples = int(round(guard_s * fs))',
                replacement='    guard_samples = 0  # MUTATION M2: omit guard buffer',
            ),
            PatchSpec(
                rel_file='tools/gridshot_jasa_signal.py',
                target=(
                    '    for s, e in _true_runs(~bad):\n'
                    '        if (e - s) < min_seg:\n'
                    '            short_span_mask[s:e] = True\n'
                    '            continue\n'
                    "        seg_bp = signal.sosfiltfilt(bp_sos, arr[s:e], padtype='odd', padlen=padlen)\n"
                    '        bp_signal[s:e] = seg_bp\n'
                    '        if apply_notch:\n'
                    '            seg_fin = seg_bp.copy()\n'
                    '            for nsos in notch_sos_list:\n'
                    "                seg_fin = signal.sosfiltfilt(nsos, seg_fin, padtype='odd', padlen=padlen)\n"
                    '            final_signal[s:e] = seg_fin\n'
                    '        else:\n'
                    '            final_signal[s:e] = seg_bp'
                ),
                replacement=(
                    '    arr_filled = np.where(np.isfinite(arr), arr, 0.0)\n'
                    '    if n > padlen:\n'
                    "        bp_signal = signal.sosfiltfilt(bp_sos, arr_filled, padtype='odd', padlen=padlen)\n"
                    '        if apply_notch:\n'
                    '            final_signal = bp_signal.copy()\n'
                    '            for nsos in notch_sos_list:\n'
                    "                final_signal = signal.sosfiltfilt(nsos, final_signal, padtype='odd', padlen=padlen)\n"
                    '        else:\n'
                    '            final_signal = bp_signal.copy()'
                ),
            ),
        ),
    ),
    MutationCase(
        name='M3_skip_system_notch',
        description='Skip applying NOTCH[system] when apply_notch=True in gridshot_jasa_signal.py',
        patches=(
            PatchSpec(
                rel_file='tools/gridshot_jasa_signal.py',
                target=(
                    '        if apply_notch:\n'
                    '            seg_fin = seg_bp.copy()\n'
                    '            for nsos in notch_sos_list:\n'
                    "                seg_fin = signal.sosfiltfilt(nsos, seg_fin, padtype='odd', padlen=padlen)\n"
                    '            final_signal[s:e] = seg_fin'
                ),
                replacement=(
                    '        if False and apply_notch:\n'
                    '            seg_fin = seg_bp.copy()\n'
                    '            for nsos in notch_sos_list:\n'
                    "                seg_fin = signal.sosfiltfilt(nsos, seg_fin, padtype='odd', padlen=padlen)\n"
                    '            final_signal[s:e] = seg_fin'
                ),
            ),
        ),
    ),
    MutationCase(
        name='M4_include_masked_samples_in_rms',
        description='Compute RMS_k over all epoch samples instead of ~guarded_bad_mask in gridshot_jasa_signal.py',
        patches=(
            PatchSpec(
                rel_file='tools/gridshot_jasa_signal.py',
                target=(
                    '        if valid_sample_frac >= min_valid_frac:\n'
                    '            z_valid = epoch_z[~epoch_bad]'
                ),
                replacement=(
                    '        if valid_sample_frac >= min_valid_frac:\n'
                    '            z_valid = epoch_z'
                ),
            ),
        ),
    ),
    MutationCase(
        name='M5_invert_contrast_sign',
        description='Invert B - C contrast sign to C - B in gridshot_jasa_stats.py',
        patches=(
            PatchSpec(
                rel_file='tools/gridshot_jasa_stats.py',
                target='    d = b_clean - c_clean',
                replacement='    d = c_clean - b_clean',
            ),
        ),
    ),
    MutationCase(
        name='M6_shrink_bonferroni_family',
        description='Shrink Bonferroni family multiplier from fixed 18 to 1 in gridshot_jasa_stats.py',
        patches=(
            PatchSpec(
                rel_file='tools/gridshot_jasa_stats.py',
                target='PRIMARY_FAMILY_SIZE: int = 18',
                replacement='PRIMARY_FAMILY_SIZE: int = 1',
            ),
            PatchSpec(
                rel_file='tools/gridshot_jasa_stats.py',
                target='    p_bonferroni = float(min(1.0, p * fam)) if fam is not None else None',
                replacement='    p_bonferroni = float(min(1.0, p * 1)) if fam is not None else None',
            ),
        ),
    ),
)

_SUBPROCESS_RUNNER = r"""
import io, json, pathlib, sys, unittest

tmp_root = pathlib.Path(sys.argv[1]).resolve()
tools_dir = tmp_root / 'tools'
tests_dir = tmp_root / 'tests'
sys.path.insert(0, str(tools_dir))
sys.path.insert(0, str(tests_dir))

import gridshot_jasa_signal as gjs
import gridshot_jasa_stats as gstats
assert pathlib.Path(gjs.__file__).resolve().is_relative_to(tools_dir), 'IMPORT_NOT_ISOLATED_SIGNAL'
assert pathlib.Path(gstats.__file__).resolve().is_relative_to(tools_dir), 'IMPORT_NOT_ISOLATED_STATS'

modules = sys.argv[2:]
loader = unittest.TestLoader()
suite = unittest.TestSuite()
for mod in modules:
    suite.addTests(loader.loadTestsFromName(mod))

buf = io.StringIO()
result = unittest.TextTestRunner(stream=buf, verbosity=1).run(suite)
failed_names = sorted(test.id() for test, _ in result.failures)
error_names = sorted(test.id() for test, _ in result.errors)

summary = {
    'tests_run': int(result.testsRun),
    'failures': len(result.failures),
    'errors': len(result.errors),
    'skipped': len(result.skipped),
    'failed_tests': failed_names,
    'error_tests': error_names,
}
print('MUTATION_RESULT_JSON:' + json.dumps(summary, ensure_ascii=True))
sys.exit(0 if result.wasSuccessful() else 1)
"""


def _copy_workspace(dst_root: Path) -> None:
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo')
    shutil.copytree(TOOLS_SRC, dst_root / 'tools', ignore=ignore)
    shutil.copytree(TESTS_SRC, dst_root / 'tests', ignore=ignore)


def _apply_patches(dst_root: Path, patches: tuple[PatchSpec, ...]) -> tuple[bool, list[str]]:
    if not patches:
        return True, []
    touched: list[str] = []
    for p in patches:
        fpath = dst_root / p.rel_file
        text = fpath.read_text(encoding='utf-8')
        norm_text = text.replace('\r\n', '\n')
        occurrences = norm_text.count(p.target)
        if occurrences != 1:
            return False, touched
        updated = norm_text.replace(p.target, p.replacement, 1)
        if updated == norm_text:
            return False, touched
        fpath.write_text(updated, encoding='utf-8', newline='\n')
        if p.rel_file not in touched:
            touched.append(p.rel_file)
    return True, touched


def _run_case(case: MutationCase) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix='gridshot_jasa_mut_') as tmp:
        tmp_root = Path(tmp)
        _copy_workspace(tmp_root)
        patch_applied, target_files = _apply_patches(tmp_root, case.patches)

        if not patch_applied:
            return dict(
                name=case.name,
                description=case.description,
                target_files=sorted({p.rel_file for p in case.patches}),
                patch_applied=False,
                tests_run=0,
                failures=0,
                errors=1,
                skipped=0,
                exit_code=2,
                killed_by_assertion=False,
                failed_tests=[],
                error_tests=['PATCH_APPLICATION_FAILED'],
            )

        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['MPLCONFIGDIR'] = str(tmp_root / 'mpl_cache')
        proc = subprocess.run(
            [sys.executable, '-B', '-c', _SUBPROCESS_RUNNER, str(tmp_root), *TEST_MODULES],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

        parsed: dict[str, Any] | None = None
        for line in proc.stdout.splitlines():
            if line.startswith('MUTATION_RESULT_JSON:'):
                parsed = json.loads(line.split('MUTATION_RESULT_JSON:', 1)[1])
                break

        if parsed is None:
            return dict(
                name=case.name,
                description=case.description,
                target_files=target_files,
                patch_applied=True,
                tests_run=0,
                failures=0,
                errors=1,
                skipped=0,
                exit_code=int(proc.returncode),
                killed_by_assertion=False,
                failed_tests=[],
                error_tests=['RUNNER_OUTPUT_PARSE_FAILED'],
            )

        tests_run = int(parsed['tests_run'])
        failures = int(parsed['failures'])
        errors = int(parsed['errors'])
        skipped = int(parsed['skipped'])
        exit_code = int(proc.returncode)

        if case.name.startswith('M0_'):
            baseline_ok = bool(tests_run > 0 and failures == 0 and errors == 0 and exit_code == 0)
            return dict(
                name=case.name,
                description=case.description,
                target_files=[],
                patch_applied=True,
                tests_run=tests_run,
                failures=failures,
                errors=errors,
                skipped=skipped,
                exit_code=exit_code,
                baseline_passed=baseline_ok,
                failed_tests=parsed['failed_tests'],
                error_tests=parsed['error_tests'],
            )

        killed = bool(patch_applied and errors == 0 and failures >= 1 and exit_code != 0)
        return dict(
            name=case.name,
            description=case.description,
            target_files=target_files,
            patch_applied=patch_applied,
            tests_run=tests_run,
            failures=failures,
            errors=errors,
            skipped=skipped,
            exit_code=exit_code,
            killed_by_assertion=killed,
            failed_tests=parsed['failed_tests'],
            error_tests=parsed['error_tests'],
        )


def main() -> int:
    max_workers = min(4, max(1, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_run_case, MUTATION_CASES))

    m0 = results[0]
    mutations = results[1:]
    m0_pass = bool(m0.get('baseline_passed') is True)
    kills = sum(1 for m in mutations if m.get('killed_by_assertion') is True)
    total_muts = len(mutations)
    zero_errors = all(m['errors'] == 0 for m in results)
    all_patched = all(m['patch_applied'] is True for m in mutations)
    overall_pass = bool(m0_pass and kills == total_muts and zero_errors and all_patched)

    payload = dict(
        status='PASS_SYNTHETIC' if overall_pass else 'FAIL_SYNTHETIC',
        scope='pure_synthetic_mutation_verification_only',
        method_status='PROVISIONAL',
        method_approval=False,
        python_version=sys.version.split()[0],
        test_modules=list(TEST_MODULES),
        summary=dict(
            m0_passed=m0_pass,
            m0_tests_run=m0['tests_run'],
            mutations_total=total_muts,
            mutations_killed_by_assertion=kills,
            mutations_with_errors=sum(1 for m in mutations if m['errors'] > 0),
            all_patches_applied=all_patched,
            overall_passed=overall_pass,
        ),
        baseline_m0=m0,
        mutations=mutations,
    )

    out_path = VERIF_DIR / 'MUTATION.json'
    out_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(
        f"MUTATION_STATUS {payload['status']} "
        f"M0={'PASS' if m0_pass else 'FAIL'}({m0['tests_run']} tests) "
        f"KILLS={kills}/{total_muts} ERRORS={payload['summary']['mutations_with_errors']}",
        flush=True,
    )
    return 0 if overall_pass else 1


if __name__ == '__main__':
    sys.exit(main())
