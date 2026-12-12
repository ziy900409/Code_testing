"""Isolated temporary-copy M0 baseline and 8-mutant verification suite for LargeFlick 20s Biomechanics.

Implements verification/largeflick_biomechanics/SPEC.md §6.3:
- Copies `tools/` and `tests/` into an isolated `tempfile.TemporaryDirectory()` per case and
  applies mutations ONLY inside that temporary workspace (NEVER mutating working tree files).
- Runs `unittest` in a clean subprocess with `-B -W error::UserWarning` across
  `test_largeflick_signal`, `test_largeflick_kinematics_stats`, `test_largeflick_pipeline`, and
  `test_largeflick_order_mapping` (the last two if present at runtime).
- Enforces strict kill criterion:
  * M0 baseline must pass with `failures == 0 and errors == 0 and exit_code == 0`.
  * Each of the 8 SPEC §6.3 mutants (`M1`..`M8`) is `KILLED` ONLY IF
    `patch_applied == True and failures >= 1 and errors == 0 and exit_code != 0`.
    Any syntax error, runtime exception, warning-as-error, or crash (`errors > 0`) does NOT count.
- Writes pure-synthetic `MUTATION.json` (zero user paths, temp paths, participant IDs, or study data).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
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
        description='Unmutated baseline across all LargeFlick pure-synthetic unit test suites (-B -W error::UserWarning)',
        patches=(),
    ),
    MutationCase(
        name='M1_omit_zero_run_mask',
        description='Disable contiguous exact-zero run (>= zero_min_samples) masking in largeflick_signal.build_bad_mask',
        patches=(
            PatchSpec(
                rel_file='tools/largeflick_signal.py',
                target=(
                    '    zero_mask = finite & (arr == 0.0)\n'
                    '    for s, e in _true_runs(zero_mask):\n'
                    '        if (e - s) >= zero_min_samples:\n'
                    '            raw_bad_mask[s:e] = True'
                ),
                replacement=(
                    '    zero_mask = finite & (arr == 0.0)\n'
                    '    for s, e in _true_runs(zero_mask):\n'
                    '        if False and (e - s) >= zero_min_samples:\n'
                    '            raw_bad_mask[s:e] = True'
                ),
            ),
        ),
    ),
    MutationCase(
        name='M2_cross_gap_unsegmented_filter',
        description='Omit +/-0.05 s guard buffer and bypass segmented gap splitting to filter unsegmented across raw gaps in largeflick_signal',
        patches=(
            PatchSpec(
                rel_file='tools/largeflick_signal.py',
                target='    guard_samples = int(round(guard_s * fs))',
                replacement='    guard_samples = 0',
            ),
            PatchSpec(
                rel_file='tools/largeflick_signal.py',
                target=(
                    '    for s, e in _true_runs(~bad):\n'
                    '        if (e - s) < min_seg:\n'
                    '            short_unfiltered_mask[s:e] = True\n'
                    '            continue\n'
                    "        seg_bp = signal.sosfiltfilt(bp_sos, arr[s:e], padtype='odd', padlen=padlen)\n"
                    '        bp_signal[s:e] = seg_bp\n'
                    '        if apply_notch:\n'
                    '            seg_fin = seg_bp.copy()\n'
                    '            for nsos in notch_sos_list:\n'
                    "                seg_fin = signal.sosfiltfilt(nsos, seg_fin, padtype='odd', padlen=padlen)\n"
                    '            filtered_signal[s:e] = seg_fin\n'
                    '        else:\n'
                    '            filtered_signal[s:e] = seg_bp'
                ),
                replacement=(
                    '    arr_filled = np.where(np.isfinite(arr), arr, 0.0)\n'
                    '    if n >= min_seg:\n'
                    "        bp_signal[:] = signal.sosfiltfilt(bp_sos, arr_filled, padtype='odd', padlen=padlen)\n"
                    '        if apply_notch:\n'
                    '            seg_fin = bp_signal.copy()\n'
                    '            for nsos in notch_sos_list:\n'
                    "                seg_fin = signal.sosfiltfilt(nsos, seg_fin, padtype='odd', padlen=padlen)\n"
                    '            filtered_signal[:] = seg_fin\n'
                    '        else:\n'
                    '            filtered_signal[:] = bp_signal'
                ),
            ),
        ),
    ),
    MutationCase(
        name='M3_omit_system_notch',
        description='Skip NOTCH[system] 50/60 Hz bandstop loop when apply_notch=True in largeflick_signal.segmented_filter',
        patches=(
            PatchSpec(
                rel_file='tools/largeflick_signal.py',
                target=(
                    '        if apply_notch:\n'
                    '            seg_fin = seg_bp.copy()\n'
                    '            for nsos in notch_sos_list:\n'
                    "                seg_fin = signal.sosfiltfilt(nsos, seg_fin, padtype='odd', padlen=padlen)\n"
                    '            filtered_signal[s:e] = seg_fin'
                ),
                replacement=(
                    '        if False and apply_notch:\n'
                    '            seg_fin = seg_bp.copy()\n'
                    '            for nsos in notch_sos_list:\n'
                    "                seg_fin = signal.sosfiltfilt(nsos, seg_fin, padtype='odd', padlen=padlen)\n"
                    '            filtered_signal[s:e] = seg_fin'
                ),
            ),
        ),
    ),
    MutationCase(
        name='M4_invert_contrast_sign',
        description='Invert B - C contrast direction to C - B (log2(vc / vb) and vc - vb) in largeflick_stats._pair_cells_b_minus_c',
        patches=(
            PatchSpec(
                rel_file='tools/largeflick_stats.py',
                target=(
                    "    if transform == 'log2_ratio':\n"
                    '        valid = np.isfinite(vb) & np.isfinite(vc) & (vb > 0.0) & (vc > 0.0)\n'
                    '        merged = merged.loc[valid].copy().reset_index(drop=True)\n'
                    "        vb = merged['val_b'].to_numpy(dtype=float)\n"
                    "        vc = merged['val_c'].to_numpy(dtype=float)\n"
                    "        merged['diff'] = np.log2(vb / vc)\n"
                    "    elif transform == 'diff':\n"
                    '        valid = np.isfinite(vb) & np.isfinite(vc)\n'
                    '        merged = merged.loc[valid].copy().reset_index(drop=True)\n'
                    "        merged['diff'] = merged['val_b'].to_numpy(dtype=float) - merged['val_c'].to_numpy(dtype=float)"
                ),
                replacement=(
                    "    if transform == 'log2_ratio':\n"
                    '        valid = np.isfinite(vb) & np.isfinite(vc) & (vb > 0.0) & (vc > 0.0)\n'
                    '        merged = merged.loc[valid].copy().reset_index(drop=True)\n'
                    "        vb = merged['val_b'].to_numpy(dtype=float)\n"
                    "        vc = merged['val_c'].to_numpy(dtype=float)\n"
                    "        merged['diff'] = np.log2(vc / vb)\n"
                    "    elif transform == 'diff':\n"
                    '        valid = np.isfinite(vb) & np.isfinite(vc)\n'
                    '        merged = merged.loc[valid].copy().reset_index(drop=True)\n'
                    "        merged['diff'] = merged['val_c'].to_numpy(dtype=float) - merged['val_b'].to_numpy(dtype=float)"
                ),
            ),
        ),
    ),
    MutationCase(
        name='M5_shrink_bonferroni_family',
        description='Shrink pre-locked Bonferroni family size (F1/F2 18 -> 6 and divide p_bonferroni multiplier) in largeflick_stats',
        patches=(
            PatchSpec(
                rel_file='tools/largeflick_stats.py',
                target=(
                    'FAMILY_SIZES: dict[str, int] = dict(\n'
                    '    F1_distal_rms=18,\n'
                    '    F2_distal_p95env=18,'
                ),
                replacement=(
                    'FAMILY_SIZES: dict[str, int] = dict(\n'
                    '    F1_distal_rms=6,\n'
                    '    F2_distal_p95env=6,'
                ),
            ),
            PatchSpec(
                rel_file='tools/largeflick_stats.py',
                target='    p_bonferroni = float(min(1.0, p_perm * fam))',
                replacement='    p_bonferroni = float(min(1.0, p_perm * max(1, fam // 3)))',
            ),
        ),
    ),
    MutationCase(
        name='M6_raw_ratio_without_log_gain_cancel',
        description='Replace log2 wrist stabilization balance formula with raw non-log amplitude difference in largeflick_stats, breaking cross-channel gain cancellation',
        patches=(
            PatchSpec(
                rel_file='tools/largeflick_stats.py',
                target=(
                    "        if metric == 'ext_flex_balance':\n"
                    '            mean_fcr = float(np.mean(grp[_FCR].to_numpy(dtype=float)))\n'
                    '            bal = 0.5 * (np.log2(mean_ecr) + np.log2(mean_ecu)) - np.log2(mean_fcr)\n'
                    '        else:\n'
                    '            bal = np.log2(mean_ecr) - np.log2(mean_ecu)'
                ),
                replacement=(
                    "        if metric == 'ext_flex_balance':\n"
                    '            mean_fcr = float(np.mean(grp[_FCR].to_numpy(dtype=float)))\n'
                    '            bal = 0.5 * (mean_ecr + mean_ecu) - mean_fcr\n'
                    '        else:\n'
                    '            bal = mean_ecr - mean_ecu'
                ),
            ),
        ),
    ),
    MutationCase(
        name='M7_pooled_centering_or_drop_speed_cov',
        description="Replace within-subject centering groupby('subject')[...].transform('mean') in fit_fe_cr1_model with pooled grand-mean centering sub[predictor_col].mean()",
        patches=(
            PatchSpec(
                rel_file='tools/largeflick_stats.py',
                target=(
                    "    sub['emg_subject_mean'] = sub.groupby('subject')[predictor_col].transform('mean')\n"
                    "    sub['emg_W'] = sub[predictor_col].to_numpy(dtype=float) - sub['emg_subject_mean'].to_numpy(dtype=float)\n"
                    '    if speed_col is not None:\n'
                    "        sub['speed_subject_mean'] = sub.groupby('subject')[speed_col].transform('mean')\n"
                    "        sub['speed_W'] = sub[speed_col].to_numpy(dtype=float) - sub['speed_subject_mean'].to_numpy(dtype=float)"
                ),
                replacement=(
                    "    sub['emg_subject_mean'] = float(sub[predictor_col].mean())\n"
                    "    sub['emg_W'] = sub[predictor_col].to_numpy(dtype=float) - sub['emg_subject_mean'].to_numpy(dtype=float)\n"
                    '    if speed_col is not None:\n'
                    "        sub['speed_subject_mean'] = float(sub[speed_col].mean())\n"
                    "        sub['speed_W'] = sub[speed_col].to_numpy(dtype=float) - sub['speed_subject_mean'].to_numpy(dtype=float)"
                ),
            ),
        ),
    ),
    MutationCase(
        name='M8_naive_6digit_recording_date',
        description="Replace normalized 7-digit slash parser in largeflick_signal.parse_hpf_recording_date_info with naive 6-digit-only datetime.strptime('%Y-%m-%d %H:%M:%S.%f')",
        patches=(
            PatchSpec(
                rel_file='tools/largeflick_signal.py',
                target=(
                    '    m_ymd = _YMD_RE.match(s)\n'
                    '    if m_ymd is not None:\n'
                    '        year_s, sep, month_s, day_s, hour_s, min_s, sec_s, frac, ampm = m_ymd.groups()\n'
                    '        hour_24 = _apply_ampm(int(hour_s), ampm)\n'
                    '        if hour_24 is not None:\n'
                    '            frac_digits = len(frac) if frac else 0\n'
                    "            us = int(((frac or '') + '000000')[:6])\n"
                    '            try:\n'
                    '                dt = datetime(\n'
                    '                    int(year_s),\n'
                    '                    int(month_s),\n'
                    '                    int(day_s),\n'
                    '                    hour_24,\n'
                    '                    int(min_s),\n'
                    '                    int(sec_s),\n'
                    '                    us,\n'
                    '                )\n'
                    "                base_kind = 'ymd_slash' if sep == '/' else 'ymd_iso'\n"
                    "                fmt_kind = f'{base_kind}_ampm' if ampm else base_kind\n"
                    '                return dict(dt=dt, fmt_kind=fmt_kind, sep=sep, frac_digits=frac_digits)\n'
                    '            except ValueError:\n'
                    '                pass\n'
                    '\n'
                    '    m_alt = _MDY_OR_DMY_RE.match(s)\n'
                    '    if m_alt is not None:\n'
                    '        p1_s, sep, p2_s, year_s, hour_s, min_s, sec_s, frac, ampm = m_alt.groups()\n'
                    '        hour_24 = _apply_ampm(int(hour_s), ampm)\n'
                    '        if hour_24 is not None:\n'
                    '            frac_digits = len(frac) if frac else 0\n'
                    "            us = int(((frac or '') + '000000')[:6])\n"
                    '            p1, p2 = int(p1_s), int(p2_s)\n'
                    '            candidates = (\n'
                    "                (p1, p2, 'mdy_ampm' if ampm else 'mdy'),\n"
                    "                (p2, p1, 'dmy_ampm' if ampm else 'dmy'),\n"
                    '            )\n'
                    '            for month_i, day_i, kind in candidates:\n'
                    '                try:\n'
                    '                    dt = datetime(\n'
                    '                        int(year_s),\n'
                    '                        month_i,\n'
                    '                        day_i,\n'
                    '                        hour_24,\n'
                    '                        int(min_s),\n'
                    '                        int(sec_s),\n'
                    '                        us,\n'
                    '                    )\n'
                    '                    return dict(dt=dt, fmt_kind=kind, sep=sep, frac_digits=frac_digits)\n'
                    '                except ValueError:\n'
                    '                    continue'
                ),
                replacement=(
                    "    for naive_fmt in ('%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M:%S'):\n"
                    '        try:\n'
                    '            dt = datetime.strptime(s, naive_fmt)\n'
                    "            return dict(dt=dt, fmt_kind='naive_6digit_strptime', sep='-', frac_digits=6 if '.%f' in naive_fmt else 0)\n"
                    '        except ValueError:\n'
                    '            continue'
                ),
            ),
        ),
    ),
)


_SUBPROCESS_RUNNER = r"""
import io, json, pathlib, sys, unittest, warnings

warnings.simplefilter('error', UserWarning)

tmp_root = pathlib.Path(sys.argv[1]).resolve()
tools_dir = tmp_root / 'tools'
tests_dir = tmp_root / 'tests'
sys.path.insert(0, str(tools_dir))
sys.path.insert(0, str(tests_dir))

import largeflick_signal as lfs
import largeflick_kinematics as lfk
import largeflick_stats as lf_stats
assert pathlib.Path(lfs.__file__).resolve().is_relative_to(tools_dir), 'IMPORT_NOT_ISOLATED_SIGNAL'
assert pathlib.Path(lfk.__file__).resolve().is_relative_to(tools_dir), 'IMPORT_NOT_ISOLATED_KINEMATICS'
assert pathlib.Path(lf_stats.__file__).resolve().is_relative_to(tools_dir), 'IMPORT_NOT_ISOLATED_STATS'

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


def _discover_test_modules() -> tuple[str, ...]:
    mods = [
        'test_largeflick_signal',
        'test_largeflick_kinematics_stats',
    ]
    if (TESTS_SRC / 'test_largeflick_pipeline.py').is_file():
        mods.append('test_largeflick_pipeline')
        # Imports the synthetic study-root builder from test_largeflick_pipeline.
        if (TESTS_SRC / 'test_largeflick_order_mapping.py').is_file():
            mods.append('test_largeflick_order_mapping')
    return tuple(mods)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_working_tree_hashes() -> dict[str, str]:
    tracked = (
        'tools/largeflick_signal.py',
        'tools/largeflick_kinematics.py',
        'tools/largeflick_stats.py',
        'tools/largeflick_report.py',
        'tests/test_largeflick_signal.py',
        'tests/test_largeflick_kinematics_stats.py',
    )
    return {
        rel: _sha256_file(UNIT_DIR / rel)
        for rel in tracked
        if (UNIT_DIR / rel).is_file()
    }


def _copy_isolated_workspace(dst_root: Path, test_modules: tuple[str, ...]) -> None:
    dst_tools = dst_root / 'tools'
    dst_tests = dst_root / 'tests'
    dst_tools.mkdir(parents=True, exist_ok=True)
    dst_tests.mkdir(parents=True, exist_ok=True)

    for py_file in TOOLS_SRC.glob('*.py'):
        shutil.copy2(py_file, dst_tools / py_file.name)
    copy_modules = list(test_modules)
    if 'test_largeflick_order_mapping' in copy_modules and 'test_largeflick_pipeline' not in copy_modules:
        # Fixture dependency: test_largeflick_order_mapping imports the synthetic builder.
        copy_modules.append('test_largeflick_pipeline')
    for mod in copy_modules:
        src_test = TESTS_SRC / f'{mod}.py'
        if src_test.is_file():
            shutil.copy2(src_test, dst_tests / src_test.name)
    # `reproduction_io.provenance()` (called by the pipeline entry point exercised in
    # test_largeflick_pipeline) hashes the analysis lock file at the unit root.
    lock_src = UNIT_DIR / 'requirements-analysis.lock'
    if lock_src.is_file():
        shutil.copy2(lock_src, dst_root / lock_src.name)


def _init_scratch_git_repo(repo_root: Path) -> None:
    """Throwaway git repo so `provenance()` can read `HEAD` and `git diff` inside the temp copy.

    The temp copy mirrors the real `<repo>/LabProject/non2run/` layout (DECISIONS D006). This repo
    lives only inside the case's TemporaryDirectory, is never pushed, and is committed before any
    mutation patch is applied, so `git diff HEAD` records exactly the injected defect.
    """
    ident = ['-c', 'user.name=largeflick-mutation', '-c', 'user.email=largeflick-mutation@localhost']
    for git_args in (
        ['init', '-q'],
        ['add', '-A'],
        [*ident, 'commit', '-q', '-m', 'M0 unmutated snapshot'],
    ):
        subprocess.run(['git', *git_args], cwd=str(repo_root), check=True, capture_output=True)


def _apply_patches(dst_root: Path, patches: tuple[PatchSpec, ...]) -> tuple[bool, list[str]]:
    if not patches:
        return True, []
    touched: list[str] = []
    for p in patches:
        fpath = dst_root / p.rel_file
        if not fpath.is_file():
            return False, touched
        raw_text = fpath.read_text(encoding='utf-8')
        norm_text = raw_text.replace('\r\n', '\n')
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


def _run_case(args: tuple[MutationCase, tuple[str, ...], str]) -> dict[str, Any]:
    case, test_modules, shared_mpl_dir = args
    with tempfile.TemporaryDirectory(prefix='largeflick_mut_') as tmp:
        scratch_repo = Path(tmp)
        tmp_root = scratch_repo / 'LabProject' / 'non2run'
        _copy_isolated_workspace(tmp_root, test_modules)
        _init_scratch_git_repo(scratch_repo)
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
                verdict='PATCH_FAILED',
                killed_by_assertion=False,
                failed_tests=[],
                error_tests=['PATCH_SUBSTRING_NOT_UNIQUE_OR_UNCHANGED'],
            )

        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['MPLCONFIGDIR'] = shared_mpl_dir
        proc = subprocess.run(
            [
                sys.executable,
                '-B',
                '-W',
                'error::UserWarning',
                '-c',
                _SUBPROCESS_RUNNER,
                str(tmp_root),
                *test_modules,
            ],
            cwd=str(tmp_root),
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
                verdict='ERROR_NOT_KILLED',
                killed_by_assertion=False,
                failed_tests=[],
                error_tests=['SUBPROCESS_RUNNER_CRASH_OR_WARNING'],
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
                verdict='BASELINE_PASS' if baseline_ok else 'BASELINE_FAIL',
                baseline_passed=baseline_ok,
                failed_tests=parsed['failed_tests'],
                error_tests=parsed['error_tests'],
            )

        # Strict Kill Criterion: failures >= 1 AND errors == 0!
        killed = bool(patch_applied and failures >= 1 and errors == 0 and exit_code != 0)
        if errors > 0:
            verdict = 'ERROR_NOT_KILLED'
        elif killed:
            verdict = 'KILLED'
        else:
            verdict = 'SURVIVED'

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
            verdict=verdict,
            killed_by_assertion=killed,
            failed_tests=parsed['failed_tests'],
            error_tests=parsed['error_tests'],
        )


def main() -> int:
    hashes_before = _snapshot_working_tree_hashes()
    test_modules = _discover_test_modules()

    with tempfile.TemporaryDirectory(prefix='largeflick_mpl_') as shared_mpl_dir:
        # Run M0 first to warm shared temporary matplotlib font cache once and avoid race conditions
        m0 = _run_case((MUTATION_CASES[0], test_modules, shared_mpl_dir))
        max_workers = min(4, max(1, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            mutations = list(
                pool.map(
                    _run_case,
                    [(c, test_modules, shared_mpl_dir) for c in MUTATION_CASES[1:]],
                )
            )
    results = [m0, *mutations]

    hashes_after = _snapshot_working_tree_hashes()
    working_tree_untouched = bool(hashes_before == hashes_after)

    m0 = results[0]
    mutations = results[1:]
    m0_pass = bool(m0.get('baseline_passed') is True)
    kills = sum(1 for m in mutations if m.get('killed_by_assertion') is True)
    total_muts = len(mutations)
    zero_errors = all(m['errors'] == 0 for m in results)
    all_patched = all(m['patch_applied'] is True for m in mutations)
    overall_pass = bool(
        working_tree_untouched
        and m0_pass
        and kills == total_muts
        and total_muts == 8
        and zero_errors
        and all_patched
    )

    payload = dict(
        status='PASS_SYNTHETIC' if overall_pass else 'FAIL_SYNTHETIC',
        scope='pure_synthetic_mutation_verification_only',
        method_status='PROVISIONAL',
        method_approval=False,
        python_version=sys.version.split()[0],
        execution_flags=['-B', '-W error::UserWarning'],
        working_tree_untouched=working_tree_untouched,
        test_modules=list(test_modules),
        summary=dict(
            m0_passed=m0_pass,
            m0_tests_run=m0['tests_run'],
            mutations_total=total_muts,
            mutations_killed_by_assertion=kills,
            mutations_survived=sum(1 for m in mutations if m.get('verdict') == 'SURVIVED'),
            mutations_with_errors=sum(1 for m in mutations if m['errors'] > 0),
            all_patches_applied=all_patched,
            overall_passed=overall_pass,
        ),
        baseline_m0=m0,
        mutations=mutations,
    )

    out_path = VERIF_DIR / 'MUTATION.json'
    out_path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    print(
        f"MUTATION_STATUS {payload['status']} "
        f"M0={'PASS' if m0_pass else 'FAIL'}({m0['tests_run']} tests) "
        f"KILLS={kills}/{total_muts} ERRORS={payload['summary']['mutations_with_errors']} "
        f"TREE_UNTOUCHED={working_tree_untouched}",
        flush=True,
    )
    return 0 if overall_pass else 1


if __name__ == '__main__':
    sys.exit(main())
