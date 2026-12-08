"""Reconstruct the sealed code layout without changing the environment or old stages."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import sha, verify_archive, load, source


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--report', required=True); ap.add_argument('--report-seal', required=True)
    ap.add_argument('--output', type=Path); ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args(); report = source(a.data_root, a.report)
    verify_archive(report, a.report_seal)
    version = load(report/'code_version.json')
    assert sha(UNIT/'requirements-analysis.lock') == version['lock_sha256']
    assert sys.version == version['python']
    for package in ('numpy', 'scipy', 'pandas', 'matplotlib', 'statsmodels', 'ezc3d'):
        assert importlib.metadata.version(package) == next(v for k, v in version['packages'].items() if k.lower() == package.lower())
    for name in ('motion_time_structure.py', 'motion_time_structure_run.py', 'performance_motion.py',
                 'angle_emg_score.py', 'performance_motion_sources.py', 'timing.py', 'reproduction_io.py'):
        assert sha(report/'code'/name) == version['tools']['tools/'+name]
    base = UNIT/'.finger_verification_tmp'
    base.mkdir(exist_ok=True)
    staging = tempfile.TemporaryDirectory(prefix='motion_time_frozen_', dir=base)
    try:
        work = Path(staging.name).resolve()
        assert work.is_relative_to(base.resolve()) and work != base.resolve()
        unit = work/'unit'
        shutil.copytree(report/'code', unit/'tools')
        shutil.copytree(report/'specifications', unit/'verification/motion_time_structure')
        shutil.copyfile(UNIT/'requirements-analysis.lock', unit/'requirements-analysis.lock')
        assert load(unit/'verification/motion_time_structure/analysis_config.json') == load(report/'analysis_config.json')
        if a.check_only:
            print('FROZEN_REPLAY_LAYOUT_VERSIONS_AND_HASHES_PASS')
            return 0
        if a.output is None:
            raise ValueError('NEW_OUTPUT_REQUIRED')
        refs = load(report/'references.json')
        delivery = next(r for r in refs if r['role'] == 'delivery')
        # Import every scientific module from the reconstructed frozen tool tree.
        sys.path.insert(0, str(unit/'tools'))
        sys.modules.pop('reproduction_io', None)
        import reproduction_io
        reproduction_io.provenance = lambda: dict(version, replay_of=a.report,
            replay_source_seal=a.report_seal, frozen_layout_reconstructed=True)
        sys.argv = [str(unit/'tools/motion_time_structure_run.py'), '--data-root', str(a.data_root),
            '--delivery', delivery['path'], '--delivery-seal', delivery['seal_sha256'], '--output', str(a.output)]
        runpy.run_path(str(unit/'tools/motion_time_structure_run.py'), run_name='__main__')
    finally:
        assert Path(staging.name).resolve().is_relative_to(base.resolve())
        staging.cleanup()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
