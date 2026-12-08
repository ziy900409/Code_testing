"""Seal final links, preservation guards, replay check and concise Chinese answer."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import source, load, dump, sha, verify_archive, new_archive, seal


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--report', required=True); ap.add_argument('--report-seal', required=True)
    ap.add_argument('--validation', required=True); ap.add_argument('--validation-seal', required=True)
    ap.add_argument('--output', type=Path, required=True); a = ap.parse_args()
    root = a.data_root.absolute()
    if not a.output.absolute().is_relative_to(root/'6.Reproducibility'):
        raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    out = new_archive(root, a.output)
    try:
        report, validation = source(root, a.report), source(root, a.validation)
        verify_archive(report, a.report_seal); verify_archive(validation, a.validation_seal)
        vr = load(validation/'run.json')
        assert vr['status'] == 'PASS_MOTION_TIME_STRUCTURE_POSTSEAL_VALIDATION'
        assert vr['report'] == a.report and vr['report_seal_sha256'] == a.report_seal
        checks = load(validation/'checks.json')
        assert len(checks) == len(load(report/'recordings.json')) and all(c['passed'] for c in checks)
        assert load(validation/'report_checks.json')['passed']
        old_refs = load(report/'references.json')
        inventory = next(r['path'] for r in old_refs if r['role'] == 'inventory')
        guard = subprocess.run([sys.executable, '-B', str(UNIT/'verification/performance_four_tasks/guards.py'),
            '--data-root', str(root), '--inventory', inventory, '--output', str(out/'prior_preservation_guards.json')],
            capture_output=True, text=True)
        (out/'prior_guard_log.txt').write_text(guard.stdout+guard.stderr, encoding='utf-8')
        assert guard.returncode == 0
        replay = subprocess.run([sys.executable, '-B', str(HERE/'replay.py'), '--data-root', str(root),
            '--report', a.report, '--report-seal', a.report_seal, '--check-only'], capture_output=True, text=True)
        (out/'replay_check.txt').write_text(replay.stdout+replay.stderr, encoding='utf-8')
        assert replay.returncode == 0
        for ref in old_refs:
            verify_archive(source(root, ref['path']), ref['seal_sha256'])
        dump(out/'references.json', [dict(role='motion_only_feasibility', path=a.report, seal_sha256=a.report_seal),
            dict(role='postseal_independent_validation', path=a.validation, seal_sha256=a.validation_seal), *old_refs])
        shutil.copyfile(validation/'ANSWER.md', out/'ANSWER.md')
        shutil.copyfile(validation/'VERIFY_02.md', out/'VERIFY_02.md')
        shutil.copyfile(validation/'METHOD_INVENTORY.md', out/'METHOD_INVENTORY.md')
        for name in ('delivery.py', 'replay.py'):
            shutil.copyfile(HERE/name, out/name)
        # Additional scalar checks of both noise decisions from saved motion-only tables.
        records = load(report/'recordings.json'); perturbations = load(report/'perturbation_sensitivity.json')
        grouped = {}
        for item in perturbations:
            if item['perturbation'] != 'boundary_trim':
                grouped.setdefault(item['job_id'], []).append(item)
        for r in records:
            if r['status'] != 'COMPUTED_PROVISIONAL':
                continue
            data = grouped[r['job_id']]
            vals = [d['speed_relative_difference'] for d in data]
            maximum = max(vals) if all(v is not None for v in vals) else None
            assert maximum == r['moving_speed_median_noise_max_relative_difference']
            relative = r['moving_speed_median_relative_span']
            stable = relative is not None and relative <= .20 and maximum is not None and maximum <= .10
            assert (r['moving_speed_median_identifiability'] == 'STABLE_IN_ASSUMED_GRID') == stable
        dump(out/'supplemental_checks.json', dict(passed=True, both_metric_noise_decisions_checked=True,
            prior_preservation_guards_passed=True, frozen_replay_layout_check_passed=True))
        def q(v): return "'"+str(v).replace("'", "''")+"'"
        command = '& '+q(sys.executable)+' -B '+q(HERE/'replay.py')+' --data-root '+q(root)
        command += ' --report '+q(a.report)+' --report-seal '+q(a.report_seal)
        command += ' --output (Join-Path '+q(root)+" '6.Reproducibility/motion_time_structure_FROZEN_REPLAY_NEW_NAME')"
        (out/'REPLAY_FROZEN.ps1').write_text('# Reconstruct sealed code; require exact environment and a new stage.\n'+command+'\n', encoding='utf-8')
        command = '& '+q(sys.executable)+' -B '+q(HERE/'delivery.py')+' --data-root '+q(root)
        command += ' --report '+q(a.report)+' --report-seal '+q(a.report_seal)
        command += ' --validation '+q(a.validation)+' --validation-seal '+q(a.validation_seal)
        command += ' --output (Join-Path '+q(root)+" '6.Reproducibility/motion_time_structure_delivery_REPLAY_NEW_NAME')"
        (out/'RUN.ps1').write_text(command+'\n', encoding='utf-8')
        verify_archive(report, a.report_seal); verify_archive(validation, a.validation_seal)
        dump(out/'run.json', dict(status='PASS_MOTION_TIME_STRUCTURE_FEASIBILITY_DELIVERY',
            method_judge='PROVISIONAL', engineering_passed=True, postseal_validation_passed=True,
            research_threshold_validation='NOT_ESTABLISHED', estimated_new_score_associations=False,
            fixed_score_family=8, source_and_old_archives_unchanged=True,
            frozen_replay_check='LAYOUT_AND_VERSIONS_CHECKED_FULL_ANALYSIS_NOT_REPEATED'))
        seal(out); print('MOTION_TIME_STRUCTURE_FINAL_DELIVERY_SEALED')
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_SEE_NEW_DELIVERY_STAGE')
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
