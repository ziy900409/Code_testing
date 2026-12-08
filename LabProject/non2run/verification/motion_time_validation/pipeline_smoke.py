"""Exercise actual C3D ingestion/manifest/policy CLI in an isolated synthetic root."""
import argparse
import copy
from pathlib import Path
import subprocess
import sys
import tempfile

import ezc3d
import numpy as np

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'));sys.path.insert(0, str(HERE))
from reproduction_io import dump, load, sha, verify_archive
from checks import fixture, reference


def run(root, manifest, mode, output):
    p = subprocess.run([sys.executable, '-B', str(UNIT/'tools/motion_time_validation_run.py'), mode,
        '--data-root', str(root), '--manifest', manifest, '--output', str(root/'6.Reproducibility'/output)],
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    return p, root/'6.Reproducibility'/output


def main():
    ap = argparse.ArgumentParser();ap.add_argument('--output', type=Path, required=True)
    out = ap.parse_args().output;out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='synthetic_reference_cli_') as tmp:
        root = Path(tmp);(root/'6.Reproducibility/collection').mkdir(parents=True)
        collection = root/'6.Reproducibility/collection'
        dump(collection/'evidence.json', dict(data_kind='SYNTHETIC_KNOWN_TRUTH', no_human_measurement=True))
        refs = []
        for i, split in enumerate(('setting', 'acceptance')):
            points, residual, lo, hi = fixture()
            c = ezc3d.c3d();c['parameters']['POINT']['RATE']['value'] = [100.]
            c['parameters']['POINT']['LABELS']['value'] = ['M1', 'M2', 'M3']
            c['parameters']['POINT']['UNITS']['value'] = ['mm']
            c['data']['points'] = np.concatenate(((points+i).transpose(2, 1, 0), np.ones((1, 3, len(points)))), axis=0)
            path = collection/(split+'.c3d');c.write(str(path))
            ref = reference();ref.pop('evidence_verified');ref.update(recording_id=split, split=split,
                c3d_path=path.relative_to(root).as_posix(), c3d_sha256=sha(path), raw_indices=[lo, hi])
            ref['evidence'] = [dict(role=role, path='6.Reproducibility/collection/evidence.json',
                sha256=sha(collection/'evidence.json'), review_status='human_verified', confirmed_by='SYNTHETIC_FIXTURE_ONLY')
                for role in ('identity', 'motion_reference', 'precision', 'synchronization', 'configuration', 'processing')]
            refs.append(ref)
        policy = dict(config_sha256=sha(HERE/'analysis_config_02.json'), frozen_before_acceptance=True,
            confirmed_by='SYNTHETIC_FIXTURE_ONLY', setting_c3d_sha256=[refs[0]['c3d_sha256']],
            acceptance_c3d_sha256=[refs[1]['c3d_sha256']])
        dump(collection/'policy.json', policy)
        manifest = dict(data_kind='SYNTHETIC_ONLY', policy=dict(path='6.Reproducibility/collection/policy.json', sha256=sha(collection/'policy.json')), references=refs)
        name = '6.Reproducibility/collection/references.json';dump(root/name, manifest)
        rows = []
        p, stage = run(root, name, 'references', 'valid')
        rows.append(dict(case='valid', exit_code=p.returncode, log=p.stdout+p.stderr))
        assert p.returncode == 0, (stage/'failure.txt').read_text(encoding='utf-8') if (stage/'failure.txt').exists() else p.stderr
        verify_archive(stage)
        for test_name in ('test_motion_time_validation.py', 'test_motion_reference_inventory.py'):
            assert sha(stage/'code/tests'/test_name) == sha(UNIT/'tests'/test_name)
        replay_output = root/'6.Reproducibility/frozen_valid'
        replay = subprocess.run([sys.executable, '-B', str(stage/'code/tools/motion_time_validation_run.py'),
            'references', '--data-root', str(root), '--manifest', name,
            '--output', str(replay_output)], capture_output=True, text=True, encoding='utf-8', errors='replace')
        assert replay.returncode == 0, replay.stdout+replay.stderr
        verify_archive(replay_output)
        rows.append(dict(case='execute_frozen_reference_entry', exit_code=replay.returncode,
            passed=True, test_sources_present_and_hash_verified=True))
        result = load(stage/'run.json');comparisons = load(stage/'comparisons.json')
        assert result['comparisons'] == 12 and len(comparisons) == 12
        assert result['policy_verified'] is True and not result['split']['blockers']
        assert all(r['method_status'] == 'PROVISIONAL_ACCEPTANCE_UNSET' for r in comparisons)
        # Declared scenarios remain incomplete; numerical ingestion does not confer full method validity.
        assert all('stationary' in v['missing'] for v in result['scenario_coverage'].values())
        invalid = copy.deepcopy(manifest);invalid['references'][0]['c3d_sha256'] = 'b'*64
        dump(collection/'invalid.json', invalid)
        p, stage2 = run(root, '6.Reproducibility/collection/invalid.json', 'reference-check', 'invalid')
        assert p.returncode == 0
        assert any('C3D_IDENTITY_UNVERIFIED' in r.get('quality', {}).get('blockers', []) for r in load(stage2/'reference_checks.json'))
        rows.append(dict(case='wrong_identity_rejected_as_row', exit_code=p.returncode, passed=True))
        leak = copy.deepcopy(manifest);leak['references'][1]['c3d_sha256'] = leak['references'][0]['c3d_sha256']
        dump(collection/'leak.json', leak)
        p, stage3 = run(root, '6.Reproducibility/collection/leak.json', 'references', 'leak')
        assert p.returncode == 0 and not load(stage3/'comparisons.json')
        assert 'RECORDING_SPLIT_LEAKAGE' in load(stage3/'run.json')['split']['blockers']
        rows.append(dict(case='split_leak_no_comparison', exit_code=p.returncode, passed=True))
        p, _ = run(root, name, 'references', 'valid')
        assert p.returncode != 0
        rows.append(dict(case='existing_output_rejected', exit_code=p.returncode, passed=True))
        dump(out/'checks.json', dict(status='PASS_SYNTHETIC_C3D_CLI_SMOKE', rows=rows,
            true_physical_reference=False, suite_uses_synthetic_human_review_placeholders=True,
            valid_comparisons=12, all_methods_remained_provisional=True))
    print('PASS_SYNTHETIC_C3D_CLI_SMOKE')


if __name__ == '__main__':main()
