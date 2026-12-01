"""One-time phase seal and read-only working/index/commit verification."""
import argparse
from decimal import Decimal
import json
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
REPO = UNIT.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(UNIT / 'tools'))
from baseline import BASE, STUDY, archive_state
from reproduction_io import dump, load, sha, verify_archive

SEAL = HERE / 'EVIDENCE_HASHES.json'
DOCS = {'PROGRESS.md', 'REPRODUCTION_PLAN.md', 'ANALYSIS_ENVIRONMENT.md', 'CORTEX_TIMING_DECISIONS.md',
        'verification/kb-drafts/KB-WRITES.md'}


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO, stderr=subprocess.PIPE)


def verify_bytes(revision):
    records = load(SEAL)
    for relative, expected in records.items():
        name = 'LabProject/non2run/' + relative
        data = git('show', revision + ':' + name)
        assert __import__('hashlib').sha256(data).hexdigest() == expected, name
    name = SEAL.relative_to(REPO).as_posix()
    assert git('show', revision + ':' + name) == SEAL.read_bytes()
    print('PASS_RECORDED_HASHES_EQUAL_' + ('COMMIT' if revision else 'INDEX') + '_BYTES')


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--verify', action='store_true')
    p.add_argument('--index-only', action='store_true')
    p.add_argument('--commit-only', action='store_true')
    a = p.parse_args(argv)
    if a.index_only or a.commit_only:
        verify_bytes('HEAD' if a.commit_only else '')
        return
    if a.verify:
        assert all(sha(UNIT / n) == h for n, h in load(SEAL).items())
        print('PASS_PHASE_EVIDENCE_HASHES_READ_ONLY')
        return
    assert not SEAL.exists(), 'Already sealed. Use read-only verification.'
    assert git('rev-parse', 'HEAD').decode().strip() == BASE
    checks, reg = load(HERE / 'CHECKS.json'), load(HERE / 'REGRESSION.json')
    assert checks['all_discriminated'] and checks['m0_reds_subtracted'] and checks['sources_unchanged']
    assert not reg['assertions'] and not reg['errors'] and reg['exit_code'] == 0
    assert all(sha(UNIT / n) == h for n, h in checks['sources'].items())
    for m in checks['mutants']:
        assert m['killed_by_assertion'] and not m['repo']['new_errors'] and not m['checks']['new_errors']
    # Earlier evidence remains exact bytes. Historical docs intentionally receive new handoff text.
    old_seals = 0
    for path in (UNIT / 'verification').glob('*/EVIDENCE_HASHES.json'):
        if path == SEAL: continue
        for name, digest in load(path).items():
            name = name.replace('\\', '/')
            target = UNIT / name if (UNIT / name).is_file() else path.parent / name
            assert target.resolve().is_relative_to(UNIT)
            if target.relative_to(UNIT).as_posix() not in DOCS:
                assert sha(target) == digest, 'Legacy evidence changed.'
        old_seals += 1
    for name in git('ls-tree', '-r', '--name-only', BASE, '--', 'LabProject/non2run').decode().splitlines():
        if name.removeprefix('LabProject/non2run/') in DOCS: continue
        assert (REPO / name).is_file()
        if (REPO / name).read_bytes() != git('show', BASE + ':' + name):
            assert git('hash-object', '--path=' + name, name).strip() == git('rev-parse', BASE + ':' + name).strip()
    before = load(HERE / 'PREFLIGHT.json')['previous_archive_state']
    assert archive_state() == before, 'Existing successful/INCOMPLETE study archive changed.'
    report = STUDY / '6.Reproducibility/integration_20261201_01'
    view = STUDY / '6.Reproducibility/integration_20261201_02'
    verify_archive(report)
    verify_archive(view)
    assert load(report / 'independent_verification.json')['source_snapshots_independently_rehashed']
    assert load(view / 'run.json')['prior']['seal_sha256'] == sha(report / 'FINAL_HASHES.json')
    status = load(view / 'STATUS.json')
    assert not status['authenticated_subjects'] and status['all_science_not_executed']
    assert not status['statistical_inclusion']['subjects'] and status['comparison']['numeric_compared'] == 0
    official = load(STUDY / '6.Reproducibility/official_reexport_20261201_01/official_reexport/ATTEMPT_RESULT.json')
    assert len(official['comparisons']) == 5
    assert all(v == 'NOT_RUN_NO_OFFICIAL_EXPORT' for v in official['comparisons'].values())
    for folder in ('synthetic_01', 'synthetic_02'):
        verify_archive(HERE / folder)
    verify_archive(HERE / 'synthetic_02/driver')
    assert load(HERE / 'synthetic_02/retry_reference.json')['seal_sha256'] == sha(HERE / 'synthetic_01/FINAL_HASHES.json')
    modified = set(git('diff', '--name-only', BASE).decode().splitlines())
    untracked = set(git('ls-files', '--others', '--exclude-standard').decode().splitlines())
    changed = sorted(modified | untracked)
    assert not git('diff', '--name-only', '--diff-filter=D', BASE).strip()
    allowed = {'LabProject/non2run/' + n for n in DOCS | {'READINESS.md', 'tests/test_reproduction.py'}}
    allowed |= {'LabProject/non2run/tools/reproduction_' + n + '.py' for n in ('driver', 'io', 'records', 'synthetic')}
    prefixes = ['LabProject/non2run/verification/' + n + '/' for n in ('integration', 'aggregation', 'comparison')]
    assert changed and all(n in allowed or any(n.startswith(pre) for pre in prefixes) for n in changed)
    forbidden = set()
    for i in load(report / 'cohort_manifest.json')['source_identities']:
        forbidden.add(i['canonical_id'])
        forbidden.add(i['directory_id'])
        aliases = json.loads(i['file_aliases'])
        forbidden.update(aliases)
    for name in load(report / 'inputs_before.json'):
        forbidden.add(PureWindowsPath(name).name)
    forbidden = {x for x in forbidden if len(x) >= 2 and not x.isdecimal()}
    for name in changed:
        path = REPO / name
        assert path.suffix in {'.py', '.md', '.json', '.svg'}
        text = path.read_bytes().decode('utf-8', errors='strict')
        assert '\ufffd' not in text
        for token in forbidden:
            assert not re.search(r'(?<!\w)' + re.escape(token) + r'(?!\w)', text), 'Study identifier in new file.'
        if path.suffix == '.json': load(path)
    result = dict(baseline=BASE, utf8_strict=True, changes_only_authorized_non2run=True,
        source_and_spec_hashes=True, old_sources_and_evidence_preserved=True,
        old_seals_checked=old_seals, previous_success_and_incomplete_archives_unchanged=True,
        prior_archive_state=before, new_study_archives_sealed=True, old_five_not_run_preserved=True,
        privacy='New files checked for all audit source identities/aliases and input file basenames; synthetic data/source review. Not universal disclosure proof.',
        study_seal_sha256=sha(report / 'FINAL_HASHES.json'), status_view_seal_sha256=sha(view / 'FINAL_HASHES.json'),
        real_science_executed=False, formal_cohort_passed=False, method_approval='NONE',
        scope='No formal task adapter, admitted research metrics, statistics or authenticated old-result numerical pairs.',
        index_and_commit_bytes='Run --index-only before commit and --commit-only after commit.')
    dump(HERE / 'GUARDS.json', result)
    changed = sorted(set(changed) | {str((HERE / 'GUARDS.json').relative_to(REPO).as_posix())})
    dump(SEAL, {Path(n).relative_to('LabProject/non2run').as_posix(): sha(REPO / n) for n in changed if REPO / n != SEAL})
    print('PASS_UTF8_ISOLATION_OLD_NEW_SEALS_AND_SOURCE_EVIDENCE')


if __name__ == '__main__':
    main()
