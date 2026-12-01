"""Preserve first archive and explicitly reference it in a new synthetic stage."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
from reproduction_io import dump, new_archive, seal, sha, verify_archive
from reproduction_driver import synthetic_stage


def main():
    prior = HERE / 'synthetic_01'
    verify_archive(prior)
    out = new_archive(HERE, HERE / 'synthetic_02')
    dump(out / 'retry_reference.json', dict(path='synthetic_01', seal_sha256=sha(prior / 'FINAL_HASHES.json'),
        reason='New diagnostic aggregate/comparison outputs after initial recipe archive. Initial successful archive is preserved.',
        kind='SYNTHETIC_ONLY'))
    code = synthetic_stage(out / 'driver')
    if code:
        print('INCOMPLETE_SYNTHETIC_RETRY')
        return code
    verify_archive(out / 'driver')
    dump(out / 'run.json', dict(status='SUCCESS_SYNTHETIC', formal_usable=False,
        nested_seal_sha256=sha(out / 'driver/FINAL_HASHES.json'), retry_of='synthetic_01',
        limitations='No real-data task adapters, formal statistics or study figures.'))
    seal(out)
    print('PASS_SYNTHETIC_RETRY_WITH_EXPLICIT_PRIOR_REFERENCE')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
