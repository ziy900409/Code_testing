"""New-stage recovery of completed angle/statistic bytes; no numerical rerun."""
import argparse
from pathlib import Path
import shutil
import sys
import traceback

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path[:0]=[str(UNIT/'tools')]
from reproduction_io import dump,load,new_archive,provenance,seal,sha,snapshot,source,verify_archive,ReproductionError
from finger_angle_score_run import emg_quality,report,FILTER


def recover(root,prior,preflight,out):
    if not (prior/'INCOMPLETE').exists():raise ReproductionError('RECOVERY_REQUIRES_PRESERVED_INCOMPLETE')
    proof=load(HERE/'IO_INCREMENT.json');assert proof['all_discriminated'] and proof['numeric_functions_unchanged_AST']
    before={p.relative_to(prior).as_posix():snapshot(p) for p in prior.rglob('*') if p.is_file()}
    dump(out/'prior_attempt.json',dict(path=prior.relative_to(root).as_posix(),files=before,
        original_driver_sha256=sha(HERE/'runner_before_io_fix.py'),reason='EMG channel Unicode serialization only; numerical files reused byte-for-byte.'))
    verify_archive(preflight);state=load(preflight/'run.json');pairs=load(preflight/'pairs.json')
    for name,s in state['source_snapshots'].items():
        if snapshot(source(root,name))!=s:raise ReproductionError('RECOVERY_SOURCE_DRIFT')
    omit={'INCOMPLETE','failure.txt','emg_quality.json'}
    for p in prior.iterdir():
        if p.name in omit:continue
        if p.is_dir():shutil.copytree(p,out/p.name)
        else:shutil.copyfile(p,out/p.name)
    for name,record in before.items():
        if name.split('/')[0] not in omit and sha(out/name)!=record['sha256']:
            raise ReproductionError('RECOVERY_NUMERIC_BYTES_DIFFER')
    metrics=load(out/'trial_metrics.json');table=load(out/'subject_condition.json');models=load(out/'models.json')
    conditions=load(out/'condition_statistics.json');failures=load(out/'failures.json')
    emg,emg_sources=emg_quality(root,pairs,out)
    after={name:snapshot(source(root,name)) for name in state['source_snapshots']}
    if after!=state['source_snapshots'] or any(snapshot(source(root,name))!=s for name,s in emg_sources.items()):
        raise ReproductionError('RECOVERY_INPUT_CHANGED')
    heading=root/'6.Reproducibility/heading_analysis_20261201_01';verify_archive(heading)
    included={r['subject'] for r in table};trials=sorted(t for r in table for t in r['trials'])
    run=dict(status='COMPLETE_ANGLE_SCORE_ANALYSIS_PROVISIONAL_METHOD',
        preflight=dict(path=preflight.relative_to(root).as_posix(),seal_sha256=sha(preflight/'FINAL_HASHES.json')),
        heading=dict(path=heading.relative_to(root).as_posix(),seal_sha256=sha(heading/'FINAL_HASHES.json')),
        source_snapshots=state['source_snapshots'],source_snapshots_after=after,emg_source_snapshots=emg_sources,
        selected_trials=[p['motion']['job_id'] for p in pairs],angle_success_trials=[m['trial'] for m in metrics],
        included_trials=trials,included_subjects=sorted(included),models={k:r['status'] for k,r in models.items()},
        provenance=provenance(),acceptance_sha256=sha(HERE/'ACCEPTANCE_COMBINED.json'),filter=FILTER,seconds=20,
        method_judge='PROVISIONAL_NOT_PROMOTED',formal_EMG=False,
        independent_trials_passed=len(load(out/'independent_trials.json')),single_batch_replay_passed=len(load(out/'single_batch_replay.json')),
        recovery=dict(prior_attempt_sha256=sha(out/'prior_attempt.json'),angles_models_and_figures_recomputed=False,
            reused_original_driver_sha256=sha(HERE/'runner_before_io_fix.py'),io_increment_sha256=sha(HERE/'IO_INCREMENT.json')))
    dump(out/'run.json',run)
    report(out,run,metrics,table,models,conditions,emg,failures)
    if before!={p.relative_to(prior).as_posix():snapshot(p) for p in prior.rglob('*') if p.is_file()}:
        raise ReproductionError('PRIOR_INCOMPLETE_CHANGED')
    dump(out/'recovery_checks.json',dict(all_reused_files_byte_equal=True,prior_incomplete_unchanged=True,original_sources_unchanged=True,
         recovered_codepoints_reversible=True,numerical_rerun=False))


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--preflight',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        recover(root,source(root,str(a.prior.absolute().relative_to(root))),source(root,str(a.preflight.absolute().relative_to(root))),out)
        seal(out);print('RECOVERED_ANALYSIS_STAGE_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_RECOVERY_STAGE');return 1


if __name__=='__main__':raise SystemExit(main())
