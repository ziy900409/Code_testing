"""Append-only report presentation revision from explicitly sealed, independently validated numeric tables."""
import argparse
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import load,source,sha,verify_archive,new_archive,seal,dump
from performance_motion_sources import verify_unchanged
from performance_motion_run import snapshot_code
from performance_motion_report import report
from presentation_oracle import verify_presentation


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--numeric-report',required=True);p.add_argument('--numeric-validation',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.data_root.absolute()
    if not a.output.absolute().is_relative_to(root/'6.Reproducibility'):raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    out=new_archive(root,a.output)
    try:
        old=source(root,a.numeric_report);validation=source(root,a.numeric_validation)
        verify_archive(old);verify_archive(validation)
        vr=load(validation/'run.json')
        assert load(old/'run.json')['status']=='PERFORMANCE_MOTION_EXPLORATORY_COMPLETE'
        assert vr['status']=='PASS' and vr['report']==a.numeric_report and vr['report_seal_sha256']==sha(old/'FINAL_HASHES.json')
        assert all(c['passed'] and not c.get('error',False) for c in load(validation/'checks.json'))
        manifest=load(old/'source_manifest.json');verify_unchanged(root,manifest)
        exclude={'FINAL_HASHES.json','REPORT.html','report_acceptance.json','run.json','RUN.ps1','code_version.json',
                 'source_manifest.json','inputs_after.json','smallflick_set_counts.json'}
        reused=[]
        for path in old.rglob('*'):
            relative=path.relative_to(old)
            if not path.is_file() or relative.parts[0] in ('code','specifications','figures') or relative.as_posix() in exclude:continue
            target=out/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
            assert sha(path)==sha(target)
            reused.append(dict(file=relative.as_posix(),sha256=sha(target)))
        snapshot_code(out)
        refs=[dict(role='presentation_numeric_source',path=a.numeric_report,seal_sha256=sha(old/'FINAL_HASHES.json')),
              dict(role='presentation_numeric_validation',path=a.numeric_validation,seal_sha256=sha(validation/'FINAL_HASHES.json'))]
        manifest['references']+=refs;dump(out/'source_manifest.json',manifest)
        dump(out/'numeric_reuse.json',dict(references=refs,files=reused,policy='Exact sealed numbers; presentation only; no refitting'))
        def q(v):return "'"+str(v).replace("'","''")+"'"
        command='& '+q(sys.executable)+' -B '+q(Path(__file__).resolve())+' --data-root '+q(root)
        command+=' --numeric-report '+q(a.numeric_report)+' --numeric-validation '+q(a.numeric_validation)
        command+=' --output (Join-Path '+q(root)+" '6.Reproducibility/performance_four_tasks_report_REPLAY_NEW_NAME')"
        (out/'RUN.ps1').write_text('# Use a new output directory.\n'+command+'\n',encoding='utf-8')
        report(out)
        dump(out/'presentation_checks.json',verify_presentation(out))
        dump(out/'inputs_after.json',verify_unchanged(root,manifest))
        dump(out/'run.json',dict(status='PERFORMANCE_MOTION_EXPLORATORY_COMPLETE',presentation_rebuild_only=True,
            numerical_analysis=a.numeric_report,numerical_analysis_validation=a.numeric_validation,
            numerical_files_exact=True,independent_numeric_checks_reused_from_fixed_seal=True,
            presentation_checks_passed=True,source_invariance=True,old_archives_invariance=True,
            method_judge='PROVISIONAL',noninferiority_status='NOT_ASSESSED_NO_MARGIN',
            GridShot_repeatability='NOT_ESTIMABLE_NO_REPEATS'))
        seal(out);print('FOUR_TASK_PRESENTATION_REPORT_SEALED')
    except Exception:
        import traceback
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_SEE_STUDY_PRESENTATION_STAGE');return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
