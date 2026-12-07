"""Final private ledger: fixed report/validation seals and exact numeric invariance across presentation versions."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import load,source,sha,verify_archive,new_archive,seal,dump
from performance_motion_sources import verify_unchanged
from performance_motion_run import snapshot_code


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',type=Path,required=True)
    for arg in ('report','validation','previous-four-task','previous-validation','inventory'):p.add_argument('--'+arg,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.data_root.absolute()
    if not a.output.absolute().is_relative_to(root/'6.Reproducibility'):raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    out=new_archive(root,a.output)
    try:
        refs=[]
        for role,name in [('report',a.report),('validation',a.validation),('previous_four_task',a.previous_four_task),
                          ('previous_validation',a.previous_validation),('inventory',a.inventory)]:
            path=source(root,name);verify_archive(path)
            refs.append(dict(role=role,path=name,seal_sha256=sha(path/'FINAL_HASHES.json')))
        for report_name,validation_name in [(a.report,a.validation),(a.previous_four_task,a.previous_validation)]:
            report=source(root,report_name);validation=source(root,validation_name)
            assert load(report/'run.json')['status']=='PERFORMANCE_MOTION_EXPLORATORY_COMPLETE'
            vr=load(validation/'run.json')
            assert vr['status']=='PASS' and vr['report']==report_name
            assert vr['report_seal_sha256']==sha(report/'FINAL_HASHES.json')
            assert all(c['passed'] and not c.get('error',False) for c in load(validation/'checks.json'))
        new=source(root,a.report);old=source(root,a.previous_four_task)
        names=['recordings.json','recordings.csv','models.json','model_summary.csv','sensitivities.json',
               'contrasts.json','contrasts.csv','repeatability.json','repeatability.csv',
               'repeatability_contrasts.json','repeatability_contrasts.csv','exclusions.csv',
               'smallflick_version_models.csv','smallflick_version_contrasts.csv','analysis_config.json']
        numeric=[]
        for name in names:
            assert sha(new/name)==sha(old/name),'NUMERIC_CHANGE_DURING_PRESENTATION_INCREMENT'
            numeric.append(dict(file=name,sha256=sha(new/name),identical=True))
        for name in ['recordings.json','models.json','sensitivities.json','contrasts.json',
                     'repeatability.json','repeatability_contrasts.json','reconstruction_audit.json']:
            relative='m2_reconstruction/'+name
            assert sha(new/relative)==sha(old/relative),'SENSITIVITY_CHANGED_DURING_PRESENTATION_INCREMENT'
            numeric.append(dict(file=relative,sha256=sha(new/relative),identical=True))
        manifest=load(new/'source_manifest.json')
        verify_unchanged(root,manifest)
        assert load(new/'inputs_after.json')==manifest['inputs_before']
        assert load(HERE/'GUARDS_UTF8_REPORT_02.json')['passed']
        from presentation_oracle import verify_presentation
        dump(out/'presentation_replay.json',verify_presentation(new))
        snapshot_code(out)
        def q(v):return "'"+str(v).replace("'","''")+"'"
        command='& '+q(sys.executable)+' -B '+q(Path(__file__).resolve())+' --data-root '+q(root)
        for flag in ('report','validation','previous_four_task','previous_validation','inventory'):
            command+=' --'+flag.replace('_','-')+' '+q(getattr(a,flag))
        command+=' --output (Join-Path '+q(root)+" '6.Reproducibility/performance_four_tasks_delivery_REPLAY_NEW_NAME')"
        (out/'RUN.ps1').write_text('# Use a new output directory; numerical analysis replay is in the referenced analysis RUN.ps1.\n'+command+'\n',encoding='utf-8')
        dump(out/'references.json',refs);dump(out/'numerical_invariance.json',numeric)
        dump(out/'inputs_after.json',verify_unchanged(root,manifest))
        dump(out/'run.json',dict(status='PASS_FOUR_TASK_DELIVERY',report=a.report,validation=a.validation,
            independent_validation=True,presentation_increment_numeric_invariance=True,
            old_three_task_delivery_unchanged=True,method_judge='PROVISIONAL',
            noninferiority_status='NOT_ASSESSED_NO_MARGIN',GridShot_repeatability='NOT_ESTIMABLE_NO_REPEATS'))
        seal(out);print('FOUR_TASK_FINAL_DELIVERY_AUDIT_SEALED')
    except Exception:
        import traceback
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_SEE_STUDY_DELIVERY_AUDIT');return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
