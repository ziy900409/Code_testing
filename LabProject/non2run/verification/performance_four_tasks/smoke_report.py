"""One full four-task synthetic report, preserving only pure synthetic preview/evidence."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'));sys.path.insert(0,str(UNIT/'tests'))
from test_performance_four_tasks import assembled_frame
from performance_motion_run import model_runs,comparisons_and_repeats,save
from performance_motion_report import report
from reproduction_io import load


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='four-task-report-synthetic-') as name:
        out=Path(name);config=load(HERE/'analysis_config.json');f=assembled_frame()
        manifest=dict(scores=f.to_dict('records'),expected_trials={'LargeFlick':3,'SmallFlick':3,'SmallTrack':3,'GridShot':1})
        save(out/'analysis_config.json',config);save(out/'source_manifest.json',manifest);save(out/'recordings.json',f.to_dict('records'))
        f.to_csv(out/'recordings.csv',index=False)
        model_runs(out,f,config);comparisons_and_repeats(out,f,manifest,config)
        folder=out/'m2_reconstruction';folder.mkdir();sf=f[f.task=='SmallFlick'].copy()
        save(folder/'recordings.json',sf.to_dict('records'))
        save(folder/'reconstruction_audit.json',[dict(job_id=r.job_id,subject=r.subject,condition=r.condition,
            status='UNCHANGED_NO_M2_GAP',filled_frames=0,longest_gap=0,source_ranges=[]) for _,r in sf.iterrows()])
        model_runs(folder,sf,config,tasks=('SmallFlick',));comparisons_and_repeats(folder,sf,manifest,config,tasks=('SmallFlick',))
        import pandas as pd
        for stem in ('model_summary','contrasts'):
            main=pd.read_csv(out/(stem+'.csv'));main=main[main.task=='SmallFlick'].assign(version='primary_no_fill')
            alt=pd.read_csv(folder/(stem+'.csv')).assign(version='M2_reconstruction_sensitivity')
            label='models' if stem=='model_summary' else 'contrasts'
            pd.concat([main,alt],ignore_index=True).to_csv(out/('smallflick_version_'+label+'.csv'),index=False)
        specs=out/'specifications/performance_four_tasks';specs.mkdir(parents=True);shutil.copyfile(HERE/'SPEC.md',specs/'SPEC.md')
        # Report links are checked against real targets, including the sensitivity exports.
        for item in ('RUN.ps1','independent_checks.json','m2_reconstruction/reconstruction_audit.csv'):
            (out/item).write_text('Synthetic smoke artifact\n',encoding='utf-8')
        report(out)
        acceptance=load(out/'report_acceptance.json')
        assert acceptance['task_panels']==['LargeFlick','SmallFlick','SmallTrack','GridShot']
        assert len(acceptance['smallflick_figures'])>=10
        page=(out/'REPORT.html').read_text(encoding='utf-8')
        assert all(t in page for t in config['tasks']) and '原三任務結果的校正範圍已擴大' in page
        shutil.copyfile(out/'figures/heading_area_between.png',a.output/'synthetic_four_task_preview.png')
        shutil.copyfile(out/'report_acceptance.json',a.output/'REPORT_ACCEPTANCE.json')
        save(a.output/'SMOKE.json',dict(passed=True,synthetic_only=True,full_report_rendered=True))
    print('FOUR_TASK_SYNTHETIC_REPORT_PASS')


if __name__=='__main__':main()
