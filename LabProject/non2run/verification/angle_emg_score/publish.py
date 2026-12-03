"""Re-render a sealed analysis without recalculating or selecting scientific results."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import traceback
import warnings

import pandas as pd

UNIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import new_archive,seal,verify_archive,source,sha,load,provenance
from angle_emg_score_report import make_figures,write_report,validate_outputs


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def run(a):
    root=a.data_root.absolute();parent=source(root,a.analysis)
    verify_archive(parent);digest=sha(parent/'FINAL_HASHES.json')
    state=load(parent/'run.json')
    if not state['source_invariance'] or not state['output_acceptance']:raise ValueError('ANALYSIS_NOT_ACCEPTED')
    out=new_archive(root,a.output)
    try:
        excluded={'figures','REPORT.html','REPORT.md','FINAL_HASHES.json','run.json','code_version.json',
                  'output_acceptance.json','RUN.ps1','code'}
        copied={}
        for path in parent.rglob('*'):
            relative=path.relative_to(parent)
            if not path.is_file() or relative.parts[0] in excluded:continue
            target=out/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target);copied[relative.as_posix()]=sha(path)
        code=out/'code';shutil.copytree(parent/'code',code)
        shutil.copyfile(UNIT/'tools/angle_emg_score_report.py',code/'angle_emg_score_report.py')
        shutil.copyfile(__file__,out/'publish.py')
        shutil.copyfile(parent/'RUN.ps1',out/'RUN_ANALYSIS.ps1')
        save(out/'code_version.json',provenance())
        if a.prior_attempt:
            prior=source(root,a.prior_attempt)
            if not (prior/'INCOMPLETE').exists():raise ValueError('PRIOR_PUBLICATION_NOT_INCOMPLETE')
            save(out/'prior_publication_attempt.json',dict(path=a.prior_attempt,
                files={p.relative_to(prior).as_posix():sha(p) for p in prior.rglob('*') if p.is_file()},
                resolution='Write code_version before local-link acceptance; prior numeric tables and glyph checks already passed'))
        base=pd.DataFrame(load(parent/'integrated_recordings.json'))
        frame=pd.DataFrame(load(parent/'integrated_trial_channels.json'))
        names=['model_summary','model_diagnostics','leave_one_subject_out','sensitivity','between_person_descriptive',
               'person_means','exclusions','flow_counts']
        tables={name:pd.read_csv(parent/(name+'.csv'),float_precision='round_trip') for name in names}
        selected=load(parent/'source_selection.json')['selected_muscles'];models=load(parent/'models.json')
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            pictures=make_figures(out,base,frame,selected,tables,models)
            write_report(out,base,frame,selected,tables,models,pictures)
            checks=validate_outputs(out,base,frame,tables,models,pictures)
        font_warnings=[str(w.message) for w in captured if 'Glyph' in str(w.message) and 'missing' in str(w.message)]
        checks.append(dict(check='no_missing_glyph_warnings',passed=not font_warnings,count=len(font_warnings)))
        checks.append(dict(check='all_scientific_tables_copied_exactly',passed=all(sha(out/name)==s for name,s in copied.items()),
                           files=len(copied)))
        save(out/'render_warnings.json',[dict(category=w.category.__name__,message=str(w.message)) for w in captured])
        save(out/'output_acceptance.json',checks)
        if not all(c['passed'] for c in checks):raise ValueError('PUBLICATION_ACCEPTANCE_FAILED')
        verify_archive(parent,digest)
        save(out/'publication_provenance.json',dict(analysis=a.analysis,analysis_seal_sha256=digest,
            numeric_inputs='Exact sealed tables, models, source lineage and sensitivity results; no model refit or selection',
            change='Font glyph coverage, presentation and read-only revalidation',copied_hashes=copied))
        state.update(status='EXPLORATORY_INTEGRATION_REPORT_COMPLETE',publication_completed_at=datetime.now().astimezone().isoformat(),
                     analysis_archive=a.analysis,analysis_seal_sha256=digest,figure_pairs=len(pictures),font_glyph_coverage_passed=True)
        save(out/'run.json',state)
        command=f"& '{sys.executable}' -B '{Path(__file__)}' --data-root '{root}' --analysis '{a.analysis}' --output (Join-Path '{root}' '6.Reproducibility/angle_emg_score_report_NEW_UNIQUE_NAME')\n"
        (out/'RUN.ps1').write_text(command,encoding='utf-8-sig')
        seal(out);print('SEALED_INTEGRATION_PUBLICATION_COMPLETE',flush=True);return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_INTEGRATION_PUBLICATION',flush=True);return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--analysis',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prior-attempt')
    return run(p.parse_args())


if __name__=='__main__':raise SystemExit(main())
