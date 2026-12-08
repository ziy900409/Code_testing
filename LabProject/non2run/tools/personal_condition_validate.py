"""Post-seal independent replay of new condition-response aggregates."""
import argparse
from pathlib import Path
import sys
import traceback

from personal_condition_oracle import verify, verify_cells
from performance_motion_sources import verify_unchanged
from reproduction_io import load,dump,sha,source,verify_archive,new_archive,seal,provenance


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--report',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.data_root.absolute()
    assert a.output.absolute().is_relative_to(root/'6.Reproducibility')
    out=new_archive(root,a.output)
    try:
        report=source(root,a.report);verify_archive(report)
        digest=sha(report/'FINAL_HASHES.json')
        assert load(report/'run.json')['status']=='PERSONAL_CONDITION_RESPONSE_DESCRIPTIVE_COMPLETE'
        manifest=load(report/'source_manifest.json')
        dump(out/'inputs_before.json',verify_unchanged(root,manifest))
        result={k:load(report/(k+'.json')) for k in ('audit','cells','points','summaries','figure_sets')}
        records=load(report/'recordings.json')
        reuse=load(report/'numeric_reuse.json');upstream=source(root,reuse['path'])
        verify_archive(upstream,reuse['seal_sha256'])
        assert sha(report/'recordings.json')==sha(upstream/'recordings.json')==reuse['recordings_sha256']
        assert records==load(upstream/'recordings.json')
        assert manifest==load(upstream/'source_manifest.json')
        checks=verify(records,manifest['jobs'],manifest['expected_trials'],result)
        checks.append(verify_cells(root,manifest))
        dump(out/'checks.json',checks)
        assert all(c['passed'] and not c['error'] for c in checks),'INDEPENDENT_REPLAY_FAILED'
        dump(out/'code_version.json',provenance())
        dump(out/'references.json',load(report/'references.json'))
        dump(out/'inputs_after.json',verify_unchanged(root,manifest))
        verify_archive(report,digest)
        dump(out/'run.json',dict(status='PASS',report=a.report,report_seal_sha256=digest,
            checked=len(checks),method_judge='PROVISIONAL',source_invariance=True,
            scope='New aggregate enumeration and original score cells; raw motion oracle inherited fixed PASS'))
        def q(v):return "'"+str(v).replace("'","''")+"'"
        (out/'RUN.ps1').write_text('& '+q(sys.executable)+' -B '+q(Path(__file__).resolve())+' --data-root '+q(root)+' --report '+q(a.report)+
             ' --output (Join-Path '+q(root)+" '6.Reproducibility/personal_condition_validation_REPLAY_NEW_NAME')\n",encoding='utf-8')
        seal(out);print('PERSONAL_CONDITION_RESPONSE_POSTSEAL_VALIDATION_PASS',flush=True)
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_SEE_STUDY_RESPONSE_VALIDATION_FAILURE',flush=True)
        return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
