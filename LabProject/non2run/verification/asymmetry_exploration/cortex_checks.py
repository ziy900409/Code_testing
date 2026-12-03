"""Synthetic M0/mutants for worksheet identity and trial authority; scratch only."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
original=(UNIT/'tools/cortex_staging_exploration.py').read_text(encoding='utf-8')
mutations={
 'filename_alias_as_score_owner':("score_subject=row['sheet']","score_subject=PureWindowsPath(str(f['Motion_File_C3D'])).stem"),
 'ignore_staging_policy':("or policy=='staging'","or False"),
 'ignore_gridshot_rerecording':("(j['task']=='GridShot' or policy=='staging')","(policy=='staging')"),
 'overwrite_original_staging_trial':("staging_trial=positive_trial(f['Trial'])","staging_trial=positive_trial(old['capture_trial'])"),
 'accept_duplicate_source_rows':("if len(set(cortex_ids))!=len(cortex_ids) or len(set(keys))!=len(keys):","if False:"),
}
records={}
with tempfile.TemporaryDirectory(prefix='cortex_staging_synthetic_') as tmp:
    unit=Path(tmp)/'non2run'
    shutil.copytree(UNIT/'tools',unit/'tools',ignore=shutil.ignore_patterns('__pycache__'))
    (unit/'tests').mkdir();shutil.copyfile(UNIT/'tests/test_cortex_staging_exploration.py',unit/'tests/test_cortex_staging_exploration.py')
    for name,pair in [('M0',None),*mutations.items()]:
        if pair and original.count(pair[0])!=1:raise RuntimeError('Mutation is not unique: '+name)
        (unit/'tools/cortex_staging_exploration.py').write_text(original if pair is None else original.replace(*pair),encoding='utf-8')
        result=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(unit/'tests'),
            '-p','test_cortex_staging_exploration.py','-v'],capture_output=True,text=True)
        output=result.stdout+result.stderr
        records[name]=dict(exit_code=result.returncode,assertion_failures=output.count('\nFAIL:'),
            errors=output.count('\nERROR:'),output=output,
            killed_by_assertion=result.returncode!=0 and '\nFAIL:' in output)
records['all_discriminated']=records['M0']['exit_code']==0 and all(
    v['killed_by_assertion'] and v['errors']==0 for k,v in records.items() if isinstance(v,dict) and k!='M0')
(HERE/'CORTEX_CHECKS.json').write_text(json.dumps(records,ensure_ascii=True,indent=2)+'\n',encoding='utf-8')
for k,v in records.items():
    if isinstance(v,dict):print(k,'exit',v['exit_code'],'assertions',v['assertion_failures'],'errors',v['errors'])
raise SystemExit(0 if records['all_discriminated'] else 1)
