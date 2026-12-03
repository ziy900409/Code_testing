"""Execute synthetic checks and scratch-only mutants; preserves the old evidence."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
source=UNIT/'tools/asymmetry_exploration.py'
original=source.read_text(encoding='utf-8')
mutations={
 'shorten_long_window':("start/fs + seconds)","start/fs + 20)"),
 'ignore_fourth_marker':("filtered[:, 3]-filtered[:, 2]\n    angles = angle_between", "filtered[:, 1]-filtered[:, 0]\n    angles = angle_between"),
 'first_trial_instead_of_mean':("np.mean([r[name] for r in rows])","np.mean([rows[0][name]])"),
 'omit_emg_centering':("emg_W=emg-means","emg_W=emg"),
 'omit_product_term':("design['condition_'+c] = (frame.condition==c).astype(float)","pass"),
 'include_boolean_measurements':("type(v) in (float, int)","isinstance(v, (float, int))"),
}
records={}
with tempfile.TemporaryDirectory(prefix='asymmetry_synthetic_') as scratch:
    unit=Path(scratch)/'non2run'
    shutil.copytree(UNIT/'tools',unit/'tools',ignore=shutil.ignore_patterns('__pycache__'))
    (unit/'tests').mkdir();shutil.copyfile(UNIT/'tests/test_asymmetry_exploration.py',unit/'tests/test_asymmetry_exploration.py')
    (unit/'verification/finger_angle_statistics').mkdir(parents=True)
    shutil.copyfile(UNIT/'verification/finger_angle_statistics/oracle.py',unit/'verification/finger_angle_statistics/oracle.py')
    for name,pair in [('M0',None),*mutations.items()]:
        if pair and original.count(pair[0])!=1:
            raise RuntimeError('Mutation target must be unique: '+name)
        (unit/'tools/asymmetry_exploration.py').write_text(original if pair is None else original.replace(*pair),encoding='utf-8')
        proc=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(unit/'tests'),
                             '-p','test_asymmetry_exploration.py','-v'],capture_output=True,text=True)
        output=proc.stdout+proc.stderr
        records[name]=dict(exit_code=proc.returncode,assertion_failures=output.count('\nFAIL:'),
                           errors=output.count('\nERROR:'),output=output,
                           killed_by_assertion=proc.returncode!=0 and '\nFAIL:' in output)
records['all_discriminated']=records['M0']['exit_code']==0 and all(
    r['killed_by_assertion'] and r['errors']==0 for k,r in records.items() if isinstance(r,dict) and k!='M0')
(HERE/'CHECKS.json').write_text(json.dumps(records,ensure_ascii=True,indent=2)+'\n',encoding='utf-8')
for k,r in records.items():
    if isinstance(r,dict):print(k,'exit',r['exit_code'],'assertions',r['assertion_failures'],'errors',r['errors'])
raise SystemExit(0 if records['all_discriminated'] else 1)
