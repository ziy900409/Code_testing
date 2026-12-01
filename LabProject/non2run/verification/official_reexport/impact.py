"""Synthetic impact of conflating process observations with export success."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from official_reexport import launch_verdict

records=[dict(launched=True,has_exited=False,exit_code=None),
         dict(launched=True,has_exited=True,exit_code=0),
         dict(launched=True,has_exited=True,exit_code=7)]
result=dict(basis='Synthetic assumed states; no laboratory values or causal prevalence.',
    observations=[launch_verdict(r) for r in records],
    false_success_if_launch_equals_export=sum(bool(r['launched']) for r in records),
    false_success_if_zero_exit_equals_export=sum(r['exit_code']==0 for r in records),
    official_export_evidence_in_fixture=0,scientific_computation_changed=False)
(Path(__file__).parent/'IMPACT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
