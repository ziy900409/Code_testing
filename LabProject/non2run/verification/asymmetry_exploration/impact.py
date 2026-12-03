"""Synthetic sensitivity to explicit duration; not experimental observations."""
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from asymmetry_exploration import duration_angles

p=np.tile([[0.,0,0],[1,0,0],[3,0,0],[4,0,0]],(15000,1,1))
a=np.radians(np.r_[np.repeat(30,2000),np.repeat(90,13000)])
p[:,3,0]=3+np.cos(a);p[:,3,1]=np.sin(a)
rows=[]
for seconds in (20,150):
    result=duration_angles(p,np.zeros((15000,4)),100,1,seconds)
    rows.append(dict(seconds=seconds,mean_angle=result['mean_angle'],sd_angle=result['sd_angle'],
                     original_indices=result['raw_indices'],basis='Assumed synthetic two-posture sequence.'))
(HERE/'IMPACT.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
print(json.dumps(rows))
