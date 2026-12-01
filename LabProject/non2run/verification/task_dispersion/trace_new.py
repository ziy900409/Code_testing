"""New synthetic traces/impact only; never rewrite a prior phase."""
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,sha
from task_dispersion import marker_window,analyse_window,ellipse_geometry
from dispersion_statistics import paired_comparisons


def main():
    tool=Path('C:/Users/Hsin.YH.Yang/.codex/skills/sci-code-verify/scripts/trace.py')
    definitions=[('task_dispersion',['task_dispersion:marker_window','task_dispersion:ellipse_geometry'],'lo,hi,eigenvalues,semiaxes','lo,hi,semiaxes'),
                 ('dispersion_statistics',['dispersion_statistics:condition_anova','dispersion_statistics:paired_comparisons'],'sd,mean,differences','sd,mean')]
    for name,targets,variables,predict in definitions:
        folder=UNIT/'verification'/name
        out=folder/'trace_synthetic.json'
        assert not out.exists()
        command=[sys.executable,'-B',str(tool),'run','--inputs',str(folder/'inputs.py'),'--out',str(out),'--path',str(UNIT/'tools'),'--max-elems','6']
        for target in targets:command+=['--target',target]
        p=subprocess.run(command,capture_output=True,encoding='utf-8');assert p.returncode==0,p.stderr
        q=subprocess.run([sys.executable,'-B',str(tool),'render',str(out),'--vars',variables,'--predict',predict,'--doc-dir',str(folder)],capture_output=True,encoding='utf-8');assert q.returncode==0,q.stderr
        (folder/'TRACE.md').write_text(q.stdout,encoding='utf-8',newline='\n')
        dump(folder/'TRACE_META.json',dict(tool_sha256=sha(tool),targets=targets,vars=variables,predict=predict,exit_codes=[p.returncode,q.returncode],real_inputs=False))
    xy=[[2,0],[-2,0],[0,1],[0,-1]]
    baseline=ellipse_geometry(xy,2.45);alternative=ellipse_geometry(xy,2.5)
    dump(HERE/'IMPACT.json',dict(assumptions='Invented four-point coordinates, not study values.',
        area_radius_245=baseline['geometric_area'],area_radius_250=alternative['geometric_area'],
        historical_reported_area=5.99*np.pi*4/3,ratio_unchanged=baseline['axis_ratio']==alternative['axis_ratio'],
        method_judge='PROVISIONAL'))
    x=[[5,4,2,1],[6,4,3,2],[7,4,1,6],[8,4,5,3]]
    a=paired_comparisons(x,['I','B','HS','DA'],.95,'bonferroni',6)
    b=paired_comparisons(x,['I','B','HS','DA'],.95,'bonferroni',12)
    dump(UNIT/'verification/dispersion_statistics/IMPACT.json',dict(assumptions='Invented complete matrix; family12 is an alternative, not the selected per-task protocol.',
        family6_p=a[0]['p_bonf'],family12_p=b[0]['p_bonf'],difference_mean=a[0]['mean_difference'],method_judge='PROVISIONAL'))
    print('PASS_NEW_SYNTHETIC_TRACES_AND_IMPACTS')


if __name__=='__main__':main()
