"""Render slide layouts using invented data before any real briefing export."""
import argparse
from pathlib import Path
import sys
import traceback

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path[:0]=[str(UNIT/'tools'),str(UNIT/'tests')]
from test_finger_angle_statistics import synthetic_table
from finger_angle_statistics import decompose,fit_association,secondary_conditions
from finger_mr_briefing import style,draw_association,draw_conditions,draw_secondary,draw_people,draw_diagnostics,save
from reproduction_io import sha


def main(output):
    output.mkdir(parents=True,exist_ok=False)
    try:
        rows=synthetic_table();frame=decompose(rows);models={}
        models['primary']=fit_association(rows,'Score');models['condition_adjusted']=fit_association(rows,'Score',True)
        from scipy.stats import norm
        for endpoint in ('accuracy','hitcount','heading_area'):
            r=fit_association(rows,endpoint)
            if r['status'] in ('SUCCESS','BOUNDARY'):
                c=r['coefficients']['theta_W'];z=norm.ppf(1-.05/6)
                r.update(p_bonf3=min(1.,3*c['p']),ci_family3=[c['estimate']-z*c['se'],c['estimate']+z*c['se']])
            models[endpoint]=r
        font=style();render=[];data={};condition=secondary_conditions(rows)
        draw_association(output,frame,models,16,64,render,data)
        draw_conditions(output,frame,condition,16,render,data)
        draw_secondary(output,frame,models,16,render,data)
        draw_people(output,frame,render,data);draw_diagnostics(output,models,render)
        save(output/'CHECKS.json',dict(synthetic_only=True,render_passed=True,figures=render,font=font,
            plotting_source_sha256=sha(UNIT/'tools/finger_mr_briefing.py'),scope='Invented fixture, no real subjects or scientific findings.'))
        print('MR_SYNTHETIC_FIGURE_RENDER_PASS')
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('MR_SYNTHETIC_FIGURE_RENDER_FAILED')
        return 1
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);raise SystemExit(main(p.parse_args().output))
