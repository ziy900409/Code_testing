"""Synthetic impact of prohibited alternatives; never reads research data."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'));sys.path.insert(0,str(HERE))
from inputs import recording as r,jobs
from personal_condition_response import prepare,calculate,TASKS
from reproduction_io import dump


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=[r('A','B',1,None,1000),r('A','B',2,100,None),r('A','B',3,10,100),r('A','I',8,2,50)]
    o=calculate(prepare(rows,jobs(rows)),{t:3 for t in TASKS})
    point=next(p for p in o['points'] if p['metric']=='heading_area' and p['comparator']=='I')
    dump(a.output,dict(synthetic_only=True,joint_delta_Score=point['delta_Score'],
        prohibited_separate_mean_delta_Score=(1000+100)/2-50,
        available_people=sum(s['n'] for s in o['summaries'] if s['metric']=='heading_area' and s['comparator']=='I' and s['selection']=='available'),
        complete_people=sum(s['n'] for s in o['summaries'] if s['metric']=='heading_area' and s['comparator']=='I' and s['selection']=='complete'),
        subject_equal_mean=(10+40)/2,prohibited_trial_weighted_mean=(3*10+40)/4))


if __name__=='__main__':main()
