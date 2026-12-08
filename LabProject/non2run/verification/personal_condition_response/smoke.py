"""Full synthetic HTML/figure export check; temporary visuals never contain real data."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'));sys.path.insert(0,str(HERE))
from inputs import recording,jobs
from personal_condition_response import prepare,calculate,TASKS
from personal_condition_report import write_report
from reproduction_io import dump,load


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[recording(person,c,i,10+i+(3 if c=='B' else 0),100+i+(20 if c=='B' else 0),task=t)
          for person in ('Synthetic_A','Synthetic_Z') for t in TASKS for c in ('B','I','DA','HS')
          for i in ((1,) if t=='GridShot' else (1,2,3))]
    rows[0]['heading_area']=None;rows[0]['heading_area_status']='NOT_AVAILABLE'
    result=calculate(prepare(rows,jobs(rows)),{t:1 if t=='GridShot' else 3 for t in TASKS})
    with tempfile.TemporaryDirectory(prefix='personal_response_smoke_') as folder:
        out=Path(folder)
        for name,value in result.items():dump(out/(name+'.json'),value)
        for name in ('summaries','points','cells','audit'):(out/(name+'.csv')).write_text('synthetic\n',encoding='utf-8')
        for name in ('recordings','independent_checks','references','code_version'):dump(out/(name+'.json'),[])
        for name in ('METHODS.md','RUN.ps1'):(out/name).write_text('synthetic',encoding='utf-8')
        write_report(out,rows,result,[])
        record=load(out/'report_acceptance.json')
        assert record['figure_pairs']==24
        assert len(load(out/'figure_manifest.json'))==24
        dump(a.output/'SMOKE.json',record)
    print('SYNTHETIC_24_PNG_SVG_PAIRS_HTML_LINKS_AND_GLYPHS_PASS')


if __name__=='__main__':main()
