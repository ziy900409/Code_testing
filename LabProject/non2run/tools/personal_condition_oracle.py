"""Independent enumeration/statistics oracle. Does not import production aggregation."""
from collections import Counter
import math
from pathlib import PureWindowsPath
import statistics


def canonical(v):
    try:
        z=float(v)
        return int(z) if math.isfinite(z) and z>0 and z==int(z) else None
    except (ValueError,TypeError,OverflowError):return None


def number(v):
    return type(v) in (float,int) and math.isfinite(v)


def source_validity(rows, jobs):
    def identity(r):return r['subject'],r['task'],r['condition'],canonical(r.get('capture_trial'))
    def location(r):return str(PureWindowsPath(r.get('path',''))).lower(),tuple(r.get('raw_indices',[]))
    def score(r):
        e=r.get('score_source') or {}
        return e.get('workbook'),e.get('sheet'),e.get('excel_row')
    counters=[Counter(fn(r) for r in rows) for fn in (identity,lambda r:r['job_id'],location,score)]
    flags=[]
    for r in rows:
        ok=True
        for fn,c in zip((identity,lambda r:r['job_id'],location,score),counters):
            v=fn(r)
            if fn is score and None in v:continue
            if c[v]!=1:ok=False
        candidates=[j for j in jobs if j['job_id']==r['job_id']]
        if len(candidates)!=1:
            flags.append(False);continue
        j=candidates[0];e=j.get('score_evidence')
        for k in ('subject','system','task','condition','path','sha256','fs','source_unit',
                  'length_to_mm','raw_indices','start_1based','analysis_seconds'):
            ok=ok and r.get(k)==j.get(k)
        ok=ok and canonical(r.get('capture_trial')) is not None
        ok=ok and canonical(r.get('capture_trial'))==canonical(j.get('capture_trial'))
        ok=ok and r.get('trial')==r.get('job_id')
        if not e:ok=False
        else:
            ok=ok and identity(r)==identity(e) and r.get('system')==e.get('system')
            ok=ok and r.get('score_source')==e.get('score_source') and r.get('Score')==e.get('Score')
            ok=ok and r.get('score_grain')=='recording_trial'
            ok=ok and canonical(r.get('score_trial'))==canonical(e.get('score_trial'))
        flags.append(bool(ok))
    return flags


def verify(rows, jobs, expected, result):
    flags=source_validity(rows,jobs)
    checks=[]
    def close(a,b):
        if a is None or b is None:assert a is b
        else:assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9),(a,b)
    for task in ('LargeFlick','SmallFlick','SmallTrack','GridShot'):
        for metric in ('heading_area','mr_angle_sd'):
            for other in ('I','DA','HS'):
                check=dict(task=task,metric=metric,comparator=other,passed=False,error=False)
                try:
                    def part(items):return [v for v in items if (v['task'],v['metric'],v['comparator'])==(task,metric,other)]
                    wanted={}
                    for i,r in enumerate(rows):
                        if r['task']!=task or r['condition'] not in ('B',other):continue
                        valid=(flags[i] and number(r.get('Score')) and number(r.get(metric)) and r[metric]>=0
                               and r.get(metric+'_status')==('VALID' if metric=='heading_area' else 'REUSED_VERIFIED_SUMMARY'))
                        audit=[v for v in part(result['audit']) if v['row_id']==i]
                        assert len(audit)==1 and audit[0]['included']==valid
                        if valid:wanted.setdefault((r['subject'],r['condition']),[]).append(i)
                    candidates=sorted({r['subject'] for r in rows if r['task']==task and r['condition'] in ('B',other)})
                    got_cells=part(result['cells']); got_points=part(result['points'])
                    assert len(got_cells)==2*len(candidates)
                    predicted=[]
                    for s in candidates:
                        summaries={}
                        for c in ('B',other):
                            ids=wanted.get((s,c),[])
                            actual=[v for v in got_cells if v['subject']==s and v['condition']==c]
                            assert len(actual)==1
                            actual=actual[0]
                            assert actual['row_ids']==ids and actual['n']==len(ids)
                            assert actual['complete']==(len(ids)==expected[task])
                            for name,column in (('motion',metric),('Score','Score')):
                                values=[rows[i][column] for i in ids]
                                mean=statistics.mean(values) if values else None
                                sd=statistics.stdev(values) if len(values)>1 else None
                                close(actual['mean_'+name],mean);close(actual['sd_'+name],sd)
                            summaries[c]=actual
                        b,c=summaries['B'],summaries[other]
                        if b['n'] and c['n']:
                            p=[v for v in got_points if v['subject']==s];assert len(p)==1;p=p[0]
                            close(p['delta_motion'],b['mean_motion']-c['mean_motion'])
                            close(p['delta_Score'],b['mean_Score']-c['mean_Score'])
                            assert p['n_B']==b['n'] and p['n_C']==c['n']
                            assert p['B_rows']==b['row_ids'] and p['C_rows']==c['row_ids']
                            assert p['complete']==(b['n']==c['n']==expected[task])
                            predicted.append(p)
                    assert len(got_points)==len(predicted)
                    for selection in ('available','complete'):
                        pp=[p for p in predicted if selection=='available' or p['complete']]
                        ss=[v for v in part(result['summaries']) if v['selection']==selection];assert len(ss)==1;ss=ss[0]
                        people=[p['subject'] for p in pp]
                        assert ss['subjects']==people and ss['n']==len(people)
                        for column in ('delta_motion','delta_Score'):
                            values=[p[column] for p in pp]
                            close(ss['mean_'+column],statistics.mean(values) if values else None)
                            close(ss['sd_'+column],statistics.stdev(values) if len(values)>1 else None)
                        names=('motion_up_Score_up','motion_up_Score_down','motion_down_Score_up','motion_down_Score_down')
                        for (sx,sy),name in zip(((1,1),(1,-1),(-1,1),(-1,-1)),names):
                            assert ss[name]==sum(sx*p['delta_motion']>0 and sy*p['delta_Score']>0 for p in pp)
                        assert ss['on_axis']==sum(p['delta_motion']==0 or p['delta_Score']==0 for p in pp)
                        fs=[v for v in part(result['figure_sets']) if v['selection']==selection];assert len(fs)==1;fs=fs[0]
                        assert fs['subjects']==people and fs['n']==len(people)
                        assert fs['row_ids']==[i for p in pp for i in p['B_rows']+p['C_rows']]
                    check.update(passed=True,people=len(predicted),audited_recordings=sum(r['task']==task and r['condition'] in ('B',other) for r in rows))
                except AssertionError as e:check['failure']=str(e)
                except Exception as e:check.update(error=True,failure=type(e).__name__)
                checks.append(check)
    return checks


def verify_cells(root, manifest):
    import openpyxl
    from reproduction_io import source
    raw=openpyxl.load_workbook(source(root,'All_Score.xlsx'),read_only=True,data_only=False)
    cached=openpyxl.load_workbook(source(root,'All_Score.xlsx'),read_only=True,data_only=True)
    try:
        count=0
        sheets={}
        for sheet in {r['sheet'] for r in manifest['score_cells']}:
            sheets[sheet]=({c.coordinate:(c.value,c.data_type) for row in raw[sheet].iter_rows() for c in row if hasattr(c,'coordinate')},
                           {c.coordinate:c.value for row in cached[sheet].iter_rows() for c in row if hasattr(c,'coordinate')})
        for row in manifest['score_cells']:
            for e in row['cells'].values():
                a,b=sheets[row['sheet']]
                value,kind=a.get(e['cell'],(None,'n'))
                assert (value,kind,b.get(e['cell']))==(e['value'],e['type'],e['cache'])
                count+=1
        return dict(check='Original cells/types/caches/locations independently reread',passed=True,error=False,cells=count)
    finally:raw.close();cached.close()
