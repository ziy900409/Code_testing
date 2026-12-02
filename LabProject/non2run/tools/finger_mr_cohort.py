"""Complete cohort accounting, including people with no usable scores at all."""
from collections import Counter,defaultdict
import math
from finger_angle_statistics import aggregate_pairs,CONDITIONS
from reproduction_io import ReproductionError


def cohort_sets(metrics,selected):
    expected={r['trial']:r for r in selected}
    if len(expected)!=len(selected) or not selected:
        raise ReproductionError('DUPLICATE_OR_EMPTY_SELECTED_SET')
    ids=[r['trial'] for r in metrics]
    if len(set(ids))!=len(ids) or set(ids)-set(expected):
        raise ReproductionError('DUPLICATE_OR_UNSELECTED_METRIC')
    for r in metrics:
        e=expected[r['trial']]
        if (r['subject'],r['condition'],r['Score'],r['score_status'])!=(e['subject'],e['condition'],e['Score'],e['score_status']):
            raise ReproductionError('ANGLE_SCORE_LINEAGE_MISMATCH')
    valid=[r for r in metrics if r['score_status']=='VALID']
    cells=aggregate_pairs(valid,[r['trial'] for r in valid]) if valid else []
    present=defaultdict(set)
    for r in cells:present[r['subject']].add(r['condition'])
    people=sorted({r['subject'] for r in selected})
    included={s for s in people if present[s]==set(CONDITIONS)}
    excluded=[];audit=[]
    for s in people:
        chosen=[r for r in selected if r['subject']==s]
        missing=[c for c in CONDITIONS if c not in present[s]]
        reasons=[]
        if all(r['score_status']!='VALID' for r in chosen):reasons.append('ALL_SCORES_MISSING_OR_INVALID')
        if missing:reasons.append('MISSING_VALID_PAIRED_CONDITION')
        item=dict(subject=s,status='INCLUDED' if s in included else 'EXCLUDED',reasons=reasons,
                  missing_conditions=missing,selected_trials=[r['trial'] for r in chosen],
                  paired_trials=[r['trial'] for r in valid if r['subject']==s])
        audit.append(item)
        if s not in included:excluded.append(item)
    return dict(table=[r for r in cells if r['subject'] in included],all_available_cells=cells,
        included_subjects=sorted(included),included_trials=sorted(r['trial'] for r in valid if r['subject'] in included),
        excluded_subjects=excluded,subject_audit=audit,
        score_rejections=[dict(trial=r['trial'],subject=r['subject'],condition=r['condition'],reason='SCORE_MISSING_OR_INVALID')
                          for r in selected if r['score_status']!='VALID'])
