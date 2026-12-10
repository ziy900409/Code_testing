"""Pure same-recording segmentation diagnostics; no physical truth or Score claims."""
import itertools
import numbers

import numpy as np


def _number(value, name, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError('INVALID_'+name)
    value = float(value)
    if not np.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError('INVALID_'+name)
    return value


def _axis(fs, offset):
    fs = _number(fs, 'FS', positive=True)
    if isinstance(offset, (bool, np.bool_)) or not isinstance(offset, numbers.Integral) or offset < 0:
        raise ValueError('INVALID_OFFSET')
    return fs, int(offset)


def _speed(values):
    try:
        if np.asarray(values).dtype.kind == 'c':
            raise ValueError('INVALID_SPEED')
        a = np.asarray(values, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError('INVALID_SPEED') from exc
    if a.ndim != 1 or len(a) == 0 or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('INVALID_SPEED')
    return a


def _mask(values):
    a = np.asarray(values)
    if a.ndim == 1 and len(a) > 0 and a.dtype.kind == 'b':
        return a
    if (a.ndim != 1 or len(a) == 0 or a.dtype.kind not in 'biuf'
            or not np.isfinite(a).all() or not np.isin(a, [0, 1]).all()):
        raise ValueError('INVALID_MASK')
    return a.astype(bool, copy=False)


def _paired(a, b, fs, offset):
    fs, offset = _axis(fs, offset)
    a, b = _mask(a), _mask(b)
    if len(a) != len(b):
        raise ValueError('MASK_AXIS_MISMATCH')
    return a, b, fs, offset


def _runs(mask):
    edges = np.r_[0, np.flatnonzero(mask[1:] != mask[:-1])+1, len(mask)]
    return [(int(a), int(b), bool(mask[a])) for a, b in zip(edges[:-1], edges[1:])]


def _summary(speed, mask, fs, offset, stage, include_segments=True):
    n = len(speed)
    moving = int(np.count_nonzero(mask))
    segments = [dict(state='moving' if state else 'low_speed',
        raw_interval=[offset+a, offset+b], time_interval_s=[(offset+a)/fs, (offset+b)/fs],
        duration_s=(b-a)/fs, censored=a == 0 or b == n) for a,b,state in _runs(mask)] if include_segments else None
    return dict(stage=stage, low_speed_fraction=float((n-moving)/n),
        moving_speed_median=float(np.median(speed[mask])) if moving else None,
        low_speed_fraction_status='COMPUTED_PROVISIONAL',
        moving_speed_median_status='COMPUTED_PROVISIONAL' if moving else 'NOT_ESTIMABLE_NO_MOVING_INTERVALS',
        exposure_s=n/fs, moving_intervals=moving, low_speed_intervals=n-moving,
        segments=segments)


def stage_masks(speed, fs, threshold, minimum=.1, gap=.05, offset=0, *, include_segments=True):
    """Return raw/closed/final masks, original-metric summaries and edit provenance.

    Inputs are speed intervals (not position samples). The two passes each inspect
    their own pre-pass run list. Equality at threshold is low; equality at time
    limits is retained. The returned arrays are new and inputs are never edited.
    """
    fs, offset = _axis(fs, offset)
    s = _speed(speed)
    threshold = _number(threshold, 'THRESHOLD')
    minimum, gap = _number(minimum, 'MINIMUM'), _number(gap, 'GAP')
    raw = s > threshold
    after_gap = raw.copy()
    for a,b,state in _runs(raw):
        if not state and a > 0 and b < len(s) and (b-a)/fs < gap-1e-12:
            after_gap[a:b] = True
    final = after_gap.copy()
    for a,b,state in _runs(after_gap):
        if state and (b-a)/fs < minimum-1e-12:
            final[a:b] = False
    added = after_gap & ~raw
    removed = after_gap & ~final
    masks = dict(raw=raw, after_gap=after_gap, final=final)
    stages = [_summary(s, masks[key], fs, offset, stage, include_segments) for key,stage in
              [('raw','RAW_THRESHOLD'),('after_gap','AFTER_GAP_MERGE'),('final','FINAL_AFTER_MINIMUM')]]
    counts = dict(added_by_gap=int(added.sum()), removed_after_minimum=int(removed.sum()),
        added_then_removed=int((added & removed).sum()),
        net_low_count_delta=int(np.count_nonzero(~final)-np.count_nonzero(~raw)))
    return dict(masks=masks, change_masks=dict(added_by_gap=added, removed_after_minimum=removed,
        added_then_removed=added & removed), stages=stages, counts=counts,
        fs=fs, offset=offset, interval_count=len(s), raw_interval=[offset, offset+len(s)],
        threshold_mm_s=threshold, minimum_move_s=minimum, merge_low_gap_s=gap,
        method_status='PROVISIONAL')


def compare_masks(a, b, fs, offset=0):
    """Compare hypotheses on the identical interval axis; neither side is truth."""
    a,b,fs,offset = _paired(a,b,fs,offset)
    n = len(a)
    disagreement = int(np.count_nonzero(a != b))
    states = {}
    for name,state in [('moving',True),('low_speed',False)]:
        sa, sb = a == state, b == state
        intersection = int(np.count_nonzero(sa & sb))
        union = int(np.count_nonzero(sa | sb))
        states[name] = dict(a_intervals=int(sa.sum()), b_intervals=int(sb.sum()),
            intersection_intervals=intersection, union_intervals=union,
            intersection_s=intersection/fs, union_s=union/fs,
            jaccard=None if union == 0 else intersection/union,
            status='ABSENT_IN_BOTH' if union == 0 else 'COMPUTED')
    degeneracy = {key:('ALL_MOVING' if mask.all() else 'ALL_LOW_SPEED' if not mask.any() else 'MIXED')
                  for key,mask in [('a',a),('b',b)]}
    low_a, low_b = int(np.count_nonzero(~a))/n, int(np.count_nonzero(~b))/n
    return dict(interval_count=n, raw_interval=[offset,offset+n], exposure_s=n/fs,
        disagreement_intervals=disagreement, disagreement_s=disagreement/fs,
        disagreement_fraction=disagreement/n, states=states, degeneracy=degeneracy,
        low_speed_fraction_a=low_a, low_speed_fraction_b=low_b,
        low_speed_fraction_delta=low_b-low_a, comparison_direction='B_MINUS_A',
        comparison_kind='WITHIN_RECORDING_SETTING_DIFFERENCE_NOT_ACCURACY')


def segment_overlap_graph(a, b, fs, offset=0):
    """All positive-overlap edges within state, and connected components.

    Split/merge/complex components retain every node and edge. Boundary deltas
    exist only for a component containing exactly one A and one B segment.
    """
    a,b,fs,offset = _paired(a,b,fs,offset)
    n = len(a)
    counts = {key:0 for key in ('ONE_TO_ONE','SPLIT_IN_B','MERGED_IN_B',
        'COMPLEX_REPARTITION','ONLY_A','ONLY_B')}
    components = []
    for name,state in [('moving',True),('low_speed',False)]:
        aa = [(s,e) for s,e,v in _runs(a) if v == state]
        bb = [(s,e) for s,e,v in _runs(b) if v == state]
        neighbors = {('a',i):set() for i in range(len(aa))}
        neighbors.update({('b',j):set() for j in range(len(bb))})
        edges = []
        edges_by_a = {i:[] for i in range(len(aa))}
        i = j = 0
        while i < len(aa) and j < len(bb):
            left, right = max(aa[i][0],bb[j][0]), min(aa[i][1],bb[j][1])
            if right > left:
                edges.append(dict(a_index=i, b_index=j, raw_interval=[offset+left,offset+right],
                    overlap_intervals=right-left, overlap_s=(right-left)/fs))
                edges_by_a[i].append(edges[-1])
                neighbors['a',i].add(('b',j));neighbors['b',j].add(('a',i))
            if aa[i][1] <= bb[j][1]:
                i += 1
            else:
                j += 1
        unseen = set(neighbors)
        component_index = 0
        for seed in sorted(neighbors):
            if seed not in unseen:
                continue
            todo = [seed];found = set()
            while todo:
                node = todo.pop()
                if node in found:
                    continue
                found.add(node);todo.extend(sorted(neighbors[node]-found))
            unseen.difference_update(found)
            ai = sorted(i for side,i in found if side == 'a')
            bi = sorted(i for side,i in found if side == 'b')
            na, nb = len(ai), len(bi)
            typ = ('ONLY_B' if na == 0 else 'ONLY_A' if nb == 0 else 'ONE_TO_ONE' if na == nb == 1
                else 'SPLIT_IN_B' if na == 1 else 'MERGED_IN_B' if nb == 1 else 'COMPLEX_REPARTITION')
            counts[typ] += 1
            component_edges = [edge for k in ai for edge in edges_by_a[k]]
            def records(ranges, indices, side):
                return [dict(index=k, id=f'{side}_{name}_{k}', raw_interval=[offset+ranges[k][0],offset+ranges[k][1]],
                    duration_s=(ranges[k][1]-ranges[k][0])/fs,
                    censored_start=ranges[k][0] == 0, censored_end=ranges[k][1] == n) for k in indices]
            ar, br = records(aa,ai,'a'),records(bb,bi,'b')
            censored_start = any(x['censored_start'] for x in ar+br)
            censored_end = any(x['censored_end'] for x in ar+br)
            start_delta = end_delta = duration_delta = None
            if na == nb == 1:
                a0,a1 = aa[ai[0]];b0,b1 = bb[bi[0]]
                start_delta = None if censored_start else (b0-a0)/fs
                end_delta = None if censored_end else (b1-a1)/fs
                duration_delta = ((b1-b0)-(a1-a0))/fs
            components.append(dict(component_id=f'{name}_{component_index}', state=name, type=typ,
                a_segments=ar, b_segments=br, edges=component_edges,
                start_delta_s=start_delta, end_delta_s=end_delta, duration_delta_s=duration_delta,
                censored_start=censored_start, censored_end=censored_end,
                duration_delta_kind='OBSERVED_WITHIN_WINDOW',
                boundary_status=('NOT_ESTIMABLE_NON_ONE_TO_ONE' if na != 1 or nb != 1 else
                    'PARTIALLY_CENSORED' if censored_start or censored_end else 'COMPUTED_UNCENSORED')))
            component_index += 1
    return dict(components=components, counts=counts, interval_count=n, raw_interval=[offset,offset+n],
        exposure_s=n/fs, comparison_direction='B_MINUS_A',
        matching_policy='ALL_POSITIVE_OVERLAP_GRAPH_NO_FORCED_EVENT_PAIRING')


def rule_grid(speed, fs, thresholds, minima, gaps, baseline_minimum=.1, baseline_gap=.05, offset=0):
    """Full fixed rule grid; compare alternatives only to the baseline at each T."""
    fs, offset = _axis(fs, offset)
    s = _speed(speed)
    axes = []
    for values,name in [(thresholds,'THRESHOLD'),(minima,'MINIMUM'),(gaps,'GAP')]:
        values = [_number(x,name) for x in values]
        if not values or len(set(values)) != len(values):
            raise ValueError('EMPTY_OR_DUPLICATED_GRID_AXIS')
        axes.append(values)
    thresholds,minima,gaps = axes
    baseline_minimum = _number(baseline_minimum,'MINIMUM')
    baseline_gap = _number(baseline_gap,'GAP')
    if baseline_minimum not in minima or baseline_gap not in gaps:
        raise ValueError('BASELINE_ABSENT_FROM_GRID')
    summaries, comparisons = [], []
    for threshold in thresholds:
        base = stage_masks(s,fs,threshold,baseline_minimum,baseline_gap,offset,include_segments=False)
        base_summary = base['stages'][-1]
        for minimum,gap in itertools.product(minima,gaps):
            is_baseline = minimum == baseline_minimum and gap == baseline_gap
            result = base if is_baseline else stage_masks(s,fs,threshold,minimum,gap,offset,include_segments=False)
            summary = {k:v for k,v in result['stages'][-1].items() if k != 'segments'}
            params = dict(threshold_mm_s=threshold, minimum_move_s=minimum, merge_low_gap_s=gap)
            summaries.append(dict(params, **summary, is_baseline=is_baseline))
            if not is_baseline:
                comparison = compare_masks(base['masks']['final'],result['masks']['final'],fs,offset)
                median_a,median_b = base_summary['moving_speed_median'],summary['moving_speed_median']
                comparisons.append(dict(params, **comparison,
                    baseline_minimum_move_s=baseline_minimum, baseline_merge_low_gap_s=baseline_gap,
                    low_speed_fraction_difference=summary['low_speed_fraction']-base_summary['low_speed_fraction'],
                    moving_speed_median_difference=median_b-median_a if median_a is not None and median_b is not None else None))
    return dict(summaries=summaries, comparisons=comparisons,
        summary_count=len(summaries), comparison_count=len(comparisons),
        baseline_minimum_move_s=baseline_minimum, baseline_merge_low_gap_s=baseline_gap,
        method_status='PROVISIONAL', grid_status='FIXED_DIAGNOSTIC_HYPOTHESES_NOT_THRESHOLD_SELECTION')
