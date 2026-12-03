"""Endpoint-specific, synthetic-testable operations; no study paths or values."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy import stats
from angle_emg_score import prepare_model, fit_within, unique_join, KEY

ENDPOINTS = ('accuracy', 'hittcount')


def endpoint_subset(frame, endpoint, with_emg=False):
    required = ['angle', endpoint] + (['emg'] if with_emg else [])
    reasons = []
    f = frame.copy().replace([np.inf, -np.inf], np.nan)
    valid = f[required].notna().all(axis=1)
    counts = f.loc[valid].groupby('subject').size()
    enough = set(counts[counts >= 2].index)
    for i, row in f.iterrows():
        why = ['MISSING_OR_INVALID_'+c.upper() for c in required if pd.isna(row[c])]
        if not why and row.subject not in enough:
            why = ['FEWER_THAN_TWO_ENDPOINT_SPECIFIC_OBSERVATIONS']
        if why:
            reasons.append(dict(subject=row.subject, trial=row.trial, task=row.task,
                                endpoint=endpoint, muscle=row.get('muscle', 'ALL'),
                                analysis='C' if with_emg else 'A', reasons='|'.join(why)))
    return f[valid & f.subject.isin(enough)].copy(), reasons


def endpoint_fit(frame, endpoint, predictors, family):
    f = prepare_model(frame, endpoint, predictors)
    within_y = f[endpoint] - f.groupby('subject')[endpoint].transform('mean')
    if len(f) and np.linalg.norm(within_y.to_numpy()) <= 1e-10:
        return dict(status='NOT_ESTIMABLE', reason='NO_WITHIN_PERSON_ENDPOINT_VARIATION',
                    n_subjects=int(f.subject.nunique()), n_observations=len(f),
                    outcome=endpoint, predictors=predictors, family=family), pd.DataFrame()
    model, diagnostic = fit_within(f, endpoint, predictors, family)
    model['estimand'] = 'Within-person original-numeric-scale linear projection; not probability or rate'
    if model['status'] == 'EXPLORATORY_CR1_T':
        model['fitted_outside_observed_outcome_range'] = int(((diagnostic.fitted < f[endpoint].min()) |
                                                           (diagnostic.fitted > f[endpoint].max())).sum())
    return model, diagnostic


def scale_effect(coefficient, analysis, accuracy_scale=None):
    """Never infer percent scaling, better direction, counts, or scoring time."""
    factor = 5. if analysis == 'A' else math.log2(1.1)
    converted = {k: coefficient[k]*factor for k in
                 ('estimate', 'ci_low', 'ci_high', 'simultaneous_ci_low', 'simultaneous_ci_high')}
    if accuracy_scale == 'fraction_confirmed':
        converted = {k: v*100 for k, v in converted.items()}
    return dict(scaled_estimate=converted['estimate'], scaled_ci_low=converted['ci_low'],
                scaled_ci_high=converted['ci_high'],
                scaled_simultaneous_ci_low=converted['simultaneous_ci_low'],
                scaled_simultaneous_ci_high=converted['simultaneous_ci_high'],
                scale_factor=factor*(100 if accuracy_scale == 'fraction_confirmed' else 1),
                effect_step='每增加5度' if analysis == 'A' else 'RMS每增加10%')


def attach_endpoints(base, channels, cells):
    """Reuse verified row identities, but require exact independent workbook evidence."""
    index = {}
    for row in cells:
        k = (row['sheet'], row['excel_row'])
        if k in index: raise ValueError('DUPLICATE_WORKSHEET_ROW')
        index[k] = row
    b = []
    from asymmetry_exploration import numeric_cell
    for row in base:
        evidence = row.get('score_source')
        item = dict(row)
        fresh = index.get((evidence['sheet'], evidence['excel_row'])) if evidence else None
        if evidence and fresh != {k: evidence[k] for k in ('sheet', 'excel_row', 'cells')}:
            raise ValueError('SCORE_SOURCE_CELL_EVIDENCE_CONFLICT')
        for endpoint in ENDPOINTS:
            cell = fresh['cells'].get(endpoint) if fresh else None
            item[endpoint] = numeric_cell(cell)
            item[endpoint+'_source'] = dict(evidence=cell, worksheet=fresh['sheet'],
                excel_row=fresh['excel_row']) if fresh else None
        b.append(item)
    # Channels are repeated only by the prespecified muscle, so join per muscle.
    c, audits = [], []
    for muscle in sorted({r['muscle'] for r in channels}):
        group = [r for r in channels if r['muscle'] == muscle]
        pairs, checks = unique_join(group, b, KEY+('trial',))
        if len(pairs) != len(group): raise ValueError('ENDPOINT_ATTACHMENT_NOT_ONE_TO_ONE')
        audits.extend(dict(r, muscle=muscle) for r in checks)
        for old, new in pairs:
            if old['score_source'] != new['score_source'] or old['motion_sha256'] != new['motion_sha256']:
                raise ValueError('CHANNEL_RECORDING_LINEAGE_CONFLICT')
            c.append(dict(old, **{k: new[k] for e in ENDPOINTS for k in (e, e+'_source')}))
    if len(c) != len(channels): raise ValueError('ENDPOINT_ATTACHMENT_EXPANSION')
    return pd.DataFrame(b), pd.DataFrame(c), audits


def within_rank(frame, endpoint):
    f = frame.copy()
    f[endpoint] = f.groupby('subject')[endpoint].rank(method='average')
    return f
