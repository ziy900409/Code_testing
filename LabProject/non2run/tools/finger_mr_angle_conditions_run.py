"""Angle-only I/B/HS/DA comparison of the sealed M–R trial angles, without Score pairing.

Reads one sealed finger_mr_score analysis stage, keeps every angle-success trial
(including subjects whose Score cells are missing), averages trials with equal
weight per subject x condition, and reruns the unchanged secondary_conditions
statistics.  Writes only a NEW archive stage; the upstream stage stays read-only.

Built-in checks:
  * regression: the upstream Score-paired subject set must reproduce the
    upstream condition_statistics.json exactly (same function, same inputs);
  * independent: hand-written numpy RM-ANOVA sums of squares and paired t-tests.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from finger_angle_statistics import CONDITIONS, secondary_conditions
from finger_mr_score_run import reference, save
from reproduction_io import ReproductionError, load, new_archive, provenance, seal

TOL = dict(rtol=1e-9, atol=1e-10)


def angle_table(metrics):
    frame = pd.DataFrame([dict(subject=m['subject'], system=m['system'], condition=m['condition'],
                               trial=m['trial'], mean_angle=m['mean_angle'], sd_angle=m['sd_angle'])
                          for m in metrics])
    if frame.trial.duplicated().any():
        raise ReproductionError('DUPLICATE_TRIAL')
    if not np.isfinite(frame[['mean_angle', 'sd_angle']].to_numpy(dtype=float)).all():
        raise ReproductionError('NONFINITE_ANGLE')
    rows, audit = [], []
    for subject, g in frame.groupby('subject', sort=True):
        counts = {c: int((g.condition == c).sum()) for c in CONDITIONS}
        complete = all(counts[c] >= 1 for c in CONDITIONS) and set(g.condition) == set(CONDITIONS)
        audit.append(dict(subject=subject, system=g.system.iloc[0], trials_per_condition=counts,
                          status='INCLUDED' if complete else 'EXCLUDED_INCOMPLETE_CONDITIONS'))
        if not complete:
            continue
        for c in CONDITIONS:
            gc_ = g[g.condition == c]
            rows.append(dict(subject=subject, system=g.system.iloc[0], condition=c, n_trials=len(gc_),
                             trials=sorted(gc_.trial), mean_angle=float(gc_.mean_angle.mean()),
                             sd_angle=float(gc_.sd_angle.mean())))
    return rows, audit


def independent(table):
    frame = pd.DataFrame(table)
    m = frame.pivot(index='subject', columns='condition', values='mean_angle').loc[:, list(CONDITIONS)].to_numpy(float)
    n, k = m.shape
    grand = m.mean()
    ss_cond = n * ((m.mean(0) - grand) ** 2).sum()
    ss_subj = k * ((m.mean(1) - grand) ** 2).sum()
    ss_total = ((m - grand) ** 2).sum()
    ss_err = ss_total - ss_cond - ss_subj
    df1, df2 = k - 1, (k - 1) * (n - 1)
    f = (ss_cond / df1) / (ss_err / df2)
    p = float(stats.f.sf(f, df1, df2))
    ng2 = ss_cond / (ss_cond + ss_subj + ss_err)
    pairs = []
    for a, b in combinations(range(k), 2):
        d = m[:, a] - m[:, b]
        se = d.std(ddof=1) / np.sqrt(n)
        t = d.mean() / se
        pairs.append(dict(A=CONDITIONS[a], B=CONDITIONS[b], difference=float(d.mean()), t=float(t),
                          p=float(2 * stats.t.sf(abs(t), n - 1))))
    return dict(n=n, SS_condition=float(ss_cond), SS_error=float(ss_err), F=float(f), p_unc=p,
                ng2=float(ng2), contrasts=pairs)


def compare_statistics(a, b):
    ta, tb = a['anova']['table'][0], b['anova']['table'][0]
    ok = a['subjects'] == b['subjects'] and a['anova']['selected_p'] == b['anova']['selected_p']
    for key in ('SS', 'F', 'p-unc', 'ng2'):
        ok &= bool(np.isclose(ta[key], tb[key], **TOL))
    for x, y in zip(a['contrasts'], b['contrasts'], strict=True):
        ok &= (x['A'], x['B']) == (y['A'], y['B'])
        for key in ('difference', 't', 'p', 'p_bonf'):
            ok &= bool(np.isclose(x[key], y[key], **TOL))
    return bool(ok)


def check_independent(stat, ind):
    row = stat['anova']['table'][0]
    ok = bool(np.isclose(row['SS'], ind['SS_condition'], **TOL) and np.isclose(row['F'], ind['F'], **TOL)
              and np.isclose(row['p-unc'], ind['p_unc'], **TOL) and np.isclose(row['ng2'], ind['ng2'], **TOL)
              and np.isclose(stat['anova']['table'][1]['SS'], ind['SS_error'], **TOL))
    for x, y in zip(stat['contrasts'], ind['contrasts'], strict=True):
        ok &= (x['A'], x['B']) == (y['A'], y['B'])
        for key in ('difference', 't', 'p'):
            ok &= bool(np.isclose(x[key], y[key], **TOL))
    return bool(ok)


def run(root, analysis, out, expected_seal):
    root = Path(root).absolute(); analysis = Path(analysis).absolute()
    upstream = reference(root, analysis, expected_seal)
    if load(analysis / 'failures.json'):
        raise ReproductionError('UPSTREAM_ANGLE_FAILURES_PRESENT')
    metrics = load(analysis / 'trial_metrics.json')
    upstream_stats = load(analysis / 'condition_statistics.json')
    out = new_archive(root, out)

    table, audit = angle_table(metrics)
    stat = secondary_conditions(table)

    # Regression: same function on the upstream Score-paired subjects reproduces the archive.
    paired = set(upstream_stats['subjects'])
    regression = compare_statistics(secondary_conditions([r for r in table if r['subject'] in paired]), upstream_stats)
    ind = independent(table)
    independent_ok = check_independent(stat, ind)
    if not (regression and independent_ok):
        save(out / 'checks.json', dict(regression_reproduces_upstream=regression, independent_match=independent_ok))
        raise ReproductionError('ANGLE_ONLY_CHECK_FAILED')

    frame = pd.DataFrame(table)
    summary = [dict(condition=c, n_subjects=int((frame.condition == c).sum()),
                    mean=float(frame[frame.condition == c].mean_angle.mean()),
                    sd_between=float(frame[frame.condition == c].mean_angle.std(ddof=1))) for c in CONDITIONS]
    save(out / 'subject_condition.json', table)
    frame.drop(columns='trials').to_csv(out / 'subject_condition.csv', encoding='utf-8-sig', index=False)
    save(out / 'subject_audit.json', audit)
    save(out / 'condition_statistics.json', stat)
    save(out / 'condition_summary.json', summary)
    save(out / 'independent_statistics.json', ind)
    save(out / 'checks.json', dict(regression_reproduces_upstream=True, regression_subjects=sorted(paired),
                                   independent_match=True, tolerance=TOL))
    save(out / 'run.json', dict(
        purpose='Angle-only I/B/HS/DA comparison of M-R mean angle; Score pairing NOT required.',
        definition='M-R', upstream=upstream, endpoint='per-trial 20 s time-mean angle (deg); equal-weight trial mean per subject x condition',
        statistics='unchanged finger_angle_statistics.secondary_conditions (pingouin rm_anova correction=auto, ng2; paired t, Bonferroni x6, simultaneous t CI)',
        included_subjects=stat['subjects'], n_trials=len(metrics),
        differs_from_upstream='Adds subjects whose angles are valid but Score cells are missing; angles are not recomputed.',
        limitations=['Mixed Vicon (100 Hz) and Cortex (200 Hz) systems', 'M-R 3D segment angle is not a pure abduction angle',
                     'Reanalysis of data already viewed; exploratory'],
        provenance=provenance(), method_judge='PROVISIONAL_NOT_PROMOTED', causal_claim=False))
    digest = seal(out)
    print('ANGLE_ONLY_CONDITIONS_SEALED', digest)
    return stat, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True); p.add_argument('--analysis', required=True)
    p.add_argument('--seal', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(argv)
    stat, summary = run(a.root, a.analysis, a.output, a.seal)
    print(json.dumps(dict(summary=summary, anova=stat['anova']['table'][0],
                          contrasts=[{k: c[k] for k in ('A', 'B', 'difference', 'p', 'p_bonf', 'simultaneous_ci')}
                                     for c in stat['contrasts']]), indent=1))


if __name__ == '__main__':
    main()
