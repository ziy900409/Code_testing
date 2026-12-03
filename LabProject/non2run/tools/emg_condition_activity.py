"""Subject-weighted condition activity. No normalization or cross-person raw means."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from emg_cohort import MUSCLES, TASK_SECONDS

CONDITIONS = ('B', 'I', 'DA', 'HS')
CONTRASTS = ('I-B', 'DA-B', 'HS-B')
KEYS = ['subject', 'system', 'task', 'condition', 'muscle']
FAMILY = 96
VARIANTS = {'main': 'rms', 'historic_notch': 'historic_notch_rms',
            'trim_edges_halfsecond': 'edge_trim_rms', 'mean_rectified': 'mean_rectified',
            'complete_condition_trials': 'rms', 'exclude_possible_flatline': 'rms'}


def activity_cells(frame, variant='main'):
    """Keep every expected cell, including rejected trials and source provenance."""
    if frame.duplicated(['trial', 'muscle']).any():
        raise ValueError('DUPLICATE_TRIAL_CHANNEL')
    if variant not in VARIANTS:
        raise ValueError('UNKNOWN_VARIANT')
    value_col = VARIANTS[variant]
    rows = []
    for key, group in frame.groupby(KEYS, sort=True, dropna=False):
        row = dict(zip(KEYS, key))
        values = pd.to_numeric(group[value_col], errors='coerce')
        mask = (group.status == 'VALID_RAW_AMPLITUDE') & np.isfinite(values) & (values > 0)
        if variant == 'exclude_possible_flatline':
            mask &= ~group.possible_flatline.eq(True)
        good = group.loc[mask]
        expected = 1 if row['task'] == 'GridShot' else 3
        if len(group) != expected:
            raise ValueError('UNEXPECTED_TRIAL_INVENTORY')
        units = sorted(good.unit.dropna().unique())
        usable = len(good) > 0 and len(units) == 1
        if variant == 'complete_condition_trials' and len(good) != expected:
            usable = False
        reasons = sorted(set(group.loc[~mask, 'reason'].fillna('VARIANT_OR_SIGNAL_REJECTION').astype(str)))
        if not usable:
            reasons += ['NO_VALID_TRIAL' if not len(good) else 'INCOMPLETE_OR_MIXED_UNIT_CELL']
        row.update(variant=variant, expected_trials=expected, n_valid_trials=len(good),
                   n_rejected_trials=len(group)-len(good), unit=units[0] if len(units) == 1 else '',
                   activity=float(good[value_col].mean()) if usable else np.nan,
                   status='AVAILABLE_EXPLORATORY' if usable else 'UNAVAILABLE',
                   trial_ids='|'.join(sorted(good.trial.astype(str))),
                   all_trial_ids='|'.join(sorted(group.trial.astype(str))),
                   source_paths='|'.join(sorted(set(good.source_path.astype(str)))),
                   source_sha256='|'.join(sorted(set(good.source_sha256.astype(str)))),
                   exclusion_reasons='|'.join(reasons),
                   quality_status='RAW_SUPPORT_PASS_METHOD_PROVISIONAL' if usable else 'UNAVAILABLE',
                   synchronization_status='|'.join(sorted(set(group.synchronization_status.astype(str)))),
                   normalization_status='NO_CONFIRMED_PERCENT_MVC',
                   n_flatline_flags=int(good.possible_flatline.eq(True).sum()))
        row['activity_microvolt'] = row['activity'] * 1e6 if row['unit'] == 'V' else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def paired_values(cells):
    rows = []
    keys = ['subject', 'system', 'task', 'muscle']
    for key, group in cells.groupby(keys, sort=True):
        if group.condition.duplicated().any():
            raise ValueError('DUPLICATE_CONDITION_CELL')
        by = group.set_index('condition')
        for condition in CONDITIONS[1:]:
            row = dict(zip(keys, key), contrast=condition+'-B')
            reasons = []
            for label, name in [('B', 'B'), ('C', condition)]:
                if name not in by.index:
                    row.update({label+'_activity': np.nan, label+'_n_trials': 0, label+'_unit': ''})
                    reasons.append(label+'_MISSING_CONDITION')
                    continue
                x = by.loc[name]
                row.update({label+'_activity': x.activity, label+'_n_trials': x.n_valid_trials,
                            label+'_unit': x.unit, label+'_trials': x.trial_ids,
                            label+'_sources': x.source_paths, label+'_source_sha256': x.source_sha256,
                            label+'_exclusion_reasons': x.exclusion_reasons,
                            label+'_quality_status': x.quality_status,
                            label+'_synchronization_status': x.synchronization_status,
                            label+'_normalization_status': x.normalization_status})
                if x.status != 'AVAILABLE_EXPLORATORY':
                    reasons.append(label+'_UNAVAILABLE')
            b, c = row['B_activity'], row['C_activity']
            if not np.isfinite([b, c]).all() or b <= 0 or c <= 0:
                reasons.append('NONPOSITIVE_OR_NONFINITE_BASELINE_OR_CONDITION')
            if row['B_unit'] != row['C_unit']:
                reasons.append('INCOMPATIBLE_UNIT')
            ok = not reasons
            row.update(status='PAIRED_EXPLORATORY' if ok else 'UNPAIRED',
                       reasons='|'.join(reasons), unit=row['B_unit'],
                       raw_difference=c-b if ok else np.nan,
                       ratio=c/b if ok else np.nan,
                       log2_ratio=float(np.log2(c)-np.log2(b)) if ok else np.nan,
                       baseline_quality='NO_VALIDATED_NOISE_FLOOR',
                       primary_normalized_status='NOT_ESTIMABLE_NO_CONFIRMED_MVC')
            for label in ('B', 'C'):
                row[label+'_microvolt'] = row[label+'_activity']*1e6 if row[label+'_unit'] == 'V' else np.nan
            row['raw_difference_microvolt'] = row['raw_difference']*1e6 if row['unit'] == 'V' else np.nan
            row['direction'] = ('increase' if c > b else 'decrease' if c < b else 'exact_equal') if ok else 'unpaired'
            rows.append(row)
    return pd.DataFrame(rows)


def describe_ratios(values, directions=None):
    d = np.asarray(values, float)
    if d.ndim != 1 or not np.isfinite(d).all():
        raise ValueError('INVALID_SUBJECT_VECTOR')
    n = len(d)
    up = int(np.sum(d > 0)) if directions is None else list(directions).count('increase')
    down = int(np.sum(d < 0)) if directions is None else list(directions).count('decrease')
    equal = n-up-down
    result = dict(n=n, increased=up, decreased=down, exact_equal=equal,
                  direction_consistency=max(up, down)/n if n else np.nan,
                  mean_log2_ratio=float(d.mean()) if n else np.nan,
                  median_log2_ratio=float(np.median(d)) if n else np.nan,
                  q1_log2_ratio=float(np.quantile(d, .25)) if n else np.nan,
                  q3_log2_ratio=float(np.quantile(d, .75)) if n else np.nan,
                  min_log2_ratio=float(d.min()) if n else np.nan,
                  max_log2_ratio=float(d.max()) if n else np.nan,
                  ci_low=np.nan, ci_high=np.nan, p_sign=np.nan, p_sign_bonferroni=np.nan,
                  ci_status='INSUFFICIENT_N' if n < 3 else 'POINTWISE_T_EXPLORATORY')
    if n >= 3:
        half = stats.t.ppf(.975, n-1)*d.std(ddof=1)/np.sqrt(n)
        result.update(ci_low=float(d.mean()-half), ci_high=float(d.mean()+half))
    if up+down:
        p = float(stats.binomtest(up, up+down, p=.5, alternative='two-sided').pvalue)
        result.update(p_sign=p, p_sign_bonferroni=min(1., p*FAMILY))
    result['geometric_ratio'] = 2**result['mean_log2_ratio']
    result['ratio_ci_low'] = 2**result['ci_low']
    result['ratio_ci_high'] = 2**result['ci_high']
    result['ci_crosses_zero'] = result['ci_low'] <= 0 <= result['ci_high'] if n >= 3 else None
    return result


def summarize(pairs):
    rows = []
    for (task, muscle, contrast), group in pairs.groupby(['task', 'muscle', 'contrast'], sort=True):
        for system in ('All', 'Vicon', 'Cortex'):
            all_expected = group if system == 'All' else group[group.system == system]
            good = all_expected[all_expected.status == 'PAIRED_EXPLORATORY']
            if good.subject.duplicated().any():
                raise ValueError('SUBJECT_NOT_INDEPENDENT')
            row = dict(task=task, muscle=muscle, contrast=contrast, system=system,
                       expected_n=len(all_expected), missing_n=len(all_expected)-len(good),
                       subjects='|'.join(sorted(good.subject)), raw_activity_group_mean='NOT_COMPUTED_UNNORMALIZED')
            row.update(describe_ratios(good.log2_ratio, good.direction))
            rows.append(row)
    return pd.DataFrame(rows)


def leave_one_out(pairs):
    rows = []
    for (task, muscle, contrast), group in pairs[pairs.status == 'PAIRED_EXPLORATORY'].groupby(['task', 'muscle', 'contrast']):
        if len(group) < 3:
            continue
        main = group.log2_ratio.mean()
        for subject in sorted(group.subject):
            kept = group[group.subject != subject]
            mean = kept.log2_ratio.mean()
            rows.append(dict(task=task, muscle=muscle, contrast=contrast, omitted_subject=subject,
                             n=len(kept), mean_log2_ratio=mean, main_mean_log2_ratio=main,
                             change=mean-main, direction_reversed=bool(mean*main < 0)))
    return pd.DataFrame(rows)


def common_patterns(pairs):
    """Require the same people across all eight channels of one task/contrast."""
    subjects, groups = [], []
    good = pairs[pairs.status == 'PAIRED_EXPLORATORY']
    for (task, contrast), f in good.groupby(['task', 'contrast']):
        pivot = f.pivot(index=['subject', 'system'], columns='muscle', values='log2_ratio').reindex(columns=MUSCLES).dropna()
        for (person, system), row in pivot.iterrows():
            subjects.append(dict(subject=person, system=system, task=task, contrast=contrast,
                                 increased=int((row > 0).sum()), decreased=int((row < 0).sum()),
                                 exact_equal=int((row == 0).sum()), mixed_directions=bool((row > 0).any() and (row < 0).any())))
        for muscle in MUSCLES:
            row = dict(task=task, contrast=contrast, muscle=muscle, common_subjects='|'.join(pivot.index.get_level_values('subject')))
            row.update(describe_ratios(pivot[muscle]))
            # Pattern descriptions do not constitute a second testing family.
            row.pop('p_sign'); row.pop('p_sign_bonferroni')
            groups.append(row)
    return pd.DataFrame(subjects), pd.DataFrame(groups)


def redundancy(pairs, mean_pairs):
    good = pairs[pairs.status == 'PAIRED_EXPLORATORY']
    matrix_rows, metric_rows = [], []
    for task, f in good.groupby('task'):
        pivot = f.pivot(index=['subject', 'contrast'], columns='muscle', values='log2_ratio')
        for i, muscle in enumerate(MUSCLES):
            for other in MUSCLES[i+1:]:
                joint = pivot.reindex(columns=[muscle, other]).dropna()
                rho = stats.spearmanr(joint.iloc[:, 0], joint.iloc[:, 1]).statistic if len(joint) >= 3 and (joint.nunique() > 1).all() else np.nan
                matrix_rows.append(dict(task=task, muscle=muscle, other_muscle=other,
                                        n_pairs=len(joint), n_subjects=joint.index.get_level_values('subject').nunique(), spearman_rho=rho))
    join = good.merge(mean_pairs[mean_pairs.status == 'PAIRED_EXPLORATORY'],
                      on=['subject', 'system', 'task', 'muscle', 'contrast'], suffixes=('_rms', '_rectified'), validate='one_to_one')
    for (task, muscle), f in join.groupby(['task', 'muscle']):
        rho = stats.spearmanr(f.log2_ratio_rms, f.log2_ratio_rectified).statistic if len(f) >= 3 and f.log2_ratio_rms.nunique() > 1 and f.log2_ratio_rectified.nunique() > 1 else np.nan
        metric_rows.append(dict(task=task, muscle=muscle, n_pairs=len(f), n_subjects=f.subject.nunique(), spearman_rho=rho))
    return pd.DataFrame(matrix_rows), pd.DataFrame(metric_rows)
