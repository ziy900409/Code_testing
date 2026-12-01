"""Complete paired condition tables and explicit historical-statistics interfaces."""
from itertools import combinations
import math
import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

from reproduction_io import ReproductionError


def subject_condition_table(records, expected):
    keys = ('subject', 'condition', 'trial')
    expected_keys = [tuple(e[k] for k in keys) for e in expected]
    actual_keys = [tuple(r[k] for k in keys) for r in records]
    if (len(set(expected_keys)) != len(expected_keys) or len(set(actual_keys)) != len(actual_keys)
            or set(actual_keys) != set(expected_keys) or not expected_keys):
        raise ReproductionError('INCOMPLETE_OR_DUPLICATE_TRIAL_SET')
    if len({(r['task'], r['metric'], r['unit'], r['method']) for r in records}) != 1:
        raise ReproductionError('MIXED_TASK_METRIC_UNIT_OR_METHOD')
    if any(r['status'] != 'SUCCESS' or not r.get('lineage') or type(r['value']) not in (int, float)
           or not math.isfinite(r['value']) for r in records):
        raise ReproductionError('UNACCEPTED_TRIAL_METRIC')
    subjects = sorted({e['subject'] for e in expected})
    conditions = ['I', 'B', 'HS', 'DA']
    table, lineage = [], []
    for subject in subjects:
        values = []
        for condition in conditions:
            members = [r for r in records if r['subject'] == subject and r['condition'] == condition]
            if not members:
                raise ReproductionError('MISSING_SUBJECT_CONDITION')
            mean = float(np.mean([r['value'] for r in members]))
            values.append(mean)
            lineage.append(dict(subject=subject, condition=condition, mean=mean, count=len(members),
                                trials=[r['trial'] for r in members], sources=[r['lineage'] for r in members]))
        table.append(values)
    return dict(subjects=subjects, conditions=conditions, matrix=np.asarray(table), lineage=lineage)


def condition_anova(matrix, conditions, correction):
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[1] != 4 or len(conditions) != 4
            or len(set(conditions)) != 4 or len(matrix) < 3 or not np.isfinite(matrix).all()
            or correction not in ('auto', 'none', 'GG')):
        raise ReproductionError('INVALID_BALANCED_ANOVA_INPUT')
    frame = pd.DataFrame(matrix, columns=conditions).assign(subject=np.arange(len(matrix)))
    frame = frame.melt(id_vars='subject', var_name='condition', value_name='value')
    aov = pg.rm_anova(data=frame, dv='value', within='condition', subject='subject',
                      correction={'auto': 'auto', 'none': False, 'GG': True}[correction], detailed=True, effsize='ng2')
    effect, error = aov.iloc[0], aov.iloc[1]
    if not np.isfinite([effect['F'], effect['p-unc'], effect['DF'], error['DF']]).all():
        raise ReproductionError('UNDEFINED_ANOVA')
    rows = [{str(k): (None if pd.isna(v) else v.item() if isinstance(v, np.generic) else v)
             for k, v in row.items()} for row in aov.to_dict(orient='records')]
    return dict(n_subjects=len(matrix), conditions=list(conditions), correction=correction,
                effect_size='ng2', table=rows, selected_p='p-GG-corr' if 'p-GG-corr' in aov.columns else 'p-unc')


def paired_comparisons(matrix, conditions, confidence, adjustment, family_size):
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[1] != 4 or len(matrix) < 3 or len(conditions) != 4
            or len(set(conditions)) != 4 or not np.isfinite(matrix).all() or not 0 < confidence < 1
            or adjustment != 'bonferroni' or type(family_size) is not int or family_size < 6):
        raise ReproductionError('INVALID_PAIRED_COMPARISON_INPUT')
    records = []
    for a, b in combinations(range(4), 2):
        differences = matrix[:, a] - matrix[:, b]
        sd = float(np.std(differences, ddof=1))
        if sd <= 0:
            raise ReproductionError('UNDEFINED_PAIRED_VARIANCE')
        result = stats.ttest_rel(matrix[:, a], matrix[:, b], alternative='two-sided')
        ci = result.confidence_interval(confidence_level=confidence)
        simultaneous = result.confidence_interval(confidence_level=1 - (1 - confidence) / family_size)
        mean = float(np.mean(differences))
        records.append(dict(A=conditions[a], B=conditions[b], n=len(matrix), df=int(result.df),
            mean_difference=mean, t=float(result.statistic), p_unc=float(result.pvalue),
            p_bonf=min(family_size * float(result.pvalue), 1.0), family_size=family_size,
            marginal_ci=[float(ci.low), float(ci.high)], simultaneous_ci=[float(simultaneous.low), float(simultaneous.high)],
            confidence=confidence, paired_dz=mean / sd, paired_dz_ci=None,
            effect_definition='paired dz diagnostic; historical pairwise default hedges is separately retained'))
    return records
