"""EXPLORATORY, INTERNAL-REVIEW-ONLY estimate of GridShot hittcount from Score.

Not part of the audited accuracy/hittcount pipeline (see
verification/accuracy_hittcount/SPEC.md), and does not follow its sealed
archive / hash-chain conventions. That pipeline explicitly forbids
reconstructing a missing denominator or count from Score/accuracy
("沒有分母不反推"); this script does exactly that, on purpose, as a
cross-task extrapolation for internal discussion. It must not be cited as a
validated result or fed back into the sealed analysis.

Method ("method 1" from the internal-review discussion): GridShot has no
hittcount column in All_Score.xlsx. LargeFlick and SmallFlick do have both
Score and hittcount. This fits a subject-adjusted linear calibration

    hittcount = alpha_subject + beta * Score

on the pooled LargeFlick+SmallFlick rows, then applies alpha_subject (or a
pooled fallback intercept for any subject missing from the calibration set)
and the shared beta to GridShot's own Score to produce a rough
hittcount_estimate. A leave-one-subject-out check on the training tasks
(where real hittcount is known) is reported so the reader can see how large
the calibration error already is before it is extrapolated to a different
task's mechanics.

Caveats that do not go away no matter how the fit looks:
  - GridShot's scoring mechanics (continuous single-target respawn) differ
    from LargeFlick/SmallFlick; the calibration may simply not transfer.
  - There is no ground truth to check the GridShot estimate against.
  - accuracy is not used as a predictor here; it is reported for reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

TRAIN_TASKS = ('LargeFlick', 'SmallFlick')
TARGET_TASK = 'GridShot'

VALID_TASKS = ('GridShot', 'LargeFlick', 'SmallFlick', 'SmallTrack')
# Exact-match aliases copied from the project's own asymmetry_exploration.py
# (TASK_ALIASES: known typos in the source workbook's `task` column), plus a
# case-insensitive fallback for anything else so this standalone script does
# not depend on importing that module.
KNOWN_TASK_ALIASES = {'SamllFlick': 'SmallFlick', 'SamllTrack': 'SmallTrack',
                       **{t: t for t in VALID_TASKS}}

COLUMN_CANDIDATES = {
    'subject': ('subject', 'Subject'),
    'task': ('task', 'Task', 'TASK'),
    'condition': ('condition', 'Condition', 'mouse', 'Mouse'),
    'trial': ('trial', 'score_trial', 'Trial', 'capture_trial'),
    'accuracy': ('accuracy', 'Accuracy'),
    'hittcount': ('hittcount', 'Hittcount', 'HitCount', 'hitcount'),
    'score': ('score', 'Score', 'SCORE'),
}

REQUIRED_FOR_ANY_ROW = ('subject', 'task', 'accuracy', 'score')


def canonical_task(value):
    if value is None:
        return None
    if value in KNOWN_TASK_ALIASES:
        return KNOWN_TASK_ALIASES[value]
    lowered = str(value).strip().lower()
    for task in VALID_TASKS:
        if lowered == task.lower():
            return task
    return None


def detect_columns(header, overrides):
    found = {}
    lower = {str(h).strip().lower(): h for h in header if h is not None}
    for field, candidates in COLUMN_CANDIDATES.items():
        if field in overrides:
            found[field] = overrides[field]
            continue
        for c in candidates:
            if c.lower() in lower:
                found[field] = lower[c.lower()]
                break
    return found


def numeric(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)) and np.isfinite(value):
        return float(value)
    return None


def read_all_score(path, overrides):
    """Reads every sheet of All_Score.xlsx that exposes task/accuracy/hittcount/score.

    Uses cached (data_only) values only; does not distinguish formula vs
    literal cells the way the audited pipeline does. Good enough for a
    rough internal estimate, not for the sealed record.
    """
    wb = load_workbook(path, read_only=True, data_only=True)
    rows, sheet_notes = [], []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            it = ws.iter_rows(values_only=True)
            header = next(it, None)
            if header is None:
                sheet_notes.append(dict(sheet=sheet_name, used=False, reason='EMPTY_SHEET'))
                continue
            columns = detect_columns(header, overrides)
            missing = [f for f in REQUIRED_FOR_ANY_ROW if f not in columns]
            if missing:
                sheet_notes.append(dict(sheet=sheet_name, used=False,
                                        reason='MISSING_COLUMNS:' + ','.join(missing)))
                continue
            index = {h: i for i, h in enumerate(header)}
            count = 0
            for values in it:
                if values is None or all(v is None for v in values):
                    continue
                task = canonical_task(values[index[columns['task']]])
                if task is None:
                    continue
                subject = values[index[columns['subject']]]
                if subject is None:
                    continue
                rows.append(dict(
                    subject=subject, task=task,
                    condition=values[index[columns['condition']]] if 'condition' in columns else None,
                    trial=values[index[columns['trial']]] if 'trial' in columns else None,
                    accuracy=numeric(values[index[columns['accuracy']]]),
                    hittcount=numeric(values[index[columns['hittcount']]]) if 'hittcount' in columns else None,
                    score=numeric(values[index[columns['score']]]),
                ))
                count += 1
            sheet_notes.append(dict(sheet=sheet_name, used=True, rows=count,
                                    columns={k: v for k, v in columns.items()}))
    finally:
        wb.close()
    return pd.DataFrame(rows), sheet_notes


def fit_calibration(train):
    """Subject fixed-effect intercepts + one pooled Score slope, plain OLS."""
    f = train.dropna(subset=['score', 'hittcount']).copy()
    f = f[np.isfinite(f.score) & np.isfinite(f.hittcount)]
    subjects = sorted(f.subject.unique())
    if len(subjects) < 2 or len(f) <= len(subjects) + 1:
        raise ValueError('INSUFFICIENT_TRAINING_DATA')
    dummies = pd.get_dummies(f.subject, prefix='subject', dtype=float)
    X = np.column_stack([dummies.to_numpy(), f.score.to_numpy(dtype=float)])
    y = f.hittcount.to_numpy(dtype=float)
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < X.shape[1]:
        raise ValueError('RANK_DEFICIENT_CALIBRATION_DESIGN')
    fitted = X @ beta
    resid = y - fitted
    n, k = X.shape
    dof = n - k
    sigma2 = (resid @ resid) / dof if dof > 0 else np.nan
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    slope = float(beta[-1])
    slope_se = float(np.sqrt(cov[-1, -1])) if dof > 0 else float('nan')
    intercepts = {s: float(b) for s, b in zip(subjects, beta[:-1])}
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    return dict(subjects=subjects, intercepts=intercepts, slope=slope, slope_se=slope_se,
                dof=int(dof), n=int(n), r2=r2, tasks=sorted(f.task.unique()))


def leave_one_subject_out(train):
    """Checks the calibration against REAL hittcount on the training tasks only.

    This is the only place real accuracy of the Score->hittcount link can be
    checked; GridShot itself has no ground truth to compare against.
    """
    rows = []
    for held in sorted(train.subject.unique()):
        fit_set = train[train.subject != held]
        test_set = train[train.subject == held].dropna(subset=['score', 'hittcount'])
        if test_set.empty:
            continue
        try:
            model = fit_calibration(fit_set)
        except ValueError as exc:
            rows.append(dict(held_out_subject=held, n=len(test_set), status=str(exc)))
            continue
        pooled_intercept = float(np.mean(list(model['intercepts'].values())))
        pred = pooled_intercept + model['slope'] * test_set.score.to_numpy(dtype=float)
        actual = test_set.hittcount.to_numpy(dtype=float)
        rows.append(dict(held_out_subject=held, n=len(test_set), status='OK',
                          mean_absolute_error=float(np.mean(np.abs(pred - actual))),
                          mean_signed_error=float(np.mean(pred - actual)),
                          relative_mae_pct_of_mean_hittcount=float(
                              100 * np.mean(np.abs(pred - actual)) / actual.mean()) if actual.mean() else None))
    return pd.DataFrame(rows)


def estimate_gridshot(model, gridshot_rows):
    pooled_intercept = float(np.mean(list(model['intercepts'].values())))
    out = gridshot_rows.copy()
    out['subject_in_calibration'] = out.subject.isin(model['intercepts'])
    out['intercept_used'] = [model['intercepts'].get(s, pooled_intercept) for s in out.subject]
    out['intercept_source'] = np.where(out.subject_in_calibration, 'subject_specific', 'pooled_fallback')
    out['hittcount_estimate'] = out.intercept_used + model['slope'] * out.score
    out['status'] = 'EXPLORATORY_CROSS_TASK_EXTRAPOLATION_NOT_VALIDATED'
    return out


def run(score_path, out_dir, overrides):
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows, sheet_notes = read_all_score(score_path, overrides)
    (out_dir / 'sheet_detection.json').write_text(json.dumps(sheet_notes, indent=2, default=str), encoding='utf-8')
    if all_rows.empty:
        raise ValueError('NO_USABLE_ROWS_FOUND; check sheet_detection.json and pass --task-col/--score-col etc.')

    train = all_rows[all_rows.task.isin(TRAIN_TASKS)]
    target = all_rows[all_rows.task == TARGET_TASK]
    if train.empty:
        raise ValueError('NO_TRAINING_ROWS_FOUND_FOR_LargeFlick_SmallFlick')
    if target.empty:
        raise ValueError('NO_GridShot_ROWS_FOUND')

    model = fit_calibration(train)
    loo = leave_one_subject_out(train)
    estimated = estimate_gridshot(model, target)

    all_rows.to_csv(out_dir / 'all_score_rows_parsed.csv', index=False)
    loo.to_csv(out_dir / 'leave_one_subject_out_check.csv', index=False)
    estimated.to_csv(out_dir / 'gridshot_hittcount_estimate.csv', index=False)
    (out_dir / 'calibration_model.json').write_text(json.dumps(model, indent=2), encoding='utf-8')

    summary = {
        'status': 'EXPLORATORY_CROSS_TASK_EXTRAPOLATION_NOT_VALIDATED',
        'warning': ('Reverse-derives a count that has no source column, by extrapolating a '
                    'calibration fit on different tasks (LargeFlick/SmallFlick) to GridShot. '
                    'This directly contradicts verification/accuracy_hittcount/SPEC.md policy '
                    '("沒有分母不反推"). Internal-review use only; do not cite as a result.'),
        'training_tasks': TRAIN_TASKS,
        'training_subjects': len(model['subjects']),
        'training_observations': model['n'],
        'slope_hittcount_per_score_point': model['slope'],
        'slope_se': model['slope_se'],
        'r_squared_in_sample': model['r2'],
        'gridshot_rows_estimated': len(estimated),
        'gridshot_subjects_with_subject_specific_intercept': int(estimated.subject_in_calibration.sum()),
        'gridshot_subjects_using_pooled_fallback_intercept': int((~estimated.subject_in_calibration).sum()),
        'leave_one_subject_out_mean_absolute_error_mean':
            float(loo.loc[loo.status == 'OK', 'mean_absolute_error'].mean()) if (loo.status == 'OK').any() else None,
    }
    (out_dir / 'SUMMARY.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--score-file', type=Path, required=True, help='Path to All_Score.xlsx')
    p.add_argument('--output', type=Path, required=True, help='Output directory (created if missing)')
    p.add_argument('--task-col'); p.add_argument('--condition-col'); p.add_argument('--trial-col')
    p.add_argument('--accuracy-col'); p.add_argument('--hittcount-col'); p.add_argument('--score-col')
    a = p.parse_args()
    overrides = {k: v for k, v in dict(task=a.task_col, condition=a.condition_col, trial=a.trial_col,
                                        accuracy=a.accuracy_col, hittcount=a.hittcount_col,
                                        score=a.score_col).items() if v}
    summary = run(a.score_file, a.output, overrides)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == '__main__':
    raise SystemExit(main())
