"""Pure assembly helpers for the four-task exploratory analysis; no study data."""
from collections import Counter, defaultdict
from pathlib import PureWindowsPath
import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, filtfilt
from statsmodels.regression.mixed_linear_model import MixedLM

from finger_mr_angle import ROLES, FILTER
from filtering import butter_sos, zero_phase
from kinematic_angles import angle_between
from finger_angle_statistics import CONDITIONS, decompose
from reproduction_io import ReproductionError
from timing import SampleAxis, interval, integer

TASK_SECONDS = dict(GridShot=150, LargeFlick=20, SmallFlick=20, SmallTrack=20)
TASK_ALIASES = dict(SamllFlick='SmallFlick', SamllTrack='SmallTrack',
                    **{t: t for t in TASK_SECONDS})


def canonical_task(value):
    if value not in TASK_ALIASES:
        raise ReproductionError('UNKNOWN_TASK_ALIAS')
    return TASK_ALIASES[value]


def positive_trial(value):
    if isinstance(value, bool):
        raise ReproductionError('INVALID_TRIAL')
    text = str(value)
    if not text.isdigit() or int(text) < 1:
        raise ReproductionError('INVALID_TRIAL')
    return int(text)


def match_trials(scores, jobs):
    def key(r, field):
        if r['condition'] not in CONDITIONS:
            raise ReproductionError('UNKNOWN_CONDITION')
        return r['subject'], canonical_task(r['task']), r['condition'], positive_trial(r[field])
    skeys = [key(r, 'score_trial') for r in scores]
    jkeys = [key(r, 'capture_trial') for r in jobs]
    scount, jcount = Counter(skeys), Counter(jkeys)
    lookup = dict(zip(jkeys, jobs))
    matched, failures = [], []
    for row, k in zip(scores, skeys):
        if scount[k] != 1 or jcount[k] != 1:
            failures.append(dict(score=row, reason='DUPLICATE_OR_UNMATCHED_KEY', candidates=jcount[k]))
            continue
        job = lookup[k]
        stage = job.get('staging_trial')
        if stage not in (None, '') and positive_trial(stage) != k[-1]:
            failures.append(dict(score=row, job=job, reason='CAPTURE_STAGING_CONFLICT'))
            continue
        matched.append(dict(score=row, motion=job))
    used = {p['motion']['job_id'] for p in matched}
    return matched, failures, [j for j in jobs if j['job_id'] not in used]


def numeric_cell(cell):
    v = cell.get('value') if cell else None
    return float(v) if (cell and cell.get('type') != 'f' and type(v) in (float, int)
                        and math.isfinite(v)) else None


def duration_angles(points, residuals, fs, start_1based, seconds):
    """The established MR protocol with an explicitly supplied task duration."""
    if seconds not in (20, 150):
        raise ReproductionError('UNCONFIRMED_DURATION')
    p, r = np.asarray(points, dtype=float), np.asarray(residuals, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (4, 3) or r.shape != p.shape[:2]:
        raise ReproductionError('INVALID_FOUR_MARKER_SHAPE')
    start = integer(start_1based) - 1
    try:
        lo, hi = interval(SampleAxis(fs, len(p)), start/fs, start/fs + seconds)
    except ValueError as exc:
        raise ReproductionError('INSUFFICIENT_TASK_WINDOW') from exc
    raw, residual = p[lo:hi].copy(), r[lo:hi].copy()
    if not np.isfinite(raw).all() or not np.isfinite(residual).all() or np.any(residual < 0):
        raise ReproductionError('INVALID_FINGER_IN_WINDOW')
    for a, b in ((0, 1), (2, 3)):
        if np.any(np.linalg.norm(raw[:, b]-raw[:, a], axis=1) <= 0):
            raise ReproductionError('ZERO_RAW_FINGER_VECTOR')
    sos = butter_sos(fs, FILTER['order'], FILTER['cutoff_hz'], 'lowpass')
    filtered = np.empty_like(raw)
    for marker in range(4):
        for coordinate in range(3):
            filtered[:, marker, coordinate] = zero_phase(
                raw[:, marker, coordinate], sos, FILTER['padtype'], FILTER['padlen'])
    u, v = filtered[:, 1]-filtered[:, 0], filtered[:, 3]-filtered[:, 2]
    angles = angle_between(u, v)
    if not np.isfinite(angles).all() or np.any((angles < 0) | (angles > 180)):
        raise ReproductionError('INVALID_COMPUTED_ANGLE')
    return dict(raw=raw, residuals=residual, filtered=filtered, angles=angles, u=u, v=v,
                sos=sos, raw_indices=[lo, hi], mean_angle=float(angles.mean()),
                sd_angle=float(angles.std(ddof=0)))


def angle_oracle(c3d, indices, start, seconds, result):
    """Separate extraction, BA filter and atan2 formula, no production angle kernel."""
    fs = float(c3d['parameters']['POINT']['RATE']['value'][0])
    lo = int(start)-1
    hi = lo + int(fs*seconds)
    raw = np.stack([c3d['data']['points'][:3, i, lo:hi].T for i in indices], axis=1)
    b, a = butter(2, 10/.802, fs=fs, btype='lowpass')
    filtered = filtfilt(b, a, raw, axis=0, padtype='odd', padlen=9)
    u, v = filtered[:, 1]-filtered[:, 0], filtered[:, 3]-filtered[:, 2]
    cross = np.column_stack((u[:,1]*v[:,2]-u[:,2]*v[:,1],
                             u[:,2]*v[:,0]-u[:,0]*v[:,2],
                             u[:,0]*v[:,1]-u[:,1]*v[:,0]))
    angles = np.degrees(np.arctan2(np.sqrt(np.sum(cross**2, axis=1)), np.sum(u*v, axis=1)))
    np.testing.assert_array_equal(raw, result['raw'])
    np.testing.assert_allclose(filtered, result['filtered'], atol=1e-8, rtol=1e-9)
    np.testing.assert_allclose(angles, result['angles'], atol=1e-6, rtol=1e-9)
    return dict(passed=True, max_angle_error=float(np.max(abs(angles-result['angles']))),
                independent_formula='BA filtfilt + coordinate cross/dot atan2',
                original_indices=[lo, hi])


def endpoint_cells(metrics, endpoint, emg=None):
    """Every cell uses the exact same trial set for angle, score and endpoint."""
    selected = []
    for row in metrics:
        value = row.get(endpoint) if emg is None else emg.get(row['trial'])
        required = (row.get('Score'), row.get('mean_angle'), value)
        if any(v is None or not np.isfinite(v) for v in required):
            continue
        selected.append(dict(row, endpoint_value=float(value)))
    ids = [r['trial'] for r in selected]
    if len(set(ids)) != len(ids):
        raise ReproductionError('DUPLICATE_METRIC_TRIAL')
    cells = []
    groups = defaultdict(list)
    for r in selected:
        groups[(r['subject'], r['condition'])].append(r)
    for (subject, condition), rows in sorted(groups.items()):
        cell = dict(subject=subject, condition=condition, n_trials=len(rows),
                    trials=sorted(r['trial'] for r in rows))
        for name in ('mean_angle', 'sd_angle', 'Score', 'endpoint_value'):
            cell[name] = float(np.mean([r[name] for r in rows]))
        cells.append(cell)
    people = sorted({r['subject'] for r in metrics})
    complete = {s for s in people if {r['condition'] for r in cells if r['subject']==s}==set(CONDITIONS)}
    return [r for r in cells if r['subject'] in complete], dict(
        included_subjects=sorted(complete), excluded_subjects=[s for s in people if s not in complete],
        included_trials=sorted(t for r in cells if r['subject'] in complete for t in r['trials']),
        all_available_cells=cells)


def joint_score_model(table):
    """Prescribed REML joint sensitivity; EMG covariates are centered separately."""
    result = dict(status='FAILED', coefficients={}, estimator='REML', optimizer='bfgs',
                  ci_method='two-sided normal Wald', warnings=[])
    try:
        frame = decompose(table)
        emg = frame.endpoint_value.to_numpy(dtype=float)
        scale = float(np.std(emg, ddof=1))
        if not np.isfinite(emg).all() or scale <= np.finfo(float).eps:
            raise ReproductionError('CONSTANT_OR_INVALID_EMG')
        emg = (emg-emg.mean())/scale
        means = pd.Series(emg).groupby(frame.subject).transform('mean').to_numpy()
        design = pd.DataFrame(dict(Intercept=np.ones(len(frame)), theta_W=frame.theta_W,
                                  theta_B=frame.theta_B, emg_W=emg-means,
                                  emg_B=means-float(np.mean(means))))
        for c in CONDITIONS[1:]:
            design['condition_'+c] = (frame.condition==c).astype(float)
        x, y = design.to_numpy(dtype=float), frame.Score.to_numpy(dtype=float)
        if np.linalg.matrix_rank(x) != x.shape[1]:
            raise ReproductionError('JOINT_MODEL_NOT_IDENTIFIABLE')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = MixedLM(y, design, groups=frame.subject.to_numpy(), missing='raise')
            fit = model.fit(reml=True, method='bfgs', maxiter=2000, gtol=1e-8, disp=False)
        result['warnings'] = [str(w.message) for w in caught]
        if not fit.converged:
            raise ReproductionError('MODEL_DID_NOT_CONVERGE')
        covariance = np.asarray(fit.cov_params())[:x.shape[1], :x.shape[1]]
        information = -model.hessian(fit.params_object)[0]
        if (not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance).min() <= 0
                or not np.isfinite(information).all() or np.linalg.eigvalsh(information).min() <= 0):
            raise ReproductionError('NONPOSITIVE_OR_SINGULAR_INFORMATION')
        parameters = np.asarray(fit.fe_params)
        if not np.isfinite(parameters).all() or not np.isfinite(fit.scale) or fit.scale <= 0:
            raise ReproductionError('NONFINITE_MODEL_ESTIMATE')
        for name, b, se in zip(design.columns, parameters, np.sqrt(np.diag(covariance))):
            result['coefficients'][name] = dict(estimate=float(b), se=float(se),
                ci95=[float(b-stats.norm.ppf(.975)*se), float(b+stats.norm.ppf(.975)*se)],
                p=float(2*stats.norm.sf(abs(b/se))))
        ratio = float(np.asarray(fit.cov_re)[0, 0]/fit.scale)
        result.update(status='BOUNDARY' if ratio <= 1e-8 else 'SUCCESS',
            n_subjects=int(frame.subject.nunique()), emg_cell_sd=scale,
            variance_ratio=ratio, design_columns=list(design.columns),
            design=x.tolist(), response=y.tolist(), groups=frame.subject.tolist(),
            residuals=np.asarray(fit.resid).tolist(), fitted=np.asarray(fit.fittedvalues).tolist(),
            covariance=covariance.tolist(), condition_number=float(np.linalg.cond(x)))
    except Exception as exc:
        result.update(reason=getattr(exc, 'code', 'JOINT_MODEL_EXCEPTION'), exception_type=type(exc).__name__)
    return result
