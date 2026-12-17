"""Right little-finger MCP angle (SmallFlick) and angle-only I/B/HS/DA comparison in ONE new archive.

Trial list and 20 s windows come from the sealed M–R source preflight (all records, no Score pairing).
Marker identity, validity, filtering and angle are recomputed from the C3D bytes with the frozen
four-marker rules of finger_p_mcp_angle.  Every trial is re-derived by an independent oracle
(separate C3D stacking, BA butter+filtfilt, scalar cross/dot atan2), including confirmation of
each failure.  Condition statistics reuse the unchanged secondary_conditions and are cross-checked
by hand-written numpy RM-ANOVA / paired t.  Upstream stages stay read-only.
"""
import argparse
import gc
import math
import traceback
from collections import Counter
from pathlib import Path

import ezc3d
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, filtfilt

from finger_angle_statistics import CONDITIONS, secondary_conditions
from finger_mr_angle_conditions_run import angle_table, check_independent, independent
from finger_mr_score_run import reference, save
from finger_p_mcp_angle import (DEFINITION, FILTER, NATIVE, ROLES, SECONDS, analyse_four, invalid_mask,
                                locate_four, window_four)
from reproduction_io import UNIT, ReproductionError, load, new_archive, provenance, seal, sha, snapshot, source
from timing import SampleAxis, interval

PREFLIGHT = '6.Reproducibility/finger_mr_score_preflight_20261202_01'
ANALYSIS = '6.Reproducibility/finger_mr_score_analysis_20261202_01'
VERIFY = '6.Reproducibility/finger_mr_score_verify_20261202_01'
TOL = dict(rtol=1e-9, atol=1e-10)


def upstream(root, preflight_seal):
    verify_ref = reference(root, root/VERIFY)
    stage = load(root/VERIFY/'checks.json')['stage']
    if stage['path'] != ANALYSIS:
        raise ReproductionError('VERIFY_STAGE_TARGET_MISMATCH')
    analysis_ref = reference(root, root/ANALYSIS, stage['seal_sha256'])
    recorded = load(root/ANALYSIS/'run.json')['preflight']
    if recorded['path'] != PREFLIGHT or recorded['seal_sha256'] != preflight_seal:
        raise ReproductionError('PREFLIGHT_SEAL_NOT_RECORDED_DOWNSTREAM')
    preflight_ref = reference(root, root/PREFLIGHT, preflight_seal)
    return dict(preflight=preflight_ref, analysis_recording_preflight_seal=analysis_ref,
                verify_recording_analysis_seal=verify_ref,
                chain='verify/checks.json.stage -> analysis seal; analysis/run.json.preflight -> preflight seal == CLI seal')


def process(root, record, trials, q):
    """Fills q (marker QC) in place so that a rejected trial keeps its roles and invalid indices."""
    j = record['motion']
    path = source(root, j['path'])
    if sha(path) != j['sha256']:
        raise ReproductionError('MOTION_HASH_CHANGED')
    c = ezc3d.c3d(str(path))
    labels = list(c['parameters']['POINT']['LABELS']['value'])
    fs = float(c['header']['points']['frame_rate'])
    if (fs != j['fs'] or fs != float(c['parameters']['POINT']['RATE']['value'][0])
            or list(c['parameters']['POINT']['UNITS']['value']) != [j['unit']]):
        raise ReproductionError('SOURCE_CLOCK_OR_UNIT_CHANGED')
    count = c['data']['points'].shape[2]
    if 'count' in j and count != j['count']:
        raise ReproductionError('SOURCE_FRAME_COUNT_CHANGED')
    lo, hi = interval(SampleAxis(fs, count), (j['start_1based']-1)/fs, (j['start_1based']-1)/fs+SECONDS)
    if [lo, hi] != j['raw_indices']:
        raise ReproductionError('ESTABLISHED_WINDOW_MISMATCH')
    q.update(raw_indices=[lo, hi], fs=fs, unit=j['unit'], role_label_hits={
        role: [labels[i] for i, x in enumerate(labels)
               if x.split(':')[-1] in ({role, native} if j['system'] == 'Vicon' else {role})]
        for role, native in zip(ROLES, NATIVE)})
    ids = locate_four(labels, j['system'])
    points = c['data']['points'][:3, ids, :].transpose(2, 1, 0).copy()
    residuals = c['data']['meta_points']['residuals'][0, ids, :].T.copy()
    del c
    bad = invalid_mask(points[lo:hi], residuals[lo:hi])
    q['roles'] = [dict(role=role, label=labels[i], marker_index=i, n_invalid=int(bad[:, k].sum()),
                       invalid_raw_indices=(np.flatnonzero(bad[:, k])+lo).tolist())
                  for k, (role, i) in enumerate(zip(ROLES, ids))]
    w = window_four(points, residuals, fs, j['start_1based'], ROLES, [j['sha256']]*4, j['sha256'],
                    np.repeat(np.arange(count)[:, None], 4, axis=1))
    r = analyse_four(w, FILTER)
    target = trials/(j['job_id']+'.npz')
    np.savez_compressed(target, raw=w['raw'], residuals=w['residuals'], times=w['times'], filtered=r['filtered'],
                        w=r['w'], a=r['a'], b=r['b'], angles=r['angles'], included=r['included'], sos=r['sos'])
    q['status'] = 'VALID'
    metric = dict(subject=j['subject'], system=j['system'], condition=j['condition'], task='SmallFlick',
                  trial=j['job_id'], definition='P-MCP', roles=list(ROLES), angle_unit='degree',
                  mean_angle=r['mean_angle'], sd_angle=r['sd_angle'], mean_included=r['mean_included'],
                  min_angle=r['min_angle'], max_angle=r['max_angle'],
                  median_len_a_mm=r['median_len_a'], median_len_b_mm=r['median_len_b'],
                  capture_trial=j.get('capture_trial'), staging_trial=j.get('staging_trial'),
                  raw_indices=[lo, hi], n_samples=len(r['angles']), fs=fs,
                  source=dict(path=j['path'], sha256=j['sha256'], labels=[labels[i] for i in ids], marker_indices=ids,
                              unit=j['unit']),
                  arrays=target.relative_to(trials.parent).as_posix(), arrays_sha256=sha(target))
    return metric


def oracle(root, record, trials, metric, quality):
    """Independent re-derivation; must agree with the main path on success AND on failure."""
    j = record['motion']
    path = source(root, j['path'])
    if sha(path) != j['sha256']:
        raise ReproductionError('ORACLE_SOURCE_DRIFT')
    c = ezc3d.c3d(str(path))
    names = [str(x).split(':')[-1] for x in c['parameters']['POINT']['LABELS']['value']]
    ids = []
    for canonical, native in (('R.P.Finger1', 'RLT1'), ('R.P.Finger2', 'RLT2'), ('R.Wrist.Uln', 'RUS'), ('R.Wrist.Rad', 'RRS')):
        allowed = (canonical, native) if j['system'] == 'Vicon' else (canonical,)
        ids.append([i for i, n in enumerate(names) if n in allowed])
    out = dict(trial=j['job_id'], oracle='Independent C3D stack + BA butter/filtfilt + scalar cross/dot atan2')
    if any(len(x) != 1 for x in ids):
        del c
        if metric is not None or quality.get('reason') != 'PMCP_MARKER_MISSING_OR_AMBIGUOUS':
            raise ReproductionError('ORACLE_LABEL_VERDICT_DISAGREES')
        return dict(out, passed=True, verdict='REJECT_LABELS', hits=[len(x) for x in ids])
    ids = [x[0] for x in ids]
    fs = float(c['parameters']['POINT']['RATE']['value'][0])
    lo = int(j['start_1based'])-1
    hi = lo+int(round(SECONDS*fs))
    if [lo, hi] != j['raw_indices'] or hi > c['data']['points'].shape[2]:
        raise ReproductionError('ORACLE_WINDOW_MISMATCH')
    raw = np.stack([c['data']['points'][:3, i, lo:hi].T for i in ids], axis=1)
    residual = np.stack([c['data']['meta_points']['residuals'][0, i, lo:hi] for i in ids], axis=1)
    del c
    bad_idx = []
    for k in range(4):
        flags = [not (math.isfinite(raw[t, k, 0]) and math.isfinite(raw[t, k, 1]) and math.isfinite(raw[t, k, 2])
                      and math.isfinite(residual[t, k]) and residual[t, k] >= 0) for t in range(hi-lo)]
        bad_idx.append([lo+t for t, f in enumerate(flags) if f])
    if any(bad_idx):
        if metric is not None or quality.get('reason') != 'INVALID_PMCP_MARKER_IN_WINDOW':
            raise ReproductionError('ORACLE_VALIDITY_VERDICT_DISAGREES')
        if [r['invalid_raw_indices'] for r in quality['roles']] != bad_idx:
            raise ReproductionError('ORACLE_INVALID_INDICES_DISAGREE')
        return dict(out, passed=True, verdict='REJECT_INVALID_SAMPLES', n_invalid=[len(x) for x in bad_idx])
    mid = (raw[:, 2]+raw[:, 3])/2
    if np.any(np.sqrt(((raw[:, 0]-mid)**2).sum(1)) == 0) or np.any(np.sqrt(((raw[:, 1]-raw[:, 0])**2).sum(1)) == 0):
        if metric is not None or quality.get('reason') != 'ZERO_RAW_PMCP_VECTOR':
            raise ReproductionError('ORACLE_ZERO_VECTOR_VERDICT_DISAGREES')
        return dict(out, passed=True, verdict='REJECT_ZERO_VECTOR')
    if metric is None:
        raise ReproductionError('ORACLE_ACCEPTS_MAIN_REJECTED_TRIAL')
    bb, aa = butter(FILTER['order'], FILTER['cutoff_hz'], fs=fs, btype='lowpass')
    filtered = filtfilt(bb, aa, raw, axis=0, padtype=FILTER['padtype'], padlen=FILTER['padlen'])
    angles = []
    for f in filtered:
        wm = [(f[2][i]+f[3][i])/2 for i in range(3)]
        u = [f[0][i]-wm[i] for i in range(3)]
        v = [f[1][i]-f[0][i] for i in range(3)]
        cross = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
        angles.append(math.degrees(math.atan2(math.sqrt(sum(x*x for x in cross)), sum(x*y for x, y in zip(u, v)))))
    angles = np.asarray(angles)
    with np.load(trials.parent/metric['arrays']) as data:
        np.testing.assert_array_equal(raw, data['raw'])
        np.testing.assert_array_equal(residual, data['residuals'])
        np.testing.assert_allclose(filtered, data['filtered'], atol=1e-8, rtol=1e-9)
        np.testing.assert_allclose(angles, data['angles'], atol=1e-6, rtol=1e-9)
        np.testing.assert_allclose(180-angles, data['included'], atol=1e-6, rtol=1e-9)
        error = float(np.max(np.abs(angles-data['angles'])))
    np.testing.assert_allclose([angles.mean(), angles.std(ddof=0), (180-angles).mean()],
                               [metric['mean_angle'], metric['sd_angle'], metric['mean_included']], atol=1e-6)
    return dict(out, passed=True, verdict='ACCEPT', raw_indices=[lo, hi], marker_indices=ids, max_angle_error=error)


def independent_extended(table, stat):
    """numpy RM-ANOVA/paired t (reused) plus hand Greenhouse-Geisser epsilon."""
    ind = independent(table)
    m = pd.DataFrame(table).pivot(index='subject', columns='condition', values='mean_angle').loc[:, list(CONDITIONS)].to_numpy(float)
    k = m.shape[1]
    s = np.cov(m, rowvar=False, ddof=1)
    centre = np.eye(k)-np.ones((k, k))/k
    sc = centre @ s @ centre
    eps = float(np.trace(sc)**2/((k-1)*np.trace(sc @ sc)))
    ind.update(eps_GG=eps, p_GG=float(stats.f.sf(ind['F'], (k-1)*eps, (k-1)*(m.shape[0]-1)*eps)))
    ok = check_independent(stat, ind)
    row = stat['anova']['table'][0]
    if row.get('eps') is not None:
        ok &= bool(np.isclose(row['eps'], eps, **TOL))
    if 'p-GG-corr' in row and row['p-GG-corr'] is not None:
        ok &= bool(np.isclose(row['p-GG-corr'], ind['p_GG'], **TOL))
    for c in stat['contrasts']:
        ok &= bool(np.isclose(c['p_bonf'], min(1., 6*c['p']), **TOL))
    return ind, bool(ok)


def execute(root, preflight_seal, out):
    refs = upstream(root, preflight_seal)
    records = load(root/PREFLIGHT/'pairs.json')
    pre_run = load(root/PREFLIGHT/'run.json')
    if len(records) != 144 or len({r['motion']['job_id'] for r in records}) != 144:
        raise ReproductionError('PREFLIGHT_RECORD_COUNT_CHANGED')
    trials = out/'trials'
    trials.mkdir()
    metrics, qc, failures, oracles = [], [], [], []
    for n, record in enumerate(records, 1):
        j = record['motion']
        q = dict(trial=j['job_id'], subject=j['subject'], system=j['system'], condition=j['condition'],
                 source_path=j['path'], source_sha256=j['sha256'], status='INVALID', roles=[])
        try:
            metric = process(root, record, trials, q)
        except Exception as exc:
            metric = None
            reason = getattr(exc, 'code', type(exc).__name__)
            failures.append(dict(trial=j['job_id'], subject=j['subject'], system=j['system'], condition=j['condition'],
                                 reason=reason, message=str(exc), detail=traceback.format_exc()))
            q.update(status='INVALID', reason=reason)
        qc.append(q)
        try:
            oracles.append(oracle(root, record, trials, metric, q))
        except Exception as exc:
            oracles.append(dict(trial=j['job_id'], passed=False, reason=getattr(exc, 'code', type(exc).__name__),
                                detail=traceback.format_exc()))
        if metric is not None:
            metrics.append(metric)
        gc.collect()
        if n % 24 == 0:
            print('PMCP_CHECKPOINT', n, flush=True)
    return refs, records, pre_run, metrics, qc, failures, oracles


def finish(root, out, preflight_seal, refs, records, pre_run, metrics, qc, failures, oracles):
    # Upstream unchanged after reading.
    reference(root, root/PREFLIGHT, preflight_seal)
    snapshots = {}
    for name, value in pre_run['source_snapshots'].items():
        if name.lower().endswith('.c3d'):
            continue  # every C3D sha256 verified twice per trial (main + oracle)
        try:
            now = snapshot(source(root, name))
            snapshots[name] = dict(sha256_match=now['sha256'] == value['sha256'], mtime_match=now['mtime_ns'] == value['mtime_ns'])
        except Exception as exc:
            snapshots[name] = dict(error=getattr(exc, 'code', type(exc).__name__))

    failure_cells = Counter((f['subject'], f['condition'], f['reason']) for f in failures)
    cell_counts = []
    for subject in sorted({r['motion']['subject'] for r in records}):
        for c in CONDITIONS:
            total = sum(1 for r in records if r['motion']['subject'] == subject and r['motion']['condition'] == c)
            ok = sum(1 for m in metrics if m['subject'] == subject and m['condition'] == c)
            cell_counts.append(dict(subject=subject, condition=c, records=total, valid=ok, failed=total-ok,
                                    reasons={k[2]: v for k, v in failure_cells.items() if k[:2] == (subject, c)}))

    table, audit = angle_table(metrics) if metrics else ([], [])
    by_trial = {m['trial']: m for m in metrics}
    agg_ok = True
    for row in table:
        vals = [by_trial[t] for t in row['trials']]
        row['mean_included'] = float(np.mean([v['mean_included'] for v in vals]))
        agg_ok &= bool(np.isclose(row['mean_angle'], sum(v['mean_angle'] for v in vals)/len(vals), **TOL))
        agg_ok &= bool(np.isclose(row['mean_angle']+row['mean_included'], 180, **TOL))
    included = sorted({r['subject'] for r in table})
    if len(included) >= 3:
        stat = secondary_conditions(table)
        ind, ind_ok = independent_extended(table, stat)
        frame = pd.DataFrame(table)
        summary = [dict(condition=c, n_subjects=int((frame.condition == c).sum()),
                        mean=float(frame[frame.condition == c].mean_angle.mean()),
                        sd_between=float(frame[frame.condition == c].mean_angle.std(ddof=1)),
                        mean_included=float(frame[frame.condition == c].mean_included.mean())) for c in CONDITIONS]
        status = 'COMPUTED'
    else:
        stat = dict(status='BLOCKED', reason='INSUFFICIENT_COMPLETE_SUBJECTS', n_complete=len(included))
        ind, ind_ok, summary, status = dict(status='BLOCKED'), True, [], 'BLOCKED'

    checks = dict(
        upstream_seal_chain=refs, preflight_unchanged_after_run=True,
        records=len(records), valid_trials=len(metrics), failed_trials=len(failures),
        accounted=len(metrics)+len(failures) == len(records),
        oracle_total=len(oracles), oracle_passed=sum(1 for o in oracles if o['passed']),
        oracle_verdicts=dict(Counter(o.get('verdict', 'FAILED') for o in oracles)),
        oracle_max_angle_error=max([o['max_angle_error'] for o in oracles if 'max_angle_error' in o], default=None),
        aggregation_recomputed_and_included_identity=agg_ok,
        independent_statistics_match=ind_ok, tolerance=TOL,
        non_c3d_source_snapshots=snapshots,
        c3d_sha256_verified='each of %d C3D files hashed before main read and before oracle read' % len(records))
    checks['all_passed'] = bool(checks['accounted'] and checks['oracle_passed'] == len(records) and agg_ok and ind_ok)

    save(out/'marker_qc.json', qc)
    save(out/'trial_metrics.json', metrics)
    pd.json_normalize(metrics).to_csv(out/'trial_metrics.csv', encoding='utf-8-sig', index=False)
    save(out/'failures.json', failures)
    save(out/'failure_cells.json', cell_counts)
    save(out/'independent_trials.json', oracles)
    save(out/'subject_condition.json', table)
    (pd.DataFrame(table).drop(columns='trials') if table else pd.DataFrame()).to_csv(
        out/'subject_condition.csv', encoding='utf-8-sig', index=False)
    save(out/'subject_audit.json', audit)
    save(out/'condition_statistics.json', stat)
    save(out/'condition_summary.json', summary)
    save(out/'independent_statistics.json', ind)
    save(out/'checks.json', checks)
    if not checks['all_passed']:
        raise ReproductionError('PMCP_CHECK_FAILED')
    save(out/'run.json', dict(
        purpose='Right little-finger MCP angle (SmallFlick), angle-only I/B/HS/DA comparison; Score pairing NOT required.',
        definition_id='P-MCP', definition=DEFINITION, roles=ROLES, native=NATIVE,
        native_mapping_source='LabProject/function/gen_function.py vicon2cortex literal (RLT1, RLT2, RUS, RRS)',
        upstream=refs, trial_list='all 144 records of sealed finger_mr_score_preflight pairs.json (motion fields only)',
        window='1-based start -> [start-1, start-1+20 s) half-open via timing.interval; must equal record raw_indices',
        validity='all four markers finite with residual >= 0 for every window sample; zero-length raw a or b rejected; '
                 'no filling, interpolation, dropna or trimming',
        filter=FILTER, filter_implementation='filtering.butter_sos + filtering.zero_phase (sosfiltfilt) per marker coordinate after windowing; '
                                             'W from filtered Uln/Rad',
        seconds=SECONDS, angle_summary='time mean (primary); time SD ddof0 (secondary); mean included (comparison only)',
        aggregation='equal-weight trial mean per subject x condition; subject needs all four conditions',
        statistics='unchanged finger_angle_statistics.secondary_conditions (pingouin rm_anova correction=auto, ng2; paired t, Bonferroni x6, simultaneous t CI)',
        status=status, records=len(records), valid_trials=len(metrics), failed_trials=len(failures),
        included_subjects=included, excluded_subjects=[a['subject'] for a in audit if a['status'] != 'INCLUDED'],
        code=dict(module=sha(UNIT/'tools/finger_p_mcp_angle.py'), run=sha(UNIT/'tools/finger_p_mcp_run.py'),
                  tests=sha(UNIT/'tests/test_finger_p_mcp_angle.py')),
        limitations=[
            'Unsigned 3D angle mixes MCP flexion/extension and ab/adduction; not a joint-coordinate-system angle.',
            'Metacarpal direction proxied by wrist-midpoint -> P1 line, not a fifth-metacarpal marker; wrist '
            'deviation/forearm rotation and marker placement change the proxy.',
            'P2 marker anatomical location (PIP vs proximal-phalanx surface) as labelled in capture; not re-verified.',
            'Mixed Vicon (100 Hz) and Cortex (200 Hz) systems; same filter cutoff and 20 s window.',
            'Skin-marker soft-tissue artefact; no static-pose offset removal.',
            'Exploratory reanalysis of data already viewed; no causal claim.'],
        provenance=provenance(), method_judge='PROVISIONAL_NOT_PROMOTED', causal_claim=False))
    return stat, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--preflight-seal', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    root = a.root.absolute()
    try:
        out = new_archive(root, a.output)
    except Exception:
        print('REJECTED_BEFORE_START')
        return 2
    try:
        result = execute(root, a.preflight_seal, out)
        finish(root, out, a.preflight_seal, *result)
        digest = seal(out)
        print('PMCP_STAGE_SEALED', digest)
        return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_PMCP_STAGE')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
