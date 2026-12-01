"""Independent read-only re-computation of a sealed mouse-frame stage. No real defaults.

Deliberately different code paths from tools/mouse_frame_dispersion.py:
scipy butter(ba)+filtfilt, per-frame SVD Kabsch yaw, hand-written Gram-Schmidt, scalar fsum covariance,
pandas group means, statsmodels AnovaRM, hand-computed Greenhouse-Geisser epsilon and paired t.
"""
import argparse
from itertools import combinations
import math
from pathlib import Path
import sys
import traceback

import ezc3d
import numpy as np
import pandas as pd
from scipy import signal, stats
from statsmodels.stats.anova import AnovaRM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from reproduction_io import dump, load, new_archive, provenance, seal, sha, source, verify_archive  # archive plumbing only


def scalar_area(xy, factor):
    n = len(xy)
    mx = math.fsum(map(float, xy[:, 0])) / n
    my = math.fsum(map(float, xy[:, 1])) / n
    vx = math.fsum((float(v) - mx) ** 2 for v in xy[:, 0]) / (n - 1)
    vy = math.fsum((float(v) - my) ** 2 for v in xy[:, 1]) / (n - 1)
    cv = math.fsum((float(x) - mx) * (float(y) - my) for x, y in xy) / (n - 1)
    return factor * math.pi * math.sqrt(vx * vy - cv * cv), math.sqrt(math.sqrt(vx * vy - cv * cv))


def kabsch_yaw(mouse_xy):
    centered = mouse_xy - mouse_xy.mean(axis=1, keepdims=True)
    ref = centered[0]
    angles = np.empty(len(mouse_xy))
    for i, cur in enumerate(centered):
        u, _, vt = np.linalg.svd(ref.T @ cur)
        d = np.sign(np.linalg.det(vt.T @ u.T))
        r = vt.T @ np.diag([1, d]) @ u.T
        angles[i] = math.atan2(r[1, 0], r[0, 0])
    return np.unwrap(angles)


def gram_schmidt(m1, m2, m3, v):
    out = np.empty_like(v)
    nz = np.empty(len(v))
    for i in range(len(v)):
        a = m2[i] - m1[i]; a = a / math.sqrt(float(a @ a))
        b = m3[i] - m1[i]; b = b - (b @ a) * a; b = b / math.sqrt(float(b @ b))  # in-plane, orthogonal to a
        n = np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
        out[i] = [a @ v[i], n @ v[i], -(b @ v[i])]  # cluster_basis row 2 = a x n = -b
        nz[i] = abs(n[2])
    return out, nz


def gg_epsilon(matrix):
    k = matrix.shape[1]
    contrasts = np.linalg.qr(np.vstack([np.ones(k), np.eye(k)[:-1]]).T)[0][:, 1:]
    s = contrasts.T @ np.cov(matrix, rowvar=False, ddof=1) @ contrasts
    return float(np.trace(s) ** 2 / ((k - 1) * np.trace(s @ s)))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--input-seal-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    root = a.data_root.absolute()
    try:
        stage = source(root, str(a.input.absolute().relative_to(root)))
        out = new_archive(root, a.output)
    except Exception:
        print('REJECTED_BEFORE_START')
        return 2
    try:
        verify_archive(stage, a.input_seal_sha256)
        run = load(stage / 'run.json')
        batch = source(root, run['prior_batch']['path'])
        verify_archive(batch, run['prior_batch']['seal_sha256'])
        config = run['config']
        formal = {m['trial']: m for m in load(batch / 'trial_metrics.json')}
        rows = load(stage / 'trial_comparison.json')
        if len(rows) != len(formal):
            raise AssertionError('TRIAL_COUNT_DIFFERS_FROM_FORMAL')
        checks, independent = [], []
        for r in rows:
            src = r['source']
            path = source(root, src['path'])
            assert sha(path) == src['sha256'] == formal[r['trial']]['lineage']['sha256']
            c = ezc3d.c3d(str(path))
            lo, hi = r['raw_indices']
            idx = list(r['mouse_indices']) + [src['indices'][1]]
            assert idx[1] == src['indices'][0]
            raw = c['data']['points'][:3, idx, lo:hi].transpose(2, 1, 0).astype(float)
            del c
            fs = src['fs']
            assert hi - lo == round(20 * fs) and lo == src['start_1based'] - 1
            b, aa = signal.butter(config['filter']['order'], config['filter']['cutoff_hz'] / (fs / 2), btype='low', output='ba')
            filt = signal.filtfilt(b, aa, raw, axis=0, padtype=config['filter']['padtype'], padlen=config['filter']['padlen'])
            rel = filt[:, 1] - filt[:, 3]
            theta = kabsch_yaw(filt[:, :3, :2])
            c_, s_ = np.cos(theta), np.sin(theta)
            heading = np.column_stack([c_ * rel[:, 0] + s_ * rel[:, 1], -s_ * rel[:, 0] + c_ * rel[:, 1]])
            local, nz = gram_schmidt(filt[:, 0], filt[:, 1], filt[:, 2], rel)
            factor = config['ellipse']['area_factor']
            g_area, _ = scalar_area(rel[:, :2], factor)
            h_area, h_gsd = scalar_area(heading, factor)
            p_area, _ = scalar_area(local[:, [0, 2]], factor)
            with np.load(stage / 'trials' / r['trial'] / 'frames.npz') as z:
                np.testing.assert_array_equal(z['raw'], raw)
                # ba/filtfilt vs SOS/sosfiltfilt agree to rounding only; tolerances sized for that, far below signal SD (~0.6 mm).
                np.testing.assert_allclose(z['filtered'], filt, rtol=0, atol=1e-6)
                np.testing.assert_allclose(z['heading_theta'], theta, rtol=0, atol=1e-8)
                np.testing.assert_allclose(z['heading_xy'], heading, rtol=0, atol=1e-5)
                np.testing.assert_allclose(z['plane_xyz'], local, rtol=0, atol=1e-5)
            np.testing.assert_allclose(g_area, formal[r['trial']]['value'], rtol=1e-7)
            np.testing.assert_allclose(r['global_area'], g_area, rtol=1e-7)
            np.testing.assert_allclose(r['heading_area'], h_area, rtol=1e-5)
            np.testing.assert_allclose(r['plane_area'], p_area, rtol=1e-5)
            np.testing.assert_allclose(r['plane_normal_abs_z_median'], float(np.median(nz)), atol=1e-9)
            checks.append(dict(trial=r['trial'], source_hash=True, raw_bytes=True, filter_ba_vs_sos=True,
                               kabsch_yaw=True, gram_schmidt_plane=True, scalar_areas=True))
            independent.append(dict(subject=r['subject'], task=r['task'], condition=r['condition'], trial=r['trial'],
                                    global_area=g_area, heading_area=h_area, plane_area=p_area,
                                    heading_geometric_mean_sd_mm=h_gsd, yaw_sd_deg=float(np.degrees(np.std(theta, ddof=1)))))
        frame = pd.DataFrame(independent)
        frame.to_csv(out / 'independent_trials.csv', index=False, encoding='utf-8-sig')
        stat_checks = []
        for s in load(stage / 'statistics.json'):
            if not s['status'].startswith('SUCCESS'):
                stat_checks.append(dict(task=s['task'], family=s['family'], status=s['status'], checked='blocked status only'))
                continue
            part = frame[frame.task == s['task']]
            means = part.groupby(['subject', 'condition'])[s['family'] + '_area'].mean().unstack()[['I', 'B', 'HS', 'DA']]
            table = load(stage / s['task'] / s['family'] / 'subject_condition.json')
            assert list(means.index) == table['subjects']
            np.testing.assert_allclose(means.values, np.asarray(table['matrix']), rtol=1e-7)
            long = means.reset_index().melt(id_vars='subject', var_name='condition', value_name='value')
            res = AnovaRM(long, 'value', 'subject', within=['condition']).fit().anova_table
            effect = s['anova']['table'][0]
            np.testing.assert_allclose(res['F Value'].iloc[0], effect['F'], rtol=1e-7)
            np.testing.assert_allclose(res['Pr > F'].iloc[0], effect['p-unc'], rtol=1e-6)
            np.testing.assert_allclose(gg_epsilon(means.values), effect['eps'], rtol=1e-7)
            for c in s['contrasts']:
                d = means[c['A']].values - means[c['B']].values
                t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
                pv = 2 * stats.t.sf(abs(t), len(d) - 1)
                np.testing.assert_allclose([t, pv, min(1, 6 * pv)], [c['t'], c['p_unc'], c['p_bonf']], rtol=1e-7)
            stat_checks.append(dict(task=s['task'], family=s['family'], status=s['status'], subject_means=True,
                                    anova_F_p=True, gg_epsilon=True, paired_t_bonferroni=True))
        verify_archive(stage, a.input_seal_sha256)
        dump(out / 'CHECKS.json', dict(trials=checks, statistics=stat_checks))
        dump(out / 'run.json', dict(provenance=provenance(), input=dict(path=stage.relative_to(root).as_posix(),
             seal_sha256=a.input_seal_sha256), trials_checked=len(checks), all_passed=True,
             method_judge='PROVISIONAL_DIAGNOSTIC_ONLY'))
        seal(out)
        print('INDEPENDENT_MOUSE_FRAME_CHECK_SEALED')
        return 0
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_INDEPENDENT_CHECK')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
