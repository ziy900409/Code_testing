"""Independent re-computation of a sealed heading-analysis stage. No real defaults.

Different code paths: Horn quaternion rigid fill, ba/filtfilt, SVD Kabsch yaw and scalar areas (shared with the
mouse_frame_dispersion independent checker), pandas means, statsmodels AnovaRM, hand GG epsilon, paired t and
Cousineau-Morey intervals.
"""
import argparse
import importlib.util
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

spec = importlib.util.spec_from_file_location('mf_verify', HERE.parent / 'mouse_frame_dispersion' / 'verify_real.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)
CONDITIONS = ['I', 'B', 'HS', 'DA']


def horn_rotation(template, current):
    t = template - template.mean(axis=0)
    a = current - current.mean(axis=0)
    m = t.T @ a
    sxx, sxy, sxz, syx, syy, syz, szx, szy, szz = m.ravel()
    n = np.array([[sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
                  [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
                  [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
                  [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz]])
    w, v = np.linalg.eigh(n)
    q0, qx, qy, qz = v[:, np.argmax(w)]
    return np.array([[q0*q0+qx*qx-qy*qy-qz*qz, 2*(qx*qy-q0*qz), 2*(qx*qz+q0*qy)],
                     [2*(qy*qx+q0*qz), q0*q0-qx*qx+qy*qy-qz*qz, 2*(qy*qz-q0*qx)],
                     [2*(qz*qx-q0*qy), 2*(qz*qy+q0*qx), q0*q0-qx*qx-qy*qy+qz*qz]])


def horn_fill(target, anchors, invalid):
    valid = np.flatnonzero(~invalid)
    template = anchors[valid[0]]
    poses = [(horn_rotation(template, anchors[i]), anchors[i].mean(axis=0)) for i in range(len(anchors))]
    local = np.mean([poses[i][0].T @ (target[i] - poses[i][1]) for i in valid], axis=0)
    out = target.copy()
    for i in np.flatnonzero(invalid):
        out[i] = poses[i][0] @ local + poses[i][1]
    return out


def heading_area(points4, fs, config):
    b, a = signal.butter(config['filter']['order'], config['filter']['cutoff_hz'] / (fs / 2), btype='low', output='ba')
    f = signal.filtfilt(b, a, points4, axis=0, padtype=config['filter']['padtype'], padlen=config['filter']['padlen'])
    rel = f[:, 1] - f[:, 3]
    theta = mf.kabsch_yaw(f[:, :3, :2])
    c, s = np.cos(theta), np.sin(theta)
    xy = np.column_stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]])
    return mf.scalar_area(xy, config['ellipse']['area_factor'])[0]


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
        prior = source(root, run['prior_stage']['path'])
        verify_archive(prior, run['prior_stage']['seal_sha256'])
        config = run['config']
        prior_area = {r['trial']: r['heading_area'] for r in load(prior / 'trial_comparison.json')}
        rows = load(stage / 'trials.json')
        checks, noise_checked = [], 0
        for r in rows:
            lin = r['lineage']
            path = source(root, lin['path'])
            assert sha(path) == lin['sha256']
            lo, hi = r['raw_indices']
            fs = lin['fs']
            entry = dict(trial=r['trial'], filled=r['filled'])
            if not r['filled']:
                np.testing.assert_allclose(r['heading_area'], prior_area[r['trial']], rtol=1e-12)
                entry['matches_independently_checked_prior_stage'] = True
            need_noise = r['noise_floor_area'] is not None
            if r['filled'] or need_noise:
                c = ezc3d.c3d(str(path))
                pts = c['data']['points'][:3, lin['indices'], lo:hi].transpose(2, 1, 0).astype(float)
                res = c['data']['meta_points']['residuals'][0, lin['indices'], lo:hi].T
                del c
                if r['filled']:
                    bad = ~np.isfinite(pts[:, 1]).all(axis=1) | ~np.isfinite(res[:, 1]) | (res[:, 1] < 0)
                    assert bad.sum() == r['fill']['filled_frames']
                    pts[:, 1] = horn_fill(pts[:, 1], pts[:, [0, 2, 4]], bad)
                    with np.load(stage / 'trials' / r['trial'] / 'heading.npz') as z:
                        np.testing.assert_allclose(z['raw'][:, 1], pts[:, 1], atol=1e-8)
                    np.testing.assert_allclose(heading_area(pts[:, :4], fs, config), r['heading_area'], rtol=1e-5)
                    entry['horn_fill_and_area'] = True
                if need_noise:
                    np.testing.assert_allclose(heading_area(pts[:, [0, 1, 2, 4]], fs, config), r['noise_floor_area'], rtol=1e-4, atol=1e-6)
                    entry['noise_floor'] = True
                    noise_checked += 1
            checks.append(entry)
        frame = pd.DataFrame(rows)
        for task, value in run['noise_floor_p95'].items():
            v = frame[(frame.task == task) & ~frame.filled & frame.noise_floor_area.notna()].noise_floor_area
            np.testing.assert_allclose(np.quantile(v, .95), value, rtol=1e-12)
        stat_checks = []
        for summary in load(stage / 'statistics_summary.json'):
            task = summary['task']
            name = {'Primary': 'primary', 'Sensitivity: available': 'available_trials',
                    'Sensitivity: exclude': 'exclude_S10', 'Sensitivity: mean of log': 'log_area'}
            key = next(v for k, v in name.items() if summary['analysis'].startswith(k))
            part = frame[frame.task == task].copy()
            if key == 'available_trials':
                part = part[~part.filled]
            if key == 'exclude_S10':
                part = part[part.subject != 'Cortex:S10']
            part['v'] = np.log(part.heading_area) if key == 'log_area' else part.heading_area
            means = part.groupby(['subject', 'condition']).v.mean().unstack()[CONDITIONS]
            table = load(stage / task / key / 'table.json')
            np.testing.assert_allclose(means.values, np.asarray(table['matrix']), rtol=1e-10)
            long = means.reset_index().melt(id_vars='subject', var_name='condition', value_name='value')
            res = AnovaRM(long, 'value', 'subject', within=['condition']).fit().anova_table
            anova = load(stage / task / key / 'anova.json')['table'][0]
            np.testing.assert_allclose([res['F Value'].iloc[0], res['Pr > F'].iloc[0], mf.gg_epsilon(means.values)],
                                       [anova['F'], anova['p-unc'], anova['eps']], rtol=1e-6)
            for c in load(stage / task / key / 'contrasts.json'):
                d = means[c['A']].values - means[c['B']].values
                t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
                pv = 2 * stats.t.sf(abs(t), len(d) - 1)
                q = stats.t.ppf(1 - .05 / 6 / 2, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
                np.testing.assert_allclose([t, pv, min(1, 6 * pv), d.mean() - q, d.mean() + q],
                                           [c['t'], c['p_unc'], c['p_bonf'], *c['simultaneous_ci']], rtol=1e-7)
            m = means.values
            norm = m - m.mean(axis=1, keepdims=True) + m.mean()
            half = stats.t.ppf(.975, len(m) - 1) * norm.std(axis=0, ddof=1) * math.sqrt(4 / 3) / math.sqrt(len(m))
            desc = load(stage / task / key / 'describe.json')
            np.testing.assert_allclose([d['cm_ci_high'] - d['mean'] for d in desc], half, rtol=1e-9)
            stat_checks.append(dict(task=task, analysis=key, subject_means=True, anova_F_p_eps=True,
                                    paired_t_bonferroni_ci=True, cousineau_morey=True))
        verify_archive(stage, a.input_seal_sha256)
        dump(out / 'CHECKS.json', dict(trials=checks, noise_floor_trials_checked=noise_checked, statistics=stat_checks))
        dump(out / 'run.json', dict(provenance=provenance(), input=dict(path=stage.relative_to(root).as_posix(),
             seal_sha256=a.input_seal_sha256), trials_checked=len(checks), all_passed=True))
        seal(out)
        print('INDEPENDENT_HEADING_CHECK_SEALED')
        return 0
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_INDEPENDENT_CHECK')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
