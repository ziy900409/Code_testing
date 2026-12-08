"""Analytic trajectories. Every precision/noise setting here is synthetic."""
import copy
import numpy as np
from checks import fixture, reference, metadata, CONFIG


def build():
    cases = []
    patterns = dict(stationary=[(0, 4, 0)], slow=[(0, 4, .5)], fast=[(0, 4, 60)],
        switch=[(0, 1, 0), (1, 2, 10), (2, 3, 0), (3, 4, 30)],
        short=[(0, .5, 0), (.5, .59, 10), (.59, 1, 0), (1, 1.10, 10),
               (1.10, 1.5, 0), (1.5, 2, 10), (2, 2.04, 0), (2.04, 2.5, 10),
               (2.5, 2.55, 0), (2.55, 3, 10), (3, 4, 0)],
        equal=[(0, 4, 5)])
    for fs in CONFIG['fs_synthetic']:
        for label, pattern in patterns.items():
            p, r, lo, hi = fixture(fs, velocity=0)
            t = np.arange(len(p))/fs-lo/fs
            for start, end, speed in pattern:
                p[:, :, 0] += (speed*np.clip(t-start, 0, end-start))[:, None]
            ref = reference(fs, lo, hi)
            ref.update(time_resolution_s=0., sync_uncertainty_s=0., speed_uncertainty_mm_s=0.)
            ref['segments'] = [dict(start_s=lo/fs+start-(.01 if start == 0 else 0),
                end_s=lo/fs+end+(.01 if end == 4 else 0), speed_mm_s=speed,
                stationary_confirmed=speed == 0, displacement_confirmed=speed > 0) for start, end, speed in pattern]
            ref['scenarios'] = [label]
            cases.append(dict(name=f'{label}_{fs}_ideal', points=p, residual=r,
                meta=metadata(fs, lo, hi), reference=ref, quality='ideal'))
        for noise in ('independent', 'common'):
            base = next(c for c in cases if c['name'] == f'stationary_{fs}_ideal')
            case = copy.deepcopy(base); case['name'] = f'stationary_{fs}_{noise}';case['quality'] = noise
            shape = case['points'].shape if noise == 'independent' else (len(case['points']), 1, 3)
            case['points'] += np.random.default_rng(731).normal(0, .1, shape)
            cases.append(case)
    return cases
