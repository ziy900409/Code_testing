"""Synthetic integration: all task branches, snapshots, report targets and independent models."""
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from performance_motion_run import model_runs, comparisons_and_repeats, save, calculate_motion
from performance_motion_validate import model_oracle
from reproduction_io import load
from performance_motion_report import report
from test_performance_motion import synthetic_frame


class PerformancePipelineTests(unittest.TestCase):
    def test_numeric_branches_oracles_and_missing_heading(self):
        config = load(Path(__file__).resolve().parents[1]/'verification/performance_four_tasks/analysis_config.json')
        frames = []
        for task in config['tasks']:
            f = synthetic_frame(); f['task'] = task
            if task == 'GridShot': f = f[f.capture_trial == 1].copy()
            if task not in ('LargeFlick','SmallFlick'): f['hittcount'] = np.nan
            frames.append(f)
        frame = pd.concat(frames, ignore_index=True)
        frame['mr_angle_mean'] = 30.
        frame.loc[(frame.subject == 'synthetic_0') & (frame.condition == 'HS'), 'heading_area'] = np.nan
        manifest = dict(scores=frame.to_dict('records'), expected_trials={'LargeFlick':3, 'SmallFlick':3, 'SmallTrack':3, 'GridShot':1})
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            models = model_runs(out, frame, config)
            comparisons_and_repeats(out, frame, manifest, config)
            self.assertEqual(len(models), 20)
            for m in models:
                oracle, subset = model_oracle(frame[frame.task == m['task']], m['outcome'], m['metric'], family=m['family'])
                self.assertEqual(oracle is not None, m['status'] == 'ESTIMATED')
                if oracle:
                    np.testing.assert_allclose(m['covariance'], oracle['covariance'], rtol=1e-9, atol=1e-8)
            contrasts = load(out/'contrasts.json')
            self.assertEqual(len(contrasts), (12+18+24)*2)
            grid = [r for r in load(out/'repeatability.json') if r['task'] == 'GridShot']
            self.assertTrue(all(r['sd'] is None and r['status'] == 'NOT_ESTIMABLE_NO_REPEATS' for r in grid))
            score_pairs = [r['n_pairs'] for r in contrasts if r['task'] == 'LargeFlick' and r['metric'] == 'Score' and r['comparator'] == 'HS']
            heading_pairs = [r['n_pairs'] for r in contrasts if r['task'] == 'LargeFlick' and r['metric'] == 'heading_area' and r['comparator'] == 'HS']
            self.assertEqual(score_pairs, [8, 8])
            self.assertEqual(heading_pairs, [7, 7])

    def test_score_and_angle_survive_heading_rejection(self):
        job = dict(subject='synthetic',system='Vicon',task='LargeFlick',condition='B',
            capture_trial=1,staging_trial=None,job_id='synthetic_job',trial='synthetic_job',
            path='synthetic.c3d',sha256='synthetic_hash',fs=50.,source_unit='mm',length_to_mm=1.,
            raw_indices=[0,1000],start_1based=1,analysis_seconds=20,
            heading_area_reason='HEADING_MARKER_MISSING_OR_AMBIGUOUS',mr_angle_sd_indices=[0,1,2,3],
            prior_angle=dict(mean_angle=45.,sd_angle=3.),
            score_evidence=dict(Score=42.,accuracy=80.,hittcount=100.,score_trial=1,score_source=None))
        with tempfile.TemporaryDirectory() as name:
            with patch('performance_motion_run.point_data', side_effect=AssertionError('Heading must not read absent markers')):
                f = calculate_motion(Path(name), Path(name), {'jobs':[job]})
            self.assertEqual(f.Score.iloc[0], 42.)
            self.assertEqual(f.mr_angle_sd.iloc[0], 3.)
            self.assertTrue(pd.isna(f.heading_area.iloc[0]))


if __name__ == '__main__': unittest.main()
