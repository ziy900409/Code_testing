"""Independent arithmetic oracles, all invented signals."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import signal

UNIT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(UNIT/'tools'))
from task_dispersion import marker_window, analyse_window, ellipse_geometry


class Checks(unittest.TestCase):
    def test_exact_raw_indices(self):
        points = np.zeros((250, 2, 3))
        w = marker_window(points, np.zeros((250, 2)), 10, 3, 20)
        self.assertEqual(w['raw_indices'], [2, 202])
        self.assertEqual(len(w['times']), 200)
        self.measurement = dict(raw_indices=w['raw_indices'], n=len(w['times']))

    def test_covariance_and_geometry_hand_answer(self):
        xy = [[2, 0], [-2, 0], [0, 1], [0, -1]]
        result = ellipse_geometry(xy, 2.45)
        np.testing.assert_allclose(result['eigenvalues'], [8/3, 2/3])
        self.assertAlmostEqual(result['geometric_area'], 2.45**2*np.pi*4/3)
        self.assertAlmostEqual(result['axis_ratio'], 2)
        self.measurement = dict(eigenvalues=result['eigenvalues'].tolist(), area=result['geometric_area'], ratio=result['axis_ratio'])

    def test_filter_ba_oracle_and_subtraction(self):
        t = np.arange(2300)/100
        points = np.zeros((2300, 2, 3))
        points[:, 0, 0] = 2*np.cos(2*np.pi*t) + .5*np.cos(2*np.pi*14*t)
        points[:, 0, 1] = np.sin(2*np.pi*t)
        points[:, 1, :] = [10, 5, 3]
        w = marker_window(points, np.zeros((2300, 2)), 100, 1, 20)
        config=dict(order=2,cutoff_hz=10/.802,padtype='odd',padlen=9)
        result = analyse_window(w,100,config,dict(area_factor=5.99,radius_factor=2.45))
        b,a=signal.butter(2,10/.802,fs=100,btype='lowpass')
        oracle=signal.filtfilt(b,a,w['raw'][:,0,0],padtype='odd',padlen=9)-10
        error=float(np.max(np.abs(result['xy'][:,0]-oracle)))
        self.assertLess(error,1e-10)
        self.assertAlmostEqual(result['geometric_area']/result['reported_area'],2.45**2/5.99)
        self.measurement=dict(max_ba_error=error, reported_area=result['reported_area'],geometry_area=result['geometric_area'])


if __name__=='__main__':unittest.main()
