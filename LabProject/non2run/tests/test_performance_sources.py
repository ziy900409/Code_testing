"""Independent ezc3d extraction oracle for the point-only mapped reader."""
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np
import ezc3d

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from performance_motion_sources import point_data


class PerformanceSourceTests(unittest.TestCase):
    def test_native_labels_points_clock_and_validity_against_ezc3d(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'synthetic_points.c3d'
            c = ezc3d.c3d()
            c['parameters']['POINT']['RATE']['value'] = [100.]
            c['parameters']['POINT']['LABELS']['value'] = ['M1','M2','M3','R.M.Finger1']
            c['parameters']['POINT']['UNITS']['value'] = ['mm']
            c['parameters']['ANALOG']['RATE']['value'] = [1000.]
            c['parameters']['ANALOG']['LABELS']['value'] = ['synthetic_analog']
            p = np.ones((4,4,20)); p[:3] = np.arange(240).reshape(3,4,20)/8
            c['data']['points'] = p
            c['data']['analogs'] = np.zeros((1,1,200))
            c.write(str(path))
            oracle = ezc3d.c3d(str(path))
            actual, residual, metadata = point_data(path)
            np.testing.assert_array_equal(actual, oracle['data']['points'][:3].transpose(2,1,0))
            np.testing.assert_array_equal(residual >= 0, oracle['data']['meta_points']['residuals'][0].T >= 0)
            self.assertEqual(metadata['labels'], list(oracle['parameters']['POINT']['LABELS']['value']))
            self.assertEqual(metadata['fs'], 100.)
            self.assertEqual(metadata['length_to_mm'], 1.)
            self.assertEqual(metadata['frames'], 20)


if __name__ == '__main__': unittest.main()
