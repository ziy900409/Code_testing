"""Analytical fixtures only. Acceptance criteria precede the implementation."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import timing


class TimingTests(unittest.TestCase):
    def test_nonzero_first_frame(self):
        a = timing.SampleAxis.from_header(dict(frame_rate=100, first_frame=250, last_frame=349), 100)
        np.testing.assert_allclose(a.times(), np.arange(100) / 100, atol=1e-15)
        self.assertEqual(a.frame_index(257, 'ezc3d_frame'), 7)
        self.assertEqual(a.frame_index(258, 'c3d_label'), 7)
        self.assertEqual(a.frame_index(7, 'relative_index'), 7)
        with self.assertRaises(ValueError):
            timing.SampleAxis.from_header(dict(frame_rate=100, first_frame=250, last_frame=350), 100)

    def test_frame_convention_writer_roundtrip(self):
        import ezc3d
        import struct
        c = ezc3d.c3d()
        c['parameters']['POINT']['RATE']['value'] = [100.0]
        c['parameters']['POINT']['LABELS']['value'] = ['synthetic_marker']
        c['data']['points'] = np.ones((4, 1, 100))
        c['header']['points']['first_frame'] = 250
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'synthetic.c3d'
            c.write(str(p))
            reread = ezc3d.c3d(str(p))
            raw_first, raw_last = struct.unpack('<HH', p.read_bytes()[6:10])
            h = reread['header']['points']
            self.assertEqual(raw_first, h['first_frame'] + 1)
            self.assertEqual(raw_last, h['last_frame'] + 1)
            a = timing.SampleAxis.from_header(h, 100)
            self.assertEqual(a.frame_index(raw_first + 7, 'c3d_label'), 7)

    def test_half_open_boundaries_and_independent_mask(self):
        a = timing.SampleAxis(100, 100)
        self.assertEqual(timing.interval(a, .2, .5), (20, 50))
        self.assertEqual(timing.interval(a, 0, 1), (0, 100))
        self.assertEqual(timing.interval(a, .201, .509), (21, 51))
        for start, stop in [(.2,.5), (.201,.509), (0,1)]:
            lo, hi = timing.interval(a, start, stop)
            np.testing.assert_array_equal(np.arange(lo, hi), np.flatnonzero((a.times() >= start) & (a.times() < stop)))

    def test_invalid_inputs_do_not_clip(self):
        a = timing.SampleAxis(100, 100)
        for start, stop in [(-.01,.5), (0,1.01), (.2,.2), (.4,.3), (np.nan,.5)]:
            with self.assertRaises(ValueError): timing.interval(a, start, stop)
        for args in [(0,10), (-1,10), (100,0), (100,3.5), (np.inf,10)]:
            with self.assertRaises(ValueError): timing.SampleAxis(*args)
        for frame in [7.2, -1, 100, np.nan]:
            with self.assertRaises(ValueError): a.frame_index(frame, 'relative_index')
        with self.assertRaises(ValueError): a.frame_index(2, 'unknown')

    def test_offset_and_noninteger_rate_ratio(self):
        m = timing.SampleAxis(120, 360, first=900)
        e = timing.SampleAxis(2000, 6000)
        result = timing.synchronize(m, e, 1.25, .4, 1.5, 2)
        self.assertEqual(result['motion_slice'], [180, 240])
        self.assertEqual(result['emg_slice'], [1300, 2300])
        self.assertAlmostEqual(result['emg_fractional_indices'][0], 1300)
        self.assertAlmostEqual(result['emg_fractional_indices'][1], 1316 + 2/3)
        self.assertLessEqual(result['max_nearest_error_s'], .5/2000 + 1e-12)
        with self.assertRaises(ValueError): timing.synchronize(m,e,1.25,.4,0,.5)
        # A slower EMG clock may round the final point onto the excluded right edge.
        with self.assertRaises(ValueError):
            timing.synchronize(timing.SampleAxis(2000,2000),timing.SampleAxis(100,100),0,0,0,.1)

    def test_clock_origin_and_nonfinite_internal_data(self):
        ts = 2.3 + np.arange(1000)/1200
        a, qc = timing.clock_axis(ts)
        self.assertAlmostEqual(a.rate, 1200, places=7)
        self.assertAlmostEqual(a.t0, 2.3)
        for bad in [np.array([0, .01, .01]), np.array([0, .01, np.nan]), np.array([0,.01,.03])]:
            with self.assertRaises(ValueError): timing.clock_axis(bad)

    def test_resampling_frequency_origin_and_impulse(self):
        a = timing.SampleAxis(1200, 2400, t0=2.3)
        x = np.sin(2*np.pi*7*np.arange(a.count)/a.rate)
        y, b, info = timing.resample_stream(x, a, 2000)
        self.assertEqual(len(y), 4000)
        self.assertAlmostEqual(b.rate, 2000)
        self.assertEqual(b.t0, a.t0)
        # Fourier resampling is an independent algorithm; exclude polyphase edges.
        self.assertLess(np.max(np.abs(y[100:-100] - signal.resample(x,4000)[100:-100])), .003)
        pulse = np.zeros(2400); pulse[600] = 1
        yp, bp, _ = timing.resample_stream(pulse, a, 2000)
        self.assertEqual(int(np.argmax(yp)), 1000)
        self.assertAlmostEqual(bp.times()[1000], 2.8)
        yd, bd, _ = timing.resample_stream(y,b,1200)
        self.assertEqual(bd.rate,1200)
        self.assertLess(np.max(np.abs(yd[100:-100]-x[100:-100])), .004)

    def test_angular_frequency_and_known_rotation(self):
        from candidate import angular_adapter
        for fs in [100, 120, 200]:
            t = np.arange(fs*2)/fs
            # A small quadratic angle avoids quaternion sign transitions.
            theta = .2 + .1*t + .02*t*t
            rotations = Rotation.from_rotvec(np.column_stack([np.zeros_like(t),np.zeros_like(t),theta])).as_matrix().transpose(1,2,0)
            v,acc = angular_adapter(rotations, fs)
            np.testing.assert_allclose(v[10:-10,2], .1+.04*t[10:-10], atol=.002)
            np.testing.assert_allclose(acc[10:-10,2], .04, atol=.002)
            v2,a2 = angular_adapter(rotations, fs*2)
            np.testing.assert_allclose(v2,2*v,rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(a2,4*acc,rtol=1e-9,atol=1e-9)

    def test_angular_short_series_has_exact_time_count(self):
        from candidate import angular_adapter
        t = np.arange(7)/100
        r = Rotation.from_rotvec(np.column_stack([t*0,t*0,.2+.1*t])).as_matrix().transpose(1,2,0)
        try:
            v,a = angular_adapter(r,100)
        except ValueError:
            self.fail('Seven input samples must produce exactly seven derivative samples.')
        self.assertEqual(v.shape,(7,3))
        self.assertEqual(a.shape,(7,3))
        np.testing.assert_allclose(v[:,2],.1,atol=.002)

    def test_confirm_historical_reader_and_argument_override_defects(self):
        import ast
        import types
        import ezc3d
        import pandas as pd
        from candidate import blob
        src=ast.parse(blob('LabProject/function/gen_function_001.py').decode('utf-8-sig'))
        reader=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='read_c3d')
        ns={'ezc3d':ezc3d,'pd':pd,'np':np}
        exec(compile(ast.Module(body=[reader],type_ignores=[]),'<historical-reader>','exec'),ns)
        c=ezc3d.c3d();c['parameters']['POINT']['RATE']['value']=[100.0]
        c['parameters']['POINT']['LABELS']['value']=['synthetic_marker']
        c['parameters']['ANALOG']['RATE']['value']=[2000.0]
        c['parameters']['ANALOG']['LABELS']['value']=['synthetic_analog']
        c['data']['points']=np.ones((4,1,100));c['data']['analogs']=np.ones((1,1,2000))
        c['header']['points']['first_frame']=250
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'synthetic.c3d';c.write(str(p))
            h,data,ah,ad,_=ns['read_c3d'](str(p),method='cortex')
            corrected=timing.SampleAxis.from_header(h,100).times()
            self.assertGreater(np.max(np.abs(data.iloc[:,0].to_numpy()-corrected)),1)
            corrected_analog=timing.SampleAxis.from_header(ah,2000).times()
            self.assertGreater(np.max(np.abs(ad.iloc[:,0].to_numpy()-corrected_analog)),1)
        source=ast.parse(blob('LabProject/function/EMG_function.py').decode('utf-8-sig'))
        fn=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='EMG_processing')
        calls=[]
        class StopRead(Exception):pass
        def fake_read(path):calls.append(path);raise StopRead()
        ns={'pd':types.SimpleNamespace(read_csv=fake_read)}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<historical-emg>','exec'),ns)
        with self.assertRaises(StopRead):ns['EMG_processing']('synthetic_argument.csv')
        self.assertEqual(len(calls),1)
        self.assertNotEqual(calls[0],'synthetic_argument.csv')


if __name__ == '__main__': unittest.main()
