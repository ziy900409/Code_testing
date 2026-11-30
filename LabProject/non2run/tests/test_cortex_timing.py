"""Analytic synthetic clocks only. Expected rows use observed-time boolean oracles."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from timing import SampleAxis
import cortex_timing as ct
import timing_probe as probe
from timing_evidence import verify_cortex_csv, read_rows


def pulse_signal(*spans):
    x = np.tile([-.01, .01], 500)
    for a, b in spans:
        x[a:b] = 5
    return x


class CortexTimingTests(unittest.TestCase):
    def setUp(self):
        self.motion = SampleAxis(100, 1000, first=248)
        self.analog = SampleAxis(2000, 20000, first=4960)

    def test_start_one_nonzero_header_and_distinct_trigger(self):
        w = ct.task_window(self.motion, 1, .2, 1500, self.analog)
        self.assertEqual(w['motion_start_index'], 0)
        self.assertEqual(w['motion_interval_s'], [0, .2])
        self.assertEqual(w['emg_interval_s'], [-.75, -.55])
        w = ct.task_window(self.motion, 201, .2, 1500, self.analog)
        self.assertEqual(w['motion_slice'], [200, 220])
        self.assertEqual(w['emg_interval_s'], [1.25, 1.45])
        self.assertEqual(w['trigger_time_s'], .75)

    def test_invalid_stage_and_motion_coverage(self):
        for start in [0, -1, 1.5, 1001, np.nan]:
            with self.subTest(start=start), self.assertRaises(ValueError):
                ct.task_window(self.motion, start, .1, 1500, self.analog)
        for seconds in [0, -.1, np.inf, 20]:
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                ct.task_window(self.motion, 201, seconds, 1500, self.analog)

    def test_half_open_exact_boundary_and_zero_signal_not_trimmed(self):
        ts = np.arange(101)/100
        local = ct.timestamp_window(ts, np.zeros(len(ts)), .2, .5)
        self.assertEqual(local['emg_slice'], [20, 50])
        self.assertEqual(local['support_rows'], [20, 51])
        self.assertEqual(ct.timestamp_window(ts[:100], ts[:100], .9, 1)['emg_slice'], [90, 100])

    def test_negative_origin_and_outside_support_fail(self):
        ts = .1+np.arange(101)/100
        for a, b in [(-.01, .1), (0, .2), (.9, 1.2), (.2, .2)]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                ct.timestamp_window(ts, ts, a, b)

    def test_per_channel_noninteger_rates_origins_and_common_event(self):
        w = ct.task_window(self.motion, 251, .2, 1500, self.analog)
        counts = []
        for rate, origin, pad in [(1200, .1, 3), (1370.5, .23, 7), (2222.2222, .05, 1)]:
            ts = np.r_[np.full(pad, np.nan), origin+np.arange(int(rate*4))/rate]
            y = np.zeros(len(ts))
            local = ct.timestamp_window(ts, y, *w['emg_interval_s'])
            expected = np.flatnonzero((ts >= 1.75) & (ts < 1.95))
            self.assertEqual(local['emg_slice'], [int(expected[0]), int(expected[-1])+1])
            self.assertAlmostEqual(local['rate_hz'], rate, places=6)
            rows = ct.observed_mapping(self.motion, w, ts, local, 'synthetic')
            self.assertEqual(len(rows), 20)
            for row in rows:
                brute = min(expected, key=lambda k: (abs(ts[k]-row['mapped_emg_time_s']), k))
                self.assertEqual(row['emg_raw_row'], brute)
                self.assertEqual(row['emg_csv_line'], brute+2)
                self.assertAlmostEqual(row['mapped_emg_time_s'], row['motion_time_s']-.75)
                self.assertEqual(row['motion_header_frame'], 248+row['motion_index'])
            self.assertEqual(rows[0]['mapped_emg_time_s'], 1.75)
            counts.append(len(expected))
        self.assertEqual(len(set(counts)), 3)

    def test_gap_before_window_does_not_compress_rows_or_rate(self):
        ts = np.arange(1001)/100
        ts[5:10] = np.nan
        y = np.zeros(len(ts))
        d = ct.clock_diagnostics(ts, y, [str(t) for t in ts])
        self.assertEqual(d['internal_missing_rows'], list(range(5, 10)))
        self.assertEqual(d['endpoint_row_rate_hz'], 100)
        self.assertEqual(d['full_clock_status'], 'blocked_internal_missing')
        w = ct.task_window(self.motion, 201, .2, 0, self.analog)
        local = ct.timestamp_window(ts, y, *w['emg_interval_s'])
        self.assertEqual(local['emg_slice'], [200, 220])
        rows = ct.observed_mapping(self.motion, w, ts, local, 'synthetic')
        self.assertEqual(rows[0]['emg_raw_row'], 200)

    def test_missing_duplicate_backward_nonuniform_and_signal_fail_local(self):
        base = np.arange(1001)/100
        for kind in ['missing', 'duplicate', 'backward', 'jump', 'signal']:
            ts, y = base.copy(), np.zeros(len(base))
            if kind == 'missing': ts[40] = np.nan
            if kind == 'duplicate': ts[40] = ts[39]
            if kind == 'backward': ts[40] = ts[39]-.01
            if kind == 'jump': ts[40] += .002
            if kind == 'signal': y[40] = np.nan
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                ct.timestamp_window(ts, y, .2, .5)

    def test_quantized_export_does_not_prove_full_clock(self):
        ts = np.arange(10001)/2137
        raw = [f'{t:.4f}' for t in ts]
        observed = np.array(raw, float)
        d = ct.clock_diagnostics(observed, np.zeros(len(ts)), raw)
        self.assertEqual(d['full_clock_status'], 'blocked_nonuniform_clock')
        self.assertEqual(d['rounding_envelope_status'], 'compatible_possible_not_proven')
        self.assertEqual(d['duplicate_adjacent_rows'], [])
        self.assertAlmostEqual(ct.decimal_quantum('1.20e-3'), .00001)
        self.assertTrue(np.isnan(ct.decimal_quantum('missing')))

    def test_padding_first_time_and_local_scope_are_retained(self):
        ts = np.r_[[np.nan]*3, .3+np.arange(1000)/100, [np.nan]*5]
        y = np.zeros(len(ts))
        d = ct.clock_diagnostics(ts, y, [str(t) for t in ts])
        self.assertEqual(d['first_valid_row'], 3)
        self.assertEqual(d['first_valid_time_s'], .3)
        self.assertEqual(d['trailing_missing_timestamps'], 5)
        self.assertEqual(d['trailing_finite_signal_rows'], 5)
        local = ct.timestamp_window(ts, y, 1, 2)
        self.assertFalse(local['full_clock_verified'])
        self.assertEqual(local['emg_slice'], [73, 173])
        self.assertEqual(ct.timestamp_window(ts, y, .3, .5)['emg_slice'], [3, 23])
        self.assertEqual(ct.timestamp_window(ts, y, 10.2, 10.3)['emg_slice'], [993, 1003])

    def test_trigger_unique_noise_and_short_spike(self):
        x = pulse_signal((150, 152), (300, 350))
        d = ct.trigger_diagnostics(x, 2000)
        self.assertEqual(d['selected_index'], 300)
        self.assertEqual(d['candidates'][0]['onset_s'], .15)
        self.assertEqual(d['candidates'][0]['end_index_inclusive'], 349)
        self.assertIn([150, 152], d['short_rejected_runs'])
        self.assertTrue(d['sensitivity_same_onset'])
        self.assertEqual(d['parameter_status'], 'provisional')

    def test_trigger_absent_multiple_baseline_and_degenerate(self):
        cases = [(pulse_signal(), 'blocked_no_onset'),
                 (pulse_signal((200, 230), (500, 550)), 'blocked_multiple_onsets'),
                 (pulse_signal((0, 70), (300, 350)), 'blocked_degenerate_threshold'),
                 (pulse_signal((300, 350))-1, 'blocked_baseline_abnormal'),
                 (np.zeros(1000), 'blocked_degenerate_threshold')]
        for x, expected in cases:
            with self.subTest(expected=expected):
                d = ct.trigger_diagnostics(x, 1000)
                self.assertEqual(d['status'], expected)
                self.assertIsNone(d['selected_index'])
        multiple = ct.trigger_diagnostics(cases[1][0], 1000)
        self.assertEqual(len(multiple['candidates']), 2)
        self.assertTrue(ct.trigger_diagnostics(cases[2][0], 1000)['baseline_abnormal'])
        x = pulse_signal(); x[20] = np.nan
        self.assertEqual(ct.trigger_diagnostics(x, 1000)['status'], 'blocked_invalid_trigger')

    def test_entry_keeps_failed_channels_and_raw_window_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); out = root/'out'; out.mkdir()
            ts = np.arange(10001)/1000
            bad = ts.copy(); bad[1800] = np.nan
            pd.DataFrame({'time_a': ts, 'a EMG': np.zeros(len(ts)),
                          'time_b': bad, 'b EMG': np.zeros(len(ts))}).to_csv(root/'synthetic.csv', index=False)
            trigger = pulse_signal((300, 350))
            trial = {'sources': {'emg': 'synthetic.csv'}, 'staging': {'start_frame': '201'}}
            report, pairs = probe.cortex_probe(root, trial, .2, self.motion,
                SampleAxis(1000, len(trigger), first=987), trigger, out)
            clocks = report['emg_clocks']
            self.assertEqual(len(clocks), 2)
            self.assertEqual(clocks[0]['local_window_status'], 'passed_local_observed_timestamps_only')
            self.assertEqual(clocks[1]['local_window_status'], 'blocked_clock_or_coverage')
            self.assertEqual(report['confirmed_window']['emg_interval_s'], [1.7, 1.9])
            self.assertEqual(len(pairs), 20)
            self.assertEqual(pairs[0]['emg_raw_row'], 1700)
            self.assertTrue((out/'cortex_trigger_samples.csv').is_file())
            saved = pd.read_csv(out/'cortex_emg_window_samples.csv')
            self.assertEqual(set(saved['channel']), {'a EMG', 'b EMG'})
            self.assertTrue((saved['emg_raw_row'] == 1800).any())
            report.update(source_chain=trial, motion_axis={'rate': self.motion.rate},
                          analog_axis={'rate': 1000}, half_open_window_seconds=.2)
            checked = verify_cortex_csv(root, report, pairs, read_rows(out/'cortex_emg_window_samples.csv'))
            self.assertEqual(checked['status'], 'passed')
            self.assertEqual(checked['channels'][1]['status'], 'blocked_preserved')
            tampered = read_rows(out/'cortex_emg_window_samples.csv')
            tampered[0]['timestamp_raw'] = '999'
            with self.assertRaises(AssertionError):
                verify_cortex_csv(root, report, pairs, tampered)


if __name__ == '__main__':
    unittest.main()
