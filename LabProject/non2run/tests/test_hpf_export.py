"""Small synthetic HPF byte fixtures; no laboratory extracts."""
from pathlib import Path
import contextlib
import csv
import io
import json
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from hpf_export import decode_hpf, numeric_tokens, compare_export
import clock_export_probe as probe
from timing_probe import snapshots
from repro_audit import sha256


def make_chunk(kind, payload):
    size = 16+len(payload)
    return struct.pack('<IIq', kind, 0, size)+payload


def synthetic_hpf(blocks=None, indices=(1, 0), rates=(777.7, 1234.5), **changes):
    root = ET.Element('ChannelInformationData')
    for j, name in enumerate(['synthetic_a EMG', 'synthetic_b EMG']):
        element = ET.SubElement(root, 'ChannelInformation')
        fields = {'Name': name, 'DataIndex': str(indices[j]), 'PerChannelSampleRate': str(rates[j]),
            'ChannelType': 'RandomDataChannel', 'DataType': 'Float', 'Unit': 'V',
            'AssignedTimeChannelIndex': '-1', 'InternalGain': '1', 'ExternalGain': '23',
            'StartTrigger': 'synthetic_start', 'StopTrigger': 'None'}
        fields.update(changes)
        for key, value in fields.items():
            ET.SubElement(element, key).text = value
    head = make_chunk(0x1000, struct.pack('<4sqq', b'datx', 0x10001, 0)+b'<HeaderInfoV1><Comments>synthetic</Comments></HeaderInfoV1>')
    info = make_chunk(0x2000, struct.pack('<ii', 3, 2)+ET.tostring(root))
    if blocks is None:
        blocks = [(0, [[1., -2.], [3., 0.]]), (2, [[0., np.nan, 4.], [-5., 6., 0.]])]
    result = head+info
    for start, vectors in blocks:
        offsets = [96, 144]
        payload = bytearray(200)
        struct.pack_into('<iqi', payload, 0, 3, start, 2)
        for j, vector in enumerate(vectors):
            raw = struct.pack('<'+'f'*len(vector), *vector)
            struct.pack_into('<ii', payload, 16+8*j, offsets[j], len(raw))
            payload[offsets[j]-16:offsets[j]-16+len(raw)] = raw
        result += make_chunk(0x3000, payload)
    return result


class HpfExportTests(unittest.TestCase):
    def test_permuted_data_index_explicit_offsets_blocks_and_zero_tail(self):
        report, arrays = decode_hpf(synthetic_hpf())
        np.testing.assert_array_equal(arrays['synthetic_a EMG'], [3., 0., -5., 6., 0.])
        np.testing.assert_array_equal(arrays['synthetic_b EMG'], [1., -2., 0., np.nan, 4.])
        self.assertEqual(report['data_blocks'][1]['data_start_index'], 2)
        self.assertEqual(report['channels'][0]['PerChannelSampleRate'], '777.7')
        self.assertEqual(report['channels'][1]['ExternalGain'], '23')
        self.assertEqual(report['header']['Comments'], 'synthetic')

    def test_unequal_single_block_does_not_clip_or_equalize_channels(self):
        _, arrays = decode_hpf(synthetic_hpf(blocks=[(0, [[1., 2.], [3., 4., 0.]])]))
        self.assertEqual(len(arrays['synthetic_a EMG']), 3)
        self.assertEqual(len(arrays['synthetic_b EMG']), 2)

    def test_sample_gap_and_overlap_rejected(self):
        for start in [1, 3]:
            with self.subTest(start=start), self.assertRaises(ValueError):
                decode_hpf(synthetic_hpf(blocks=[(0, [[1., 2.], [3., 4.]]), (start, [[5.], [6.]])]))

    def test_signature_version_truncation_and_xml_are_rejected(self):
        good = synthetic_hpf()
        corruptions = [good[:16]+b'xxxx'+good[20:], good[:20]+struct.pack('<q', 2)+good[28:],
            good[:-1], good+b'X', good.replace(b'</ChannelInformationData>', b'! /ChannelInformationData>'),
            good[:8]+struct.pack('<q', 0)+good[16:]]
        for i, blob in enumerate(corruptions):
            with self.subTest(i=i), self.assertRaises(ValueError):
                decode_hpf(blob)

    def test_unsupported_ambiguous_metadata_and_groups_fail(self):
        for kwargs in [{'DataType': 'Double'}, {'ChannelType': 'CalculatedTimeChannel'},
                       {'Name': 'duplicate'}, {'indices': (0, 0)}, {'rates': (0, 5)}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                decode_hpf(synthetic_hpf(**kwargs))
        blob = bytearray(synthetic_hpf())
        report, _ = decode_hpf(blob)
        info = next(c for c in report['chunks'] if c['kind'] == 0x2000)
        duplicate = bytes(blob[info['offset']:info['offset']+info['size']])
        with self.assertRaises(ValueError): decode_hpf(bytes(blob)+duplicate)
        block = report['data_blocks'][0]['file_offset']
        struct.pack_into('<i', blob, block+16, 8)
        with self.assertRaises(ValueError): decode_hpf(blob)

    def test_descriptor_extent_overlap_length_and_index_pointer_fail(self):
        good = synthetic_hpf()
        report, _ = decode_hpf(good)
        base = report['data_blocks'][0]['file_offset']
        for relative, length in [(20, 8), (300, 8), (96, 7), (96, -4)]:
            blob = bytearray(good); struct.pack_into('<ii', blob, base+32, relative, length)
            with self.subTest(relative=relative, length=length), self.assertRaises(ValueError): decode_hpf(blob)
        blob = bytearray(good); struct.pack_into('<ii', blob, base+40, 96, 8)
        with self.assertRaises(ValueError): decode_hpf(blob)
        blob = bytearray(good); struct.pack_into('<q', blob, 28, base)
        with self.assertRaises(ValueError): decode_hpf(blob)

    def test_nominal_grid_uses_individual_rate_and_original_rows(self):
        for rate in [777.7, 1234.5]:
            ts = [f'{i/rate:.7g}' for i in range(80)]
            ts[4:7] = ['NaN', '', 'bad']
            y = ['-1.000']*80
            d = compare_export(ts, y, np.full(80, -1.), rate)
            self.assertEqual(d['nominal_grid_incompatible_rows'], [])
            self.assertEqual(d['signal_rounding_compatible_rows'], 80)
            self.assertEqual(d['missing_time_runs'][0]['rows'], [4, 7])
            self.assertEqual(d['missing_time_runs'][0]['native_finite_samples'], 3)
            self.assertEqual(d['time_literal_categories']['invalid_literal'], 1)

    def test_nonzero_first_timestamp_never_rebased(self):
        d = compare_export(['.100', '.101', '.102'], ['0', '0', '0'], [0, 0, 0], 1000)
        self.assertEqual(d['first_valid_time_s'], .1)
        self.assertEqual(d['nominal_grid_incompatible_rows'], [0, 1, 2])

    def test_known_float32_export_arithmetic_is_separate_from_physical_clock(self):
        rate = 777.7  # Not exactly representable in binary32; distinguishes cast order.
        rows = np.arange(5000, dtype=np.float32)
        tokens = [format(t, '.7g') for t in rows/np.float32(rate)]
        d = compare_export(tokens, ['0']*len(tokens), np.zeros(len(tokens)), rate)
        checks = {r['name']: r for r in d['time_hypothesis_checks']}
        self.assertTrue(checks['float32_division']['all_finite_compatible'])
        self.assertFalse(checks['float64_division']['all_finite_compatible'])
        self.assertFalse(checks['float32_final_cast']['all_finite_compatible'])

    def test_rounding_boundaries_and_incompatible_signal(self):
        d = compare_export(['0.000', '0.001', '0.002'], ['1.00', '-2.00', '0.00'],
                           [1.0049, -2.006, 0.], 1000)
        self.assertEqual(d['signal_mismatch_rows'], [1])
        self.assertEqual(d['signal_rounding_compatible_rows'], 2)
        d = compare_export(['0.000000', '0.001000', '0.002000'], ['0']*3, [0]*3, 900)
        self.assertEqual(d['nominal_grid_incompatible_rows'], [1, 2])

    def test_nonfinite_native_data_and_count_mismatches_are_explicit(self):
        d = compare_export(['0.000', 'NaN', 'NaN', ''], ['0', '0', '0', '0'], [0, np.nan, 0], 1000)
        self.assertFalse(d['counts_equal'])
        self.assertEqual(d['uncompared_csv_rows'], [3])
        self.assertEqual(d['native_nonfinite_csv_finite_rows'], [1])
        self.assertEqual(d['missing_time_runs'][0]['position'], 'trailing')
        other = compare_export(['0'], ['0'], [0, 0, 0], 1000)
        self.assertEqual(other['uncompared_native_rows'], [1, 2])

    def test_token_categories_quantum_and_written_precision(self):
        values, q, kinds, precision = numeric_tokens(['1.20e-3', 'NaN', 'Infinity', '', 'broken', '-0.00'])
        self.assertAlmostEqual(values[0], .0012)
        self.assertAlmostEqual(q[0], .00001)
        self.assertEqual(kinds, ['finite', 'nan_literal', 'infinity_literal', 'blank', 'invalid_literal', 'finite'])
        self.assertEqual(precision[3], 1)
        self.assertEqual(values[-1], 0)

    def test_probe_export_hashes_raw_evidence_and_no_overwrite(self):
        import ezc3d
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); baseline = root/'baseline'; baseline.mkdir()
            (root/'synthetic.hpf').write_bytes(synthetic_hpf())
            with (root/'synthetic.csv').open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f); w.writerow(['ta','synthetic_a EMG','tb','synthetic_b EMG'])
                for j, (a, b) in enumerate(zip([3,0,-5,6,0], [1,-2,0,'NaN',4])):
                    w.writerow(['' if j == 2 else f'{j/777.7:.7g}', a, f'{j/1234.5:.7g}', b])
            c = ezc3d.c3d()
            c['parameters']['POINT']['RATE']['value'] = [100.]
            c['parameters']['POINT']['LABELS']['value'] = ['synthetic_marker']
            c['data']['points'] = np.ones((4,1,3))
            c['parameters']['ANALOG']['RATE']['value'] = [2000.]
            c['parameters']['ANALOG']['LABELS']['value'] = ['trigger1']
            c['data']['analogs'] = np.zeros((1,1,60))
            c.write(str(root/'synthetic.c3d'))
            trial = {'system': 'Cortex', 'sources': {'motion': 'synthetic.c3d','emg': 'synthetic.csv'}}
            probe.dump(baseline/'selection.json', [trial])
            probe.dump(baseline/'inputs_after.json', snapshots(root, ['synthetic.c3d','synthetic.csv']))
            probe.dump(baseline/'cortex_timing.json', {'trigger_candidates': {'status': 'synthetic', 'candidates': []}})
            probe.dump(baseline/'output_hashes.json', {p.name: sha256(p) for p in baseline.iterdir()})
            output = root/'output'
            args = ['--data-root', str(root), '--baseline', 'baseline', '--output', str(output)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(probe.main(args), 0)
                self.assertEqual(probe.main(args), 2)
            self.assertFalse((output/'INCOMPLETE').exists())
            reports = json.loads((output/'channel_comparison.json').read_text(encoding='utf-8'))
            self.assertEqual(len(reports), 2)
            self.assertEqual(reports[0]['missing_time_runs'][0]['rows'], [2,3])
            self.assertEqual(reports[0]['missing_time_runs'][0]['native_zero_samples'], 0)
            self.assertEqual(reports[1]['both_nonfinite_rows'], [3])
            hashes = json.loads((output/'output_hashes.json').read_text(encoding='utf-8'))
            self.assertTrue(all(sha256(output/name) == digest for name,digest in hashes.items()))
            self.assertEqual((output/'inputs_before.json').read_bytes(), (output/'inputs_after.json').read_bytes())
            with (root/'synthetic.csv').open('a', encoding='utf-8') as f:
                f.write('tampered')
            args[-1] = str(root/'failed')
            with contextlib.redirect_stdout(io.StringIO()) as log:
                self.assertEqual(probe.main(args), 1)
            self.assertTrue((root/'failed'/'INCOMPLETE').is_file())
            self.assertNotIn('synthetic.csv', log.getvalue())


if __name__ == '__main__':
    unittest.main()
