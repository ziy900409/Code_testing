"""Byte-address known answers from synthetic fixtures only."""
import base64
import csv
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from native_origin import scan_storage, locate_sample, audit_pair, physical_csv, token_kind
from test_hpf_export import synthetic_hpf, make_chunk


class NativeOriginTests(unittest.TestCase):
    def test_independent_addresses_permuted_indices_and_block_transition(self):
        blob = synthetic_hpf(); m = scan_storage(blob)
        spans = m['spans']['synthetic_a EMG']
        first = next(c['offset'] for c in m['chunks'] if c['kind'] == 0x3000)
        self.assertEqual(locate_sample(spans, 1)['byte_offset'], first+144+4)
        second = spans[1]['chunk_offset']
        self.assertEqual(locate_sample(spans, 3)['byte_offset'], second+144+4)
        self.assertEqual(locate_sample(spans, 3)['local_index'], 1)
        self.assertEqual(blob[first+144+4:first+144+8], b'\0'*4)
        self.assertEqual(spans[0]['descriptor_offset'], first+40)

    def test_unequal_channel_storage_and_empty_payload(self):
        m = scan_storage(synthetic_hpf(blocks=[(0, [[1,2], [3,4,0]])]))
        self.assertEqual(m['spans']['synthetic_a EMG'][-1]['stop'], 3)
        self.assertEqual(m['spans']['synthetic_b EMG'][-1]['stop'], 2)
        m = scan_storage(synthetic_hpf(blocks=[(0, [[], [0]])]))
        with self.assertRaises(ValueError): locate_sample(m['spans']['synthetic_b EMG'], 0)

    def test_invalid_original_indices_are_rejected(self):
        spans = scan_storage(synthetic_hpf())['spans']['synthetic_a EMG']
        for row in [-1, 5, 1.5]:
            with self.subTest(row=row), self.assertRaises(ValueError): locate_sample(spans, row)
        with self.assertRaises(ValueError): locate_sample(spans+spans, 1)

    def test_gaps_overlap_and_descriptor_corruption_rejected(self):
        for start in [1,3]:
            with self.assertRaises(ValueError): scan_storage(synthetic_hpf(blocks=[(0,[[1,2],[3,4]]),(start,[[5],[6]])]))
        good = synthetic_hpf(); m = scan_storage(good); base = m['spans']['synthetic_a EMG'][0]['chunk_offset']
        for offset, length in [(20,8), (300,8), (96,7), (96,-4), (144,8)]:
            blob = bytearray(good); struct.pack_into('<ii', blob, base+32, offset,length)
            with self.subTest(offset=offset,length=length), self.assertRaises(ValueError): scan_storage(blob)

    def test_bad_metadata_version_and_framing_rejected(self):
        good = synthetic_hpf()
        for blob in [good[:-1], good+b'x', good[:20]+struct.pack('<q', 2)+good[28:],
                     synthetic_hpf(Name='duplicate'), synthetic_hpf(DataType='Double'), synthetic_hpf(indices=(0,0))]:
            with self.assertRaises(ValueError): scan_storage(blob)

    def test_token_categories_do_not_conflate_zero_and_blank(self):
        self.assertEqual([token_kind(v) for v in ['', ' ', '0', '-0', 'NaN', 'Inf', 'bad']],
                         ['blank','blank','finite','finite','nonfinite_literal','nonfinite_literal','invalid_literal'])

    def test_audit_preserves_bits_missing_runs_support_and_source_lines(self):
        blob = synthetic_hpf(blocks=[(0, [[1,0],[3,-0.]]), (2, [[np.nan,4,0],[-5,6,0]])])
        blob += make_chunk(0x4000, b'opaque_not_an_event_interpretation')
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); source = p/'input.csv'
            raw = b'\xef\xbb\xbfta,synthetic_a EMG,tb,synthetic_b EMG\r\n0,3,0,1\r\n,-0,0.1,0\r\n0.2,-5,0.2,NaN\r\n0.3,6,0.3,4\r\n,0,0.4,0\r\n'
            source.write_bytes(raw); r = audit_pair(blob, source, p)
            a, b = r['channels']
            self.assertEqual(a['native_samples'], 5)
            self.assertTrue(a['reader_bits_equal'])
            self.assertEqual([v['rows'] for v in a['missing_runs']], [[1,2],[4,5]])
            self.assertEqual(a['missing_runs'][0]['rows'], [1,2])
            self.assertEqual(a['missing_runs'][1]['position'], 'trailing')
            self.assertEqual(a['zero_time_cross_table']['blank/negative_zero'], 1)
            self.assertEqual(b['zero_time_cross_table']['finite/positive_zero'], 2)
            self.assertEqual(a['missing_runs'][0]['block_intersections'][0]['rows'], [1,2])
            self.assertFalse(a['missing_runs'][0]['begins_at_block_start'])
            self.assertTrue(a['missing_runs'][0]['ends_at_block_stop'])
            evidence = [json.loads(line) for line in (p/'sample_bytes.jsonl').read_text().splitlines()]
            signed = next(e for e in evidence if e['channel'] == 'synthetic_a EMG' and e['raw_row'] == 1)
            self.assertEqual(signed['native_hex'], '00000080')
            self.assertEqual(signed['raw_row'], signed['sample_index'])
            self.assertEqual(signed['signal_raw'], '-0')
            self.assertEqual(signed['time_raw'], '')
            self.assertEqual(signed['csv_line'], 3)
            lines = [json.loads(line) for line in (p/'csv_raw_lines.jsonl').read_text().splitlines()]
            self.assertEqual(b''.join(base64.b64decode(x['base64']) for x in lines), raw)
            for line in lines:
                self.assertEqual(raw[line['byte_offset']:line['byte_offset']+line['byte_length']], base64.b64decode(line['base64']))
            self.assertEqual((p/r['opaque_chunks'][0]['file']).read_bytes(), blob[-len(b'opaque_not_an_event_interpretation')-16:])

    def test_missing_run_crosses_block_and_native_storage_end(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); source = p/'in.csv'
            source.write_text('ta,synthetic_a EMG,tb,synthetic_b EMG\n0,3,0,1\n,0,,0\n,0,,0\n,0,,0\n,0,,0\n,0,,0\n', encoding='utf-8')
            r = audit_pair(synthetic_hpf(), source, p)['channels'][0]
            self.assertEqual(r['missing_runs'][0]['rows'], [1,6])
            self.assertEqual([i['rows'] for i in r['missing_runs'][0]['block_intersections']], [[1,2],[2,5]])
            self.assertEqual(r['missing_runs'][0]['native_absent_rows'], 1)
            self.assertEqual(r['uncompared_csv_range'], [5,6])
            self.assertFalse(r['counts_equal'])

    def test_csv_width_duplicate_header_multiline_and_utf8_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'in.csv'
            for raw in [b'a,b\n1\n', b'a,b\n1,2,3\n', b'a,b\n"x\ny",2\n', b'a,b\n\xff,2\n']:
                p.write_bytes(raw)
                with self.subTest(raw=raw), self.assertRaises((ValueError, UnicodeError, csv.Error)):
                    list(physical_csv(p))

    def test_repeated_time_headers_are_positional_and_duplicate_signal_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); source = p/'in.csv'
            source.write_text('t,synthetic_a EMG,t,synthetic_b EMG\n0,3,0,1\n',encoding='utf-8')
            self.assertEqual(audit_pair(synthetic_hpf(),source,p)['channels'][0]['csv_rows'], 1)
            source.write_text('t,synthetic_a EMG,t,synthetic_a EMG\n0,3,0,1\n',encoding='utf-8')
            with self.assertRaises(ValueError): audit_pair(synthetic_hpf(),source,p)


if __name__ == '__main__':
    unittest.main()
