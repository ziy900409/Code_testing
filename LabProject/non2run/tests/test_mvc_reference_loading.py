"""Synthetic loading/provenance regression; independent values from known-answer suite."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

UNIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
sys.path.insert(0, str(UNIT / 'verification/mvc_reference_loading'))
from mvc_reference_loading import load_reference, resolve_chain
from fixtures import workbook, evidence
from openpyxl import Workbook


class LoadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='mvc_loading_repo_')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'fiction.xlsx'
        book = Workbook()
        sheet = book.active
        sheet.title = 'other'
        for row in [['FileName', 'z', 'x'], ['r', 12, 7], ['Max value', 12, 7]]:
            sheet.append(row)
        chosen = book.create_sheet('target')
        for row in [['FileName', 'z', 'x'], ['r', 8, 3], ['Max value', 8, 3], ['s', 5, 1]]:
            chosen.append(row)
        book.save(self.path)
        book.close()
        self.proof = evidence()
        self.proof['external'] = {}

    def load(self, **kw):
        return load_reference(self.path, sheet=kw.get('sheet', 'target'),
                              expected_sha256=kw.get('expected_sha256', hashlib.sha256(self.path.read_bytes()).hexdigest()))

    def chain(self, loaded=None, raw=None, pairs=None, processed=None):
        return resolve_chain(self.load() if loaded is None else loaded,
                             ['p', 'q'] if raw is None else raw,
                             [('p', 'x'), ('q', 'z')] if pairs is None else pairs,
                             ['z', 'x'] if processed is None else processed, evidence=self.proof)

    def test_explicit_sheet_order_and_locator(self):
        result = self.chain()
        self.assertEqual(result['alignment']['denominators'], [3, 8])
        self.assertEqual([r['summary_cell'] for r in result['channels']], ['C3', 'B3'])
        self.assertEqual([r['processed_index'] for r in result['channels']], [1, 0])
        self.assertEqual(result['code_status'], 'proven')
        self.assertEqual(result['external_status'], 'unresolved')
        self.assertFalse(result['formal_usable'])

    def test_hash_missing_file_and_sheet_refusals(self):
        for kwargs, reason in [(dict(expected_sha256='0' * 64), 'source_hash_mismatch'),
                               (dict(expected_sha256=None), 'missing_source_evidence'),
                               (dict(sheet=None), 'missing_source_evidence'),
                               (dict(sheet='missing'), 'sheet_unresolved')]:
            with self.subTest(reason=reason):
                result = self.load(**kwargs)
                self.assertEqual(result['reason'], reason)
                self.assertFalse(result['denominator_candidate'])
        self.assertEqual(load_reference(self.path.with_name('absent'), sheet='target',
                                        expected_sha256='0' * 64)['reason'], 'missing_source')
        self.path.write_bytes(b'not an XLSX')
        self.assertEqual(self.load()['reason'], 'unreadable_source')

    def test_no_implicit_identity_or_positional_mapping(self):
        for raw, pairs, processed, reason in [(['x'], [], ['x'], 'missing_naming'),
            (['p', 'q'], [('p', 'x')], ['x', 'z'], 'missing_naming'),
            (['p', 'q'], [('p', 'x'), ('p', 'z'), ('q', 'z')], ['x', 'z'], 'ambiguous_naming'),
            (['p', 'q'], [('p', 'x'), ('q', 'x')], ['x', 'z'], 'name_collision'),
            (['p', 'p'], [('p', 'x')], ['x'], 'invalid_raw_channels'),
            (['p'], [('p', 'x')], ['x', 'x'], 'invalid_processed_channels'),
            (['p'], [('p', 'y')], ['x'], 'exact_mapping_unresolved')]:
            with self.subTest(reason=reason):
                result = self.chain(raw=raw, pairs=pairs, processed=processed)
                self.assertIn(reason, result['reasons'])
                self.assertEqual(result['code_status'], 'unresolved')
                self.assertEqual(result['alignment']['denominators'], [])

    def test_processing_and_naming_evidence_required(self):
        self.proof['processing']['selected_source_proven'] = False
        result = self.chain()
        self.assertEqual(result['code_status'], 'unresolved')
        self.assertIn('processing_unresolved', result['reasons'])
        self.assertEqual(result['alignment']['reason'], 'mapping_unresolved')
        self.assertEqual(result['alignment']['denominators'], [])
        self.proof = evidence()
        self.proof['naming'] = {}
        self.assertIn('missing_code_evidence', self.chain()['reasons'])

    def test_invalid_reference_is_not_a_mapping_verdict(self):
        from openpyxl import load_workbook
        book = load_workbook(self.path)
        book['target']['C3'] = 6
        book.save(self.path)
        book.close()
        result = self.chain()
        self.assertEqual(result['alignment']['reason'], 'invalid_reference')
        self.assertEqual(result['code_status'], 'proven')
        self.assertFalse(result['formal_usable'])

    def test_cache_diagnostics_cannot_promote(self):
        # Reuse the already verified XML/Decimal implementation without changing it.
        sys.path.insert(0, str(UNIT / 'verification/mvc_reference'))
        from verify_report import xml_table, diagnose_summary
        for options, positive, equal, exact, numeric in [
            ({}, True, True, True, True),
            ({'cache': None}, False, False, True, True),
            ({'cache': '3'}, True, False, True, True),
            ({'bad_range': True}, True, True, False, True),
            ({'missing': True}, True, False, True, False)]:
            with self.subTest(options=options):
                workbook(self.path, formula=True, decoy=False, **options)
                loaded = self.load(sheet='chosen')
                self.assertEqual(loaded['reason'], 'invalid_reference')
                self.assertFalse(loaded['denominator_candidate'])
                self.assertFalse(loaded['formal_usable'])
                cells = xml_table(self.path)['cells']
                diagnostic = diagnose_summary(cells, 'C4', ['C2', 'C3'])
                self.assertEqual(diagnostic['cache_finite_positive'], positive)
                self.assertEqual(diagnostic['cache_equals_decimal_max'], equal)
                self.assertEqual(diagnostic['range_exact'], exact)
                self.assertEqual(diagnostic['all_source_tokens_numeric'], numeric)


if __name__ == '__main__':
    unittest.main()
