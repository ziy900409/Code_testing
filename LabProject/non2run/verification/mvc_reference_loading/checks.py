"""Independent, literal known answers; no production helpers generate expectations."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT / 'tools'))
sys.path.insert(0, str(HERE))
from fixtures import workbook, evidence
from mvc_reference_loading import load_reference, resolve_chain


class KnownAnswers(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='mvc_loading_known_')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'invented.xlsx'
        workbook(self.path)

    def load(self, **kw):
        return load_reference(self.path, sheet='chosen',
                              expected_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(), **kw)

    def chain(self, loaded=None, pairs=None, processed=None, proof=None):
        return resolve_chain(self.load() if loaded is None else loaded, ['u', 'v'],
                             [('u', 'a'), ('v', 'b')] if pairs is None else pairs,
                             ['b', 'a'] if processed is None else processed,
                             evidence=evidence() if proof is None else proof)

    def test_literal_cells_and_reordered_denominators(self):
        result = self.chain()
        self.assertEqual(result['alignment']['denominators'], [4.0, 20.0])
        self.assertEqual([r['summary_cell'] for r in result['channels']], ['C3', 'B3'])
        self.assertEqual([r['processed_index'] for r in result['channels']], [1, 0])
        self.assertEqual(result['code_status'], 'proven')
        self.assertFalse(result['formal_usable'])

    def test_source_hash_and_sheet(self):
        result = load_reference(self.path, sheet='chosen', expected_sha256='0' * 64)
        self.assertEqual(result['reason'], 'source_hash_mismatch')
        self.assertFalse(result['denominator_candidate'])
        self.assertEqual(self.load()['reference']['denominators'], {'b': 20.0, 'a': 4.0})

    def test_missing_and_duplicate_mapping(self):
        for pairs, reason in [([('u', 'a')], 'missing_naming'),
                              ([('u', 'a'), ('u', 'a'), ('v', 'b')], 'ambiguous_naming'),
                              ([('u', 'a'), ('v', 'a')], 'name_collision')]:
            with self.subTest(reason=reason):
                result = self.chain(pairs=pairs)
                self.assertEqual(result['code_status'], 'unresolved')
                self.assertIn(reason, result['reasons'])
                self.assertEqual(result['alignment']['denominators'], [])
        # Even a raw name identical to an MVC column needs an explicit rule.
        result = resolve_chain(self.load(), ['a'], [], ['a'], evidence=evidence())
        self.assertIn('missing_naming', result['reasons'])

    def test_conditional_and_external_provenance(self):
        result = self.chain(proof=evidence(proven=False, external=False))
        self.assertEqual(result['code_status'], 'unresolved')
        self.assertIn('processing_unresolved', result['reasons'])
        self.assertEqual(result['alignment']['reason'], 'mapping_unresolved')
        self.assertIn('external_mapping_unresolved', result['reasons'])
        self.assertEqual(result['alignment']['denominators'], [])
        self.assertFalse(result['formal_usable'])

    def test_formula_and_missing_rejected(self):
        for options in [dict(formula=True), dict(formula=True, cache=None),
                        dict(formula=True, cache='3'), dict(formula=True, bad_range=True),
                        dict(missing=True)]:
            with self.subTest(options=options):
                workbook(self.path, **options)
                loaded = self.load()
                self.assertEqual(loaded['reason'], 'invalid_reference')
                self.assertFalse(loaded['denominator_candidate'])
                result = self.chain(loaded=loaded)
                self.assertEqual(result['alignment']['reason'], 'invalid_reference')
                self.assertEqual(result['alignment']['denominators'], [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
