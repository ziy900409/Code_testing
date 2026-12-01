"""Synthetic OOXML formula/cache evidence; no study files or values."""
from io import BytesIO
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'verification/mvc_reference'))
from verify_report import xml_table, diagnose_summary, numeric_token
from mvc_reference import audit_reference, align_reference


def fixture(formula='MAX(B2:B3)', cache='4', second='4', shared=False):
    sheet = f'''<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>FileName</t></is></c><c r="B1" t="s"><v>0</v></c></row>
    <row r="2"><c r="A2" t="inlineStr"><is><t>one</t></is></c><c r="B2"><v>2</v></c></row>
    <row r="3"><c r="A3" t="inlineStr"><is><t>two</t></is></c><c r="B3">{('<v>'+second+'</v>') if second else ''}</c></row>
    <row r="4"><c r="A4" t="inlineStr"><is><t>Max value</t></is></c><c r="B4"><f>{formula}</f>{('<v>'+cache+'</v>') if cache else ''}</c></row>
    </sheetData></worksheet>'''
    if shared:
        sheet = sheet.replace('<f>MAX(B2:B3)</f>', '<f t="shared" si="0" ref="B4:C4">MAX(B2:B3)</f>')
        sheet = sheet.replace('</row>\n    </sheetData>', '<c r="C4"><f t="shared" si="0"/><v>4</v></c></row>\n    </sheetData>')
    stream = BytesIO()
    with ZipFile(stream, 'w') as archive:
        archive.writestr('xl/workbook.xml', '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="synthetic" r:id="rId7"/></sheets></workbook>')
        archive.writestr('xl/_rels/workbook.xml.rels', '<Relationships><Relationship Id="rId7" Target="worksheets/custom.xml"/></Relationships>')
        archive.writestr('xl/sharedStrings.xml', '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>a</t></si></sst>')
        archive.writestr('xl/worksheets/custom.xml', sheet)
    stream.seek(0)
    return xml_table(stream)


class XMLReferenceTests(unittest.TestCase):
    def test_empty_formula_is_never_numeric_source(self):
        cells = fixture(formula='')['cells']
        self.assertIsNone(numeric_token(cells['B4']))
        result = diagnose_summary(cells, 'B4', ['B2', 'B3'])
        self.assertTrue(result['strict_formula_rejected'])
        self.assertFalse(result['formula_supported'])

    def test_shared_formula_without_supported_master_is_rejected(self):
        with self.assertRaises((KeyError, AssertionError)):
            fixture(formula='SUM(B2:B3)', shared=True)

    def test_shared_formula_expansion_preserves_original_xml(self):
        cells = fixture(shared=True)['cells']
        self.assertEqual(cells['C4']['xml_formula'], '')
        self.assertEqual(cells['C4']['formula_attributes'], {'t': 'shared', 'si': '0'})
        self.assertEqual(cells['C4']['raw_value'], '=MAX(C2:C3)')
        self.assertEqual(cells['C4']['cached_value'], 4)

    def test_formula_positive_cache_is_diagnostic_only(self):
        table = fixture()
        cells = table['cells']
        result = diagnose_summary(cells, 'B4', ['B2', 'B3'])
        self.assertEqual(table['sheet'], 'synthetic')
        self.assertEqual(cells['B1']['raw_value'], 'a')
        self.assertEqual(cells['B4']['raw_value'], '=MAX(B2:B3)')
        self.assertTrue(result['range_exact'])
        self.assertTrue(result['cache_equals_decimal_max'])
        self.assertTrue(result['cache_finite_positive'])
        audit = audit_reference(['FileName', 'a'], [['one', 2], ['two', 4], ['Max value', cells['B4']['raw_value']]])
        self.assertEqual(audit['errors'], [dict(channel='a', reason='invalid_denominator')])
        self.assertEqual(align_reference(audit, ['a'])['reason'], 'invalid_reference')

    def test_absent_or_stale_cache_not_validated(self):
        for token in ['', '3']:
            result = diagnose_summary(fixture(cache=token)['cells'], 'B4', ['B2', 'B3'])
            self.assertFalse(result['cache_equals_decimal_max'])

    def test_wrong_range_or_unsupported_formula_not_validated(self):
        for formula in ['MAX(B2:B2)', 'MAX(B2:B4)', 'MAX(C2:C3)', 'SUM(B2:B3)', 'MAX(B2,B3)']:
            result = diagnose_summary(fixture(formula=formula)['cells'], 'B4', ['B2', 'B3'])
            self.assertFalse(result['range_exact'])

    def test_missing_source_not_skipped(self):
        result = diagnose_summary(fixture(second='')['cells'], 'B4', ['B2', 'B3'])
        self.assertFalse(result['all_source_tokens_numeric'])
        self.assertFalse(result['cache_equals_decimal_max'])


if __name__ == '__main__': unittest.main()
