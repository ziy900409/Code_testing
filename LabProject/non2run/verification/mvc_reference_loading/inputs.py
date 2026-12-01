"""Tiny invented channels, cells, processing order and missing provenance."""
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fixtures import workbook, evidence


def build():
    from mvc_reference_loading import load_reference
    from mvc_reference import audit_reference
    headers = ['FileName', 'b', 'a']
    rows = [['one', 20, 4], ['Max value', 20, 4], ['two', 10, 2]]
    loaded = dict(status='candidate', headers=headers, reference=audit_reference(headers, rows))
    invalid = dict(status='invalid_reference', headers=headers,
                   reference=audit_reference(headers, [['one', 20, 4], ['Max value', 20, '=MAX(C2:C2)']]))
    cases = [dict(name=name, args=[reference, ['u', 'v'], pairs, processed], kwargs=dict(evidence=proof))
        for name, reference, pairs, processed, proof in [
            ('reordered', loaded, [('u', 'a'), ('v', 'b')], ['b', 'a'], evidence()),
            ('missing_mapping', loaded, [('u', 'a')], ['b', 'a'], evidence()),
            ('conditional_source', loaded, [('u', 'a'), ('v', 'b')], ['b', 'a'], evidence(proven=False)),
            ('formula_reference', invalid, [('u', 'a'), ('v', 'b')], ['b', 'a'], evidence()),
            ('missing_external', loaded, [('u', 'a'), ('v', 'b')], ['b', 'a'], evidence(external=False)),
        ]]
    def read_case(formula=False, wrong_hash=False):
        import hashlib
        with tempfile.TemporaryDirectory(prefix='mvc_loading_trace_') as directory:
            path = Path(directory) / 'invented.xlsx'
            workbook(path, formula=formula)
            digest = '0' * 64 if wrong_hash else hashlib.sha256(path.read_bytes()).hexdigest()
            return load_reference(path, sheet='chosen', expected_sha256=digest)
    cases.extend([dict(name='strict_loading', call=lambda: read_case()),
                  dict(name='formula_loading', call=lambda: read_case(formula=True)),
                  dict(name='hash_refusal', call=lambda: read_case(wrong_hash=True))])
    return cases
