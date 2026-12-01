"""Measured consequences of synthetic provenance/ordering alternatives, no lab data."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from inputs import build
from mvc_reference_loading import resolve_chain


def main():
    cases = build()
    strict = {c['name']: resolve_chain(*c['args'], **c['kwargs']) for c in cases if 'args' in c}
    conditional = next(c for c in cases if c['name'] == 'conditional_source')
    import copy
    altered = copy.deepcopy(conditional)
    altered['kwargs']['evidence']['processing']['selected_source_proven'] = True
    permissive = resolve_chain(*altered['args'], **altered['kwargs'])
    labelled = strict['reordered']['alignment']['denominators']
    positional = [20.0, 4.0]
    import tempfile
    from fixtures import workbook
    from openpyxl import load_workbook
    from mvc_reference import audit_reference
    with tempfile.TemporaryDirectory(prefix='mvc_loading_impact_') as directory:
        path = Path(directory) / 'invented.xlsx'
        workbook(path, formula=True)
        book = load_workbook(path, data_only=True)
        values = list(book['chosen'].values)
        book.close()
        assumed_cache = audit_reference(values[0], values[1:])
    result = dict(assumptions='Invented u/v, a/b, literal values and source assertions; no selected laboratory output.',
        exact_order=labelled, positional_order=positional,
        changed_denominators=sum(a != b for a, b in zip(labelled, positional)),
        conditional_strict_denominators=strict['conditional_source']['alignment']['denominators'],
        assumed_proven_denominators=permissive['alignment']['denominators'],
        conditional_status_changed=strict['conditional_source']['code_status'] != permissive['code_status'],
        formula_alignment_reason=strict['formula_reference']['alignment']['reason'],
        assumed_cache_replacement_audit_passed=assumed_cache['passed'],
        external_missing_status=strict['missing_external']['external_status'],
        all_formal_usable_false=all(not r['formal_usable'] for r in strict.values()),
        real_normalizations_computed=0)
    (HERE / 'IMPACT.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
