"""Measured alternative contracts on assumed synthetic tables, never study values."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from mvc_reference import audit_reference, align_reference


def main():
    reference = audit_reference(['FileName', 'b', 'a'], [['one', 20, 2], ['Max value', 20, 4], ['two', 10, 4]])
    correct = align_reference(reference, ['a', 'b'])['denominators']
    positional = list(reference['denominators'].values())
    shared = [max(correct)] * len(correct)
    formula = audit_reference(['FileName', 'a'], [['one', 2], ['two', 4], ['Max value', '=MAX(B2:B3)']])
    cached = audit_reference(['FileName', 'a'], [['one', 2], ['two', 4], ['Max value', 4]])
    missing = audit_reference(['FileName', 'a'], [['one', None], ['two', 4], ['Max value', 4]])
    skipped = audit_reference(['FileName', 'a'], [['two', 4], ['Max value', 4]])
    report = dict(assumptions='Invented a/b channels, source values and cache; no laboratory observations.',
                  labelled_order=correct, positional_order=positional,
                  positional_changed_denominators=sum(a != b for a, b in zip(correct, positional)),
                  shared_maximum_order=shared,
                  shared_changed_denominators=sum(a != b for a, b in zip(correct, shared)),
                  last_source_vs_labelled_summary_changed=sum(x != y for x, y in zip([10, 4], [20, 4])),
                  strict_formula_passed=formula['passed'], assumed_cache_replacement_passed=cached['passed'],
                  formula_alignment_reason=align_reference(formula, ['a'])['reason'],
                  missing_source_passed=missing['passed'], after_dropping_missing_passed=skipped['passed'],
                  real_normalizations_computed=0)
    (HERE / 'IMPACT.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
