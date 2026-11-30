"""Measure rejected classifiers on deliberately synthetic data, not laboratory data."""
import json
from pathlib import Path


def main():
    times, values = ['0','','.002','','.004'], [0,0,2,4,0]
    blank = [t == '' for t in times]
    zero = [v == 0 for v in values]
    finite_rows = [i for i,v in enumerate(blank) if not v]
    output = dict(basis='Synthetic assumed sequence; no prevalence or physical claim.',
        zero_as_missing_false_positive_rows=[i for i,(b,z) in enumerate(zip(blank,zero)) if z and not b],
        zero_as_missing_false_negative_rows=[i for i,(b,z) in enumerate(zip(blank,zero)) if b and not z],
        preserved_original_finite_indices=finite_rows,
        compressed_finite_indices=list(range(len(finite_rows))),
        changed_indices_if_compressed=sum(i != j for i,j in enumerate(finite_rows)),
        formal_sync_computation_changed=False)
    Path(__file__).with_name('IMPACT.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output))


if __name__ == '__main__': main()
