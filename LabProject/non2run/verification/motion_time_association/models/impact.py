"""Measured synthetic consequences of fixed model decisions; no study data."""
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'tools'))
from motion_time_association_models import fit_model, prepare_cohorts

_spec = importlib.util.spec_from_file_location('association_impact_inputs', HERE.parent/'validation/inputs.py')
_inputs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inputs)


def main():
    frame = _inputs.model_case(varying_slopes=True)
    baseline, _, _ = fit_model(frame, 'Score', 'moving_speed_median')
    unadjusted, _, _ = fit_model(frame, 'Score', 'moving_speed_median', adjust=False)
    auxiliary_family, _, _ = fit_model(frame, 'Score', 'moving_speed_median', family=144)
    metric = 'moving_speed_median_W'
    rows, config = _inputs.cohort_case()
    cells = prepare_cohorts(rows, config, axes=['baseline'])['cells']
    chosen = [cell for cell in cells if cell['key']['task'] == 'LargeFlick'
              and cell['key']['outcome'] == 'Score' and cell['key']['metric'] == 'moving_speed_median'
              and cell['key']['threshold_mm_s'] == 1]
    output = dict(basis='ASSUMED_SYNTHETIC_INPUTS_NOT_RESEARCH_OBSERVATIONS',
        condition_adjustment=dict(adjusted_beta=baseline['beta'], unadjusted_beta=unadjusted['beta'],
            adjusted_partial_r=baseline['partial_r'], unadjusted_partial_r=unadjusted['partial_r']),
        multiplicity=dict(family96=baseline['coefficients'][metric], family144=auxiliary_family['coefficients'][metric]),
        common_vs_available=[dict(set_kind=cell['key']['set_kind'], pre_model_ids=cell['pre_model_ids'],
                                 recording_ids=cell['recording_ids']) for cell in chosen],
        few_clusters=dict(six_people=baseline['status'],
            five_people=fit_model(_inputs.model_case(groups=5), 'Score', 'moving_speed_median')[0]['status']),
        method_status='PROVISIONAL', researcher_status_judge=None)
    text = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)
    (HERE/'impact_synthetic.json').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
