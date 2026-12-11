"""Synthetic cases for executable line traces; no expected answers here."""
import importlib.util
from pathlib import Path

_path = Path(__file__).parents[1]/'validation/inputs.py'
_spec = importlib.util.spec_from_file_location('association_trace_inputs', _path)
_inputs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inputs)


def build():
    return [dict(name='analytic_adjusted', args=[_inputs.model_case(), 'Score', 'moving_speed_median']),
            dict(name='varying_slopes_family144', args=[_inputs.model_case(varying_slopes=True), 'accuracy', 'moving_speed_median'], kwargs=dict(family=144)),
            dict(name='stress_no_inference', args=[_inputs.model_case(varying_slopes=True), 'Score', 'moving_speed_median'], kwargs=dict(inferential=False)),
            dict(name='five_people', args=[_inputs.model_case(groups=5), 'Score', 'moving_speed_median'])]
