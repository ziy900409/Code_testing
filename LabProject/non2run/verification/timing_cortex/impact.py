"""Synthetic method sensitivity only; these are not laboratory bounds."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools'))
from cortex_timing import task_window, trigger_diagnostics
from timing import SampleAxis, clock_axis


def main():
    motion, analog = SampleAxis(100, 1000, first=248), SampleAxis(2000, 20000, first=4960)
    new = task_window(motion, 201, .2, 1500, analog)
    x = np.tile([-.01, .01], 500)
    x[150:158] = .02  # Assumed near-threshold transient, not measured noise.
    x[300:350] = 5
    detector = trigger_diagnostics(x, 2000)
    raw = np.array([f'{t:.4f}' for t in np.arange(1001)/2137], float)
    tolerance = []
    for value in [.02, .05, .2, .3]:
        try:
            _, qc = clock_axis(raw, jitter_samples=value)
            tolerance.append({'tolerance_samples': value, 'status': 'accepted', 'qc': qc})
        except ValueError as exc:
            tolerance.append({'tolerance_samples': value, 'status': 'rejected', 'reason': str(exc)})
    result = {'scope': 'Assumed synthetic inputs only; not accepted acquisition tolerances.',
        'confirmed_definition': new,
        'old_stage_equals_emg_first_origin_interval_s': [0., .2],
        'old_start_without_minus_one_motion_s': 201/100,
        'trigger_parameter_sensitivity': detector['sensitivity'],
        'clock_tolerance_sensitivity': tolerance,
        'channel_sample_counts_boolean_oracle': [
            {'rate_hz': fs, 'selected': int(np.count_nonzero(
                (np.arange(int(4*fs))/fs >= 1.25) & (np.arange(int(4*fs))/fs < 1.45)))}
            for fs in [1200, 1370.5, 2222.2222]],
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    Path(__file__).with_name('IMPACT.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
