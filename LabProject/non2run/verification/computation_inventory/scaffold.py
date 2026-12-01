"""Small per-unit executable entry points around shared synthetic-only catalogs."""
from pathlib import Path
from specifications import UNITS

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
CLASSES = ['Filtering', 'MvcPreprocess', 'Calibration', 'SegmentFrames', 'JointRotation',
           'KinematicAngles', 'Normalization', 'PeakDetection', 'PeakWindows', 'SpectralMetrics',
           'WindowSummary', 'EllipseMetrics']
TARGETS = {
 'filtering': ['butter_sos', 'zero_phase'], 'mvc_preprocess': ['rectify', 'moving_stats', 'trial_maximum', 'across_trials'],
 'calibration': ['cluster_basis', 'transform_point', 'virtual_marker', 'zup_to_yup'],
 'segment_frames': ['arm_frame', 'forearm_frame', 'hand_frame'], 'joint_rotation': ['relative_rotation'],
 'kinematic_angles': ['angle_between', 'euler_angles'], 'normalization': ['diagnostic_percent'],
 'peak_detection': ['local_peaks'], 'peak_windows': ['peak_windows'],
 'spectral_metrics': ['spectral_median', 'linear_slope'],
 'window_summary': ['describe', 'block_means', 'event_summary', 'group_means'], 'ellipse_metrics': ['ellipse_metrics'],
}


def main():
    for (name, _), cls in zip(UNITS.items(), CLASSES):
        folder = UNIT / 'verification' / name
        prefix = '"""Synthetic verification entry; no study inputs."""\nfrom pathlib import Path\nimport sys\nsys.path.insert(0, str(Path(__file__).resolve().parents[1] / "computation_inventory"))\n'
        files = {
         'checks.py': prefix + f'from checks_catalog import {cls} as KnownAnswers, run_checks\n\nif __name__ == "__main__":\n    raise SystemExit(run_checks(KnownAnswers))\n',
         'inputs.py': prefix + f'from inputs_catalog import build as _build\n\ndef build():\n    return _build("{name}")\n',
         'impact.py': prefix + 'import json\nsys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))\nfrom impact_catalog import impact\n\ndef build():\n' + f'    return impact("{name}")\n\nif __name__ == "__main__":\n    print(json.dumps(build(), indent=2))\n',
        }
        for filename, content in files.items():
            path = folder / filename
            assert not path.exists()
            path.write_text(content, encoding='utf-8', newline='\n')
    print('PASS synthetic unit entry points written.')


if __name__ == '__main__':
    main()
