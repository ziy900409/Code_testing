"""Temporary-copy mutants of tools/mouse_frame_dispersion.py; tests must fail by assertion."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

UNIT = Path(__file__).resolve().parents[2]
PY = UNIT / '.venv-analysis/Scripts/python.exe'
MUTANTS = {
    'heading_sign_flipped': ('c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1]',
                             'c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]'),
    'no_filter': ("filtered[:, marker, coordinate] = zero_phase(raw[:, marker, coordinate], sos, f['padtype'], f['padlen'])",
                  "filtered[:, marker, coordinate] = raw[:, marker, coordinate]"),
    'wrong_plane_axes': ('plane_xy = local[:, [0, 2]]', 'plane_xy = local[:, [0, 1]]'),
    'heading_from_first_axis_only': ('theta = heading_angles(filtered[:, :3, :2])', 'theta = heading_angles(filtered[:, :2, :2]) * 0'),
}
results = {}
for name, (old, new) in MUTANTS.items():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        shutil.copytree(UNIT / 'tools', d / 'tools', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(UNIT / 'tests', d / 'tests', ignore=shutil.ignore_patterns('__pycache__'))
        target = d / 'tools/mouse_frame_dispersion.py'
        text = target.read_text(encoding='utf-8')
        assert text.count(old) == 1, name
        target.write_text(text.replace(old, new), encoding='utf-8')
        p = subprocess.run([str(PY), '-B', '-m', 'unittest', 'tests.test_mouse_frame_dispersion'], cwd=d,
                           capture_output=True, text=True)
        tail = p.stderr.strip().splitlines()[-1]
        results[name] = dict(exit=p.returncode, summary=tail,
                             failures=p.stderr.count('\nFAIL:'), errors=p.stderr.count('\nERROR:'))
Path(__file__).with_name('MUTATION.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
print(json.dumps({k: v['summary'] for k, v in results.items()}))
