"""Temporary-copy mutants of tools/heading_analysis.py; tests must fail by assertion, not error."""
import json, shutil, subprocess, tempfile
from pathlib import Path

UNIT = Path(__file__).resolve().parents[2]
PY = UNIT / '.venv-analysis/Scripts/python.exe'
MUTANTS = {
    'no_morey_correction': ('sd = normalized.std(axis=0, ddof=1) * np.sqrt(j / (j - 1))', 'sd = normalized.std(axis=0, ddof=1)'),
    'local_from_single_frame': ('local = local_each.mean(axis=0)', 'local = local_each[0]'),
    'gap_not_written': ('filled[invalid] = rebuilt[invalid]', 'filled[invalid] = filled[invalid]'),
    'rotation_not_inverted': ("local_each = np.einsum('nji,nj->ni'", "local_each = np.einsum('nij,nj->ni'"),
}
results = {}
for name, (old, new) in MUTANTS.items():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        shutil.copytree(UNIT / 'tools', d / 'tools', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(UNIT / 'tests', d / 'tests', ignore=shutil.ignore_patterns('__pycache__'))
        target = d / 'tools/heading_analysis.py'
        text = target.read_text(encoding='utf-8')
        assert text.count(old) == 1, name
        target.write_text(text.replace(old, new), encoding='utf-8')
        p = subprocess.run([str(PY), '-B', '-m', 'unittest', 'tests.test_heading_analysis'], cwd=d, capture_output=True, text=True)
        results[name] = dict(exit=p.returncode, summary=p.stderr.strip().splitlines()[-1],
                             failures=p.stderr.count('\nFAIL:'), errors=p.stderr.count('\nERROR:'))
Path(__file__).with_name('MUTATION.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
print(json.dumps({k: v['summary'] for k, v in results.items()}))
