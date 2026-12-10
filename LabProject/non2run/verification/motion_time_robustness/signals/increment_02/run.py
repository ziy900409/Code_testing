"""Retest an assertion-only check fix; preserve and identify unchanged-kernel mutants."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parents[1]
UNIT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('robustness_signal_evidence_runner',HERE/'evidence.py')
evidence = importlib.util.module_from_spec(spec);spec.loader.exec_module(evidence)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = HERE/'evidence_02';out.mkdir(exist_ok=False)
    prior = json.loads((HERE/'evidence_01/mutations.json').read_text(encoding='utf-8'))
    production = UNIT/'tools/motion_time_robustness_signals.py';assert sha(production)==prior['source_sha256']
    before_path = HERE/'increment_02/before_checks.py';after_path=HERE/'checks.py'
    oldtree=ast.parse(before_path.read_text(encoding='utf-8'));newtree=ast.parse(after_path.read_text(encoding='utf-8'))
    def methods(tree):return {f.name:ast.dump(f,include_attributes=False) for cls in tree.body if isinstance(cls,ast.ClassDef) for f in cls.body if isinstance(f,ast.FunctionDef)}
    old,new=methods(oldtree),methods(newtree)
    assert [name for name in old if old[name]!=new[name]]==['test_unsupported_is_not_invalid_source']
    rows=[]
    with tempfile.TemporaryDirectory(prefix='robustness_signal_increment_') as temp:
        scratch=Path(temp)/'unit';shutil.copytree(UNIT/'tools',scratch/'tools',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(HERE,scratch/'verification/motion_time_robustness/signals',ignore=shutil.ignore_patterns('__pycache__','evidence_*'))
        shutil.copyfile(HERE.parent/'PARAMETERS_PROPOSAL.json',scratch/'verification/motion_time_robustness/PARAMETERS_PROPOSAL.json')
        shutil.copytree(UNIT/'tests',scratch/'tests',ignore=shutil.ignore_patterns('__pycache__'))
        module=scratch/'tools/motion_time_robustness_signals.py';original=production.read_text(encoding='utf-8')
        command="import unittest;loader=unittest.TestLoader();suite=unittest.TestSuite();"+''.join(f"suite.addTests(loader.discover('tests',pattern={name!r}));" for name in prior['related_test_files'])+"result=unittest.TextTestRunner(verbosity=2).run(suite);raise SystemExit(0 if result.wasSuccessful() else 1)"
        for label in ('M0','branch_identity'):
            module.write_text(original if label=='M0' else original.replace("dict(id=branch['id'], status=","dict(id='baseline', status="),encoding='utf-8',newline='\n')
            check=evidence.suite(['verification/motion_time_robustness/signals/checks.py'],scratch)
            repo=evidence.suite(['-c',command],scratch)
            killed=check['assertion_failures']>0 and check['errors']==0 and repo['assertion_failures']>0 and repo['errors']==0
            rows.append(dict(mutant=label,checks=check,repository=repo,classification='baseline' if label=='M0' else 'assertion_killed' if killed else 'SURVIVED_OR_ERROR',execution_context='REEXECUTED_WITH_ASSERTION_BEFORE_LOOKUP'))
    current={r['mutant']:r for r in rows}
    for row in prior['rows']:
        if row['mutant'] in current:continue
        assert row['classification']=='assertion_killed' and row['checks']['errors']==row['repository']['errors']==0
        current[row['mutant']]=dict(row,execution_context='REUSED_IDENTICAL_KERNEL_UNCHANGED_EXISTING_ASSERTIONS')
    combined=[current[r['mutant']] for r in prior['rows']]
    result=dict(source_sha256=sha(production),prior_evidence_sha256=sha(HERE/'evidence_01/mutations.json'),
        check_before_sha256=sha(before_path),check_current_sha256=sha(after_path),
        test_change='Added id-set assertion before dictionary lookup; no previous assertion removed.',
        related_test_files=prior['related_test_files'],shared_acceptance_cases=True,rows=combined)
    with (out/'mutations.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False)
    assert combined[0]['checks']['exit_code']==combined[0]['repository']['exit_code']==0
    assert all(r['classification']=='assertion_killed' and r['checks']['errors']==r['repository']['errors']==0 for r in combined[1:])
    print('PASS_SIGNALS_ENGINEERING_CURRENT',len(combined)-1)


if __name__=='__main__':main()
