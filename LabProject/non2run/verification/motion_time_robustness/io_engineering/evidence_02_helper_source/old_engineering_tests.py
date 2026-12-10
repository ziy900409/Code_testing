"""Known answers for evidence gating; not scientific method acceptance."""
from pathlib import Path
import sys,unittest,tempfile
UNIT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from motion_time_robustness_engineering import acceptable,source_manifest,baseline_guard,smoke_state
from reproduction_io import dump,sha


class EngineeringGateChecks(unittest.TestCase):
    def test_errors_are_not_assertion_kills(self):
        base=dict(tests=4,assertion_failures=0,errors=0,exit_code=0)
        self.assertTrue(acceptable(base));self.assertFalse(acceptable(base,True))
        kill=dict(base,assertion_failures=1,exit_code=1)
        self.assertTrue(acceptable(kill,True))
        for bad in (dict(kill,errors=1),dict(kill,tests=0),dict(kill,exit_code=2)):
            self.assertFalse(acceptable(bad,True))

    def test_source_manifest_and_baseline(self):
        names=source_manifest()
        for name in ('tools/motion_time_robustness_engineering.py','tests/test_motion_time_robustness_io_engineering.py',
            'verification/motion_time_robustness/io_fixture.py','verification/motion_time_robustness/analysis_config.json'):
            self.assertIn(name,names)
        self.assertFalse(any(n.endswith('smoke.json') for n in names))
        self.assertEqual(baseline_guard()['status'],'PASS_HISTORICAL_BYTES_UNCHANGED')

    def test_smoke_is_independent_required_gate(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_smoke_gate_',dir=UNIT/'verification/motion_time_robustness/io_engineering') as tmp:
            p=Path(tmp)/'smoke.json'
            self.assertFalse(smoke_state(p)[1])
            name='tools/motion_time_robustness_io.py'
            proof=dict(status='PASS_MOTION_TIME_ROBUSTNESS_SYNTHETIC_SMOKE',sources={name:sha(UNIT/name)},
                frozen_validation=True,steps=[dict(exit_code=0,seal_sha256=str(i)*64) for i in range(6)])
            dump(p,dict(proof,synthetic_gate_only=True))
            with self.assertRaises(ValueError):smoke_state(p)
            p.unlink();dump(p,proof);self.assertTrue(smoke_state(p)[1])
            for key,bad in [('sources',{name:'a'*64}),('frozen_validation',False),('steps',[dict(exit_code=1)])]:
                p.unlink();dump(p,dict(proof,**{key:bad}))
                with self.assertRaises(ValueError):smoke_state(p)


if __name__=='__main__':unittest.main(verbosity=2)
