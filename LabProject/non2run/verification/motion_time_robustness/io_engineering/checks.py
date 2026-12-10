"""Synthetic root IO known answers; no real-data dependency."""
import copy
import importlib.util
from pathlib import Path
import sys,tempfile,unittest
import numpy as np
UNIT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(UNIT/'tools'))
import motion_time_robustness_io as io
from reproduction_io import dump,load,sha
spec=importlib.util.spec_from_file_location('engineering_io_fixture',UNIT/'verification/motion_time_robustness/io_fixture.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


class RootIOChecks(unittest.TestCase):
    def test_consumed_role_duplicate_rejected(self):
        with tempfile.TemporaryDirectory(prefix='robustness_root_consumed_') as tmp:
            root=Path(tmp);c,_=fixture.build(root,io.configuration(),duplicate_consumed=True)
            with self.assertRaisesRegex(ValueError,'MISSING_OR_DUPLICATE_CONSUMED_REFERENCE_ROLE'):
                io.sources(root,c)

    def test_fixed_seal_and_nonzero_offset(self):
        with tempfile.TemporaryDirectory(prefix='robustness_root_io_') as tmp:
            root=Path(tmp);c,rows=fixture.build(root,io.configuration());paths=io.sources(root,c)
            _,fs,lo=io.cached_trial(paths['speed_report'],rows[0],c)
            self.assertEqual((fs,lo),(100.,13))
            bad=copy.deepcopy(c)
            next(r for r in bad['input_policy']['source_roles'] if r['role']=='delivery')['seal_sha256']='a'*64
            with self.assertRaises(ValueError):io.sources(root,bad)

    def test_pack_length_offset_and_padding(self):
        with tempfile.TemporaryDirectory(prefix='robustness_root_pack_') as tmp:
            p=Path(tmp)/'bits.npz';mask=np.array([1,0,1,1,0,0,1,0,1,0,1],bool)
            io.packed_masks(p,dict(one=mask),180,13)
            with np.load(p,allow_pickle=False) as z:
                self.assertEqual(int(z['n']),11);self.assertEqual(int(z['offset']),13)
                self.assertEqual(float(z['fs']),180.)
                decoded=np.unpackbits(z['packed'][0],bitorder=str(z['bitorder']))[:int(z['n'])].astype(bool)
                self.assertEqual(len(decoded),11);np.testing.assert_array_equal(decoded,mask)

    def test_score_closed(self):
        with tempfile.TemporaryDirectory(prefix='robustness_root_policy_') as tmp:
            c=io.configuration();c['judgement']['score_gate']='OPEN'
            p=Path(tmp)/'config.json';dump(p,c)
            with self.assertRaises(ValueError):io.configuration(p)

    def test_freeze_includes_tests(self):
        with tempfile.TemporaryDirectory(prefix='robustness_root_freeze_') as tmp:
            out=Path(tmp);io.freeze(out)
            name='tests/test_motion_time_robustness_io_engineering.py'
            self.assertTrue((out/'code'/name).is_file())
            version=load(out/'code_version.json');versions=version['files']
            self.assertIn(name,versions)
            self.assertEqual(versions.get(name),sha(UNIT/name))
            omitted=version.get('omitted_nonruntime_archives',{})
            for retired in (UNIT/'verification/motion_time_robustness/io_engineering').glob('evidence_*_source'):
                relative=retired.relative_to(UNIT).as_posix()
                self.assertFalse((out/'code'/relative).exists())
                self.assertIn(relative,omitted)
                self.assertEqual(omitted.get(relative),sha(retired/'FINAL_HASHES.json'))


if __name__=='__main__':unittest.main(verbosity=2)
