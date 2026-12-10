"""Synthetic source-gate and mask serialization checks; fixture reader is shared."""
import importlib.util
from pathlib import Path
import sys,tempfile,unittest,copy
import numpy as np
UNIT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from motion_time_robustness_io import configuration,sources,recording_rows,cached_trial,packed_masks
from reproduction_io import load,dump,new_archive,seal,sha
from motion_time_robustness_run import check_engineering
from motion_time_robustness_validate import cache_axis
from motion_time_structure import marker_speed
spec=importlib.util.spec_from_file_location('robustness_io_fixture',UNIT/'verification/motion_time_robustness/io_fixture.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)


class IOChecks(unittest.TestCase):
    def test_consumed_reference_roles_must_be_unique(self):
        with tempfile.TemporaryDirectory(prefix='robustness_duplicate_consumed_') as tmp:
            root=Path(tmp);c,_=f.build(root,configuration(),duplicate_consumed=True)
            with self.assertRaisesRegex(ValueError,'CONSUMED_REFERENCE_ROLE'):sources(root,c)
    def test_engineering_requires_seal_nonempty_sources_and_formal_marker(self):
        with tempfile.TemporaryDirectory(prefix='robustness_engineering_') as tmp:
            root=Path(tmp)
            for name,extra,valid in [('valid',{},True),('empty',{'sources':{}},False),('temporary',{'synthetic_gate_only':True},False)]:
                gate=new_archive(root,root/name)
                r=dict(status='PASS_MOTION_TIME_ROBUSTNESS_ENGINEERING',sources={'tools/motion_time_robustness_io.py':sha(UNIT/'tools/motion_time_robustness_io.py')})
                r.update(extra);dump(gate/'run.json',r);seal(gate)
                if valid:
                    self.assertEqual(check_engineering(gate)['sources'],r['sources'])
                    (gate/'run.json').write_text('{}',encoding='utf-8')
                    with self.assertRaises(ValueError):check_engineering(gate)
                else:
                    with self.assertRaises(ValueError):check_engineering(gate)
    def test_fractional_native_fs_window(self):
        with tempfile.TemporaryDirectory(prefix='robustness_fractional_') as tmp:
            root=Path(tmp);trial=root/'trials/fractional';trial.mkdir(parents=True)
            fs=100.125;n=2040;lo=13;c=configuration()
            p=np.zeros((n,3,3));p[:,:,0]=np.arange(n)[:,None]/fs
            r=marker_speed(p,np.zeros((n,3)),fs,lo+1,20,1.,c['baseline'])
            self.assertEqual(r['raw_indices'],[13,2016])
            np.savez_compressed(trial/'speed.npz',speed_mm_s=r['speed'],centroid_xy_mm=r['centroid_xy_mm'],raw_indices=r['raw_indices'],interval_indices=r['interval_indices'],fs=fs,filter_sos=r['filter_sos'])
            row=dict(job_id='fractional',fs=fs,start_1based=lo+1,analysis_seconds=20,raw_indices=r['raw_indices'],interval_indices=r['interval_indices'],exposure_s=r['exposure_s'])
            for result in (cached_trial(root,row,c),cache_axis(trial/'speed.npz',row,c)):
                self.assertEqual((len(result[0]),result[1],result[2]),(2002,fs,13))
    def test_source_links_and_cached_axis(self):
        with tempfile.TemporaryDirectory(prefix='robustness_io_') as tmp:
            root=Path(tmp);c,rows=f.build(root,configuration());paths=sources(root,c)
            self.assertEqual(len(recording_rows(paths['speed_report'],c)),5)
            s,fs,lo=cached_trial(paths['speed_report'],rows[0],c)
            self.assertEqual((len(s),fs,lo),(1999,100.,13))
            bad=copy.deepcopy(c);bad['input_policy']['source_roles'][0]['seal_sha256']='a'*64
            with self.assertRaises(ValueError):sources(root,bad)

    def test_score_policy_and_packbits(self):
        with tempfile.TemporaryDirectory(prefix='robustness_bits_') as tmp:
            p=Path(tmp)/'mask.npz';masks=dict(a=np.array([1,0,1,0,0,1,0,1,1,0,1],bool))
            packed_masks(p,masks,200,13)
            with np.load(p,allow_pickle=False) as z:
                self.assertEqual(int(z['n']),11);np.testing.assert_array_equal(np.unpackbits(z['packed'][0],bitorder='little')[:11].astype(bool),masks['a'])
            c=configuration();c['judgement']['score_gate']='OPEN';q=Path(tmp)/'bad.json';dump(q,c)
            with self.assertRaises(ValueError):configuration(q)


if __name__=='__main__':unittest.main(verbosity=2)
