"""Analytic/independent oracles only; no real-subject fixtures."""
import sys
from pathlib import Path
import tempfile
import struct
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy import signal
import ezc3d
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from emg_cohort import (FloatC3D,segment_indices,task_emg_start,amplitude,bandpassed,
                        mvc_reference,reference_ratio,paired_effect,PARAMETERS)
from cortex_timing import timestamp_window


class EMGCohortChecks(unittest.TestCase):
    def test_halfopen_and_sync_known_clock(self):
        # Stage 101 at 100 Hz is t=1 s, pulse at analog index 400 is .2 s.
        start=task_emg_start(101,100,400,2000)
        self.assertAlmostEqual(start,.8)
        self.assertEqual(segment_indices(2000,6000,start,2),(1600,5600))
        ts=np.arange(6000)/2000
        local=timestamp_window(ts,np.ones(6000),start,start+2)
        self.assertEqual(local['emg_slice'],[1600,5600])
        with self.assertRaises(ValueError): segment_indices(2000,5000,start,2)
        ts[2500]=np.nan
        with self.assertRaises(ValueError): timestamp_window(ts,np.ones(6000),start,start+2)

    def test_sine_frequency_response_and_scale(self):
        fs=2000.; t=np.arange(20000)/fs; x=3*np.sin(2*np.pi*100*t)
        y=bandpassed(x,fs)
        # Independent transfer-function response: filtfilt squares one-pass gain.
        b,a=signal.butter(2,PARAMETERS['bandpass_hz'],btype='bandpass',fs=fs)
        _,h=signal.freqz(b,a,worN=[100],fs=fs)
        expected=3/np.sqrt(2)*abs(h[0])**2
        self.assertLess(abs(np.sqrt(np.mean(y[2000:-2000]**2))-expected),1e-8)
        first,_=amplitude(x,fs,'Vicon'); scaled,_=amplitude(7*x,fs,'Vicon')
        self.assertAlmostEqual(scaled['rms']/first['rms'],7,places=10)
        # Mean(abs(sine))=2A/pi is distinguishable from RMS=A/sqrt(2).
        self.assertGreater(first['rms']/first['mean_rectified'],1.09)

    def test_mvc_analytic_and_units(self):
        y=np.r_[np.zeros(1000),np.tile([3.,-3.],500),np.zeros(1000)]
        ref=mvc_reference(y,2000)
        self.assertEqual(ref['raw_start'],1000)
        self.assertEqual(ref['value'],3)
        self.assertEqual(reference_ratio(1.5,ref['value']),50)
        self.assertEqual(reference_ratio(1.5e6,3e6),50)
        self.assertEqual(reference_ratio(6,3),200)
        for bad in (0,-1,np.nan):
            with self.assertRaises(ValueError): reference_ratio(1,bad)

    def test_c3d_against_ezc3d_scaled_interleaving(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=ezc3d.c3d(); c['parameters']['POINT']['RATE']['value']=[100]
            c['parameters']['POINT']['LABELS']['value']=['p']
            c['parameters']['ANALOG']['RATE']['value']=[2000]
            c['parameters']['ANALOG']['LABELS']['value']=['one','two']
            c['parameters']['ANALOG']['UNITS']['value']=['V','mV']
            c['parameters']['ANALOG']['SCALE']['value']=[.25,2.]
            c['parameters']['ANALOG']['OFFSET']['value']=[7,-3]
            c['parameters']['ANALOG']['GEN_SCALE']['value']=[.5]
            c['data']['points']=np.ones((4,1,7))
            x=np.stack([np.arange(140)/100-1,np.arange(140)*-.031+2])
            c['data']['analogs']=x[None,:,:]
            c['header']['points']['first_frame']=42
            p=Path(tmp)/'known.c3d'; c.write(str(p))
            # ezc3d's writer resets offsets. Inject a nonzero offset in the
            # generated parameter payload, then let its reader be the oracle.
            blob=bytearray(p.read_bytes()); label=blob.find(b'OFFSET')
            self.assertGreater(label,0)
            payload=label+len(b'OFFSET')+2
            self.assertEqual(list(blob[payload:payload+3]),[2,1,2])
            struct.pack_into('<2h',blob,payload+3,7,3); p.write_bytes(blob)
            oracle=ezc3d.c3d(str(p)); actual=FloatC3D(p)
            try:
                self.assertEqual(actual.frames,7)
                self.assertEqual(actual.fa,2000)
                assert_allclose(actual.channel(0),oracle['data']['analogs'][0,0],atol=1e-10)
                assert_allclose(actual.channel(1),oracle['data']['analogs'][0,1],atol=1e-10)
                self.assertEqual(actual.p['ANALOG:OFFSET'],[7,3])
                # Header first_frame must never offset the recording-relative task window.
                self.assertEqual(segment_indices(actual.fa,140,0,.02),(0,40))
            finally: actual.close()

    def test_pairing_uses_people_exact_randomization(self):
        r=paired_effect([1.,1.,1.])
        self.assertEqual(r['geometric_ratio'],2)
        self.assertEqual(r['p'],.25) # two extreme sign patterns among eight
        self.assertEqual(r['n'],3)

    def test_within_model_known_slope_between_person_shift(self):
        import pandas as pd
        from emg_cohort_analysis import fit_within
        rows=[]
        for s in range(8):
            for c in ['B','I','DA','HS']:
                for k in range(3):
                    theta=s*3+k+2*(c=='I')
                    rows.append(dict(subject=str(s),score_subject=str(s),system='synthetic',task='test',
                        condition=c,muscle='test',trial=str((s,c,k)),angle_mean_degrees=theta,
                        rms=np.exp(s*.1+.02*theta+.2*(c=='I'))))
        f=pd.DataFrame(rows); answer,d=fit_within(f)
        self.assertAlmostEqual(answer['beta_log_per_degree'],.02,places=10)
        self.assertEqual(answer['n_subjects'],8)
        f.angle_mean_degrees+=f.subject.astype(int)*19
        shifted,_=fit_within(f)
        self.assertAlmostEqual(shifted['beta_log_per_degree'],.02,places=10)
        self.assertEqual(len(d),96)
        small,_=fit_within(f[f.subject.isin(['0','1'])])
        self.assertEqual(small['status'],'INSUFFICIENT_SUBJECTS')


if __name__=='__main__': unittest.main(verbosity=2)
