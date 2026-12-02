"""MR role correction with inherited mathematical acceptance; no study files."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parent)]
import finger_mr_angle as mr
import test_finger_angle_score as old


class MRTests(old.FourMarkerTests):
    def setUp(self):
        self.patch=patch.multiple(old,ROLES=mr.ROLES,FILTER=mr.FILTER,locate_four=mr.locate_four,
                                  window_four=mr.window_four,analyse_four=mr.analyse_four)
        self.patch.start();self.addCleanup(self.patch.stop)

    def test_label_roles(self):
        try:
            native=mr.locate_four(['RMD1','RMD2','RRG1','RRG2','MOS2'],'Vicon')
            nominal=mr.locate_four(list(mr.ROLES)+['M2'],'Cortex')
        except ValueError:self.fail('Valid MR source labels must resolve uniquely.')
        self.assertEqual(native,[0,1,2,3]);self.assertEqual(nominal,[0,1,2,3])
        for labels in (['RID1','RID2','RMD1','RMD2'],['RMD1','RMD2','RRD1','RRD2'],list(mr.ROLES)+['x:R.R.Finger2']):
            with self.assertRaises(ValueError):mr.locate_four(labels,'Vicon')

    def test_mr_is_not_im_and_four_named_markers(self):
        self.assertEqual(mr.ROLES,('R.M.Finger1','R.M.Finger2','R.R.Finger1','R.R.Finger2'))
        labels=['R.I.Finger1','R.I.Finger2',*mr.ROLES]
        p=np.zeros((2000,6,3))
        for k,angle in enumerate((5,30,110)):
            p[:,2*k]=[k*5,2,1]
            p[:,2*k+1]=p[:,2*k]+[np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle)),0]
        ids=mr.locate_four(labels,'Cortex')
        self.assertEqual(ids,[2,3,4,5])
        w=mr.window_four(p[:,ids],np.zeros((2000,4)),100,1,mr.ROLES,['invented']*4,'invented',np.repeat(np.arange(2000)[:,None],4,axis=1))
        r=mr.analyse_four(w,mr.FILTER)
        self.assertAlmostEqual(r['mean_angle'],80,places=7)
        self.assertGreater(abs(r['mean_angle']-25),50)


if __name__=='__main__':unittest.main()
