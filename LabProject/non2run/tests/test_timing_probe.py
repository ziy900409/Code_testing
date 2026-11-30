"""Only synthetic participant stand-ins, never copied from the study."""
from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import timing_probe as probe
from repro_audit import write_csv


class ProbeTests(unittest.TestCase):
    def test_staging_sources_exclude_excel_lock_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/'1.Motion'/'2.Cortex'; folder.mkdir(parents=True)
            for name in ['synthetic_Staging.xlsx', '~$synthetic_Staging.xlsx', 'unrelated.xlsx']:
                (folder/name).write_text('synthetic', encoding='utf-8')
            self.assertEqual([p.name for p in probe.staging_workbooks(root)], ['synthetic_Staging.xlsx'])

    def test_destination_guards_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); data=root/'data'; data.mkdir()
            existing=data/'existing'; existing.mkdir(); (existing/'sentinel').write_text('synthetic')
            for dest in [root/'escape',existing,probe.REPO/'fixture_report']:
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    result=probe.main(['--data-root',str(data),'--output',str(dest),'--window-seconds','2'])
                self.assertEqual(result,2)
                self.assertNotIn(str(data),out.getvalue())
            self.assertEqual((existing/'sentinel').read_text(),'synthetic')
            self.assertFalse((root/'escape').exists())

    def test_csv_gaps_are_reported_without_dropna_or_zero_trimming(self):
        with tempfile.TemporaryDirectory() as d:
            t=1.2+np.arange(1000)/1200
            t[800]=np.nan
            data=pd.DataFrame({'time_a':t,'sensor EMG':np.zeros(1000)})
            p=Path(d)/'synthetic.csv'; data.to_csv(p,index=False)
            before=p.read_bytes()
            rows,axes=probe.csv_clocks(p,.1)
            self.assertEqual(rows[0]['internal_missing_timestamps'],1)
            self.assertEqual(rows[0]['full_clock_status'],'blocked_internal_missing')
            self.assertEqual(rows[0]['prefix_rows'],[0,800])
            self.assertEqual(rows[0]['local_window_status'],'covered')
            self.assertEqual(axes[0][1].count,800)
            self.assertAlmostEqual(axes[0][1].t0,1.2)
            self.assertEqual(p.read_bytes(),before)

    def test_source_completeness_uses_unique_full_match_and_keeps_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); audit=root/'audit';audit.mkdir()
            identities=[]; recordings=[]; stages=[]; emgs=[]
            for system in ['Vicon','Cortex']:
                canonical=system+':synthetic'
                sources={k:system+'/'+k+'.txt' for k in ['tpose_elbow','tpose_hand','mvc','motion','emg']}
                for relative in sources.values():
                    p=root/relative;p.parent.mkdir(exist_ok=True);p.write_text('synthetic')
                identities.append({'canonical_id':canonical,'calibration':{k:[sources[k]] for k in ['tpose_elbow','tpose_hand']},'mvc_exists':True,'mvc_path':sources['mvc']})
                recordings.append({'canonical_id':canonical,'system':system,'primary_export':True,'task':'synthetic_task','path':sources['motion'],'filename':'motion.txt'})
                if system=='Cortex':
                    stages.append({'canonical_id':canonical,'motion_filename':'motion.txt','emg_filename':'emg.txt','is_task':True,'motion_exists':True,'emg_exists':True,'start_valid':True,'capture_trial':8,'staging_trial':2})
                    emgs.append({'canonical_id':canonical,'filename':'emg.txt','path':sources['emg']})
            for name,rows in [('identity_map.csv',identities),('raw_inventory.csv',recordings),('staging_links.csv',stages),('emg_inventory.csv',emgs)]: write_csv(audit/name,rows)
            selected=probe.complete_sources(root,audit)
            self.assertEqual(len(selected),2)
            self.assertEqual(selected[1]['staging']['capture_trial'],'8')
            self.assertEqual(selected[1]['staging']['staging_trial'],'2')
            paths=[r['sources']['motion'] for r in selected]
            self.assertEqual(len(probe.complete_sources(root,audit,paths)),2)
            with self.assertRaises(ValueError):probe.complete_sources(root,audit,[paths[0],'missing'])
            # A duplicate stage link is ambiguous and must block selection.
            write_csv(audit/'staging_links.csv',stages*2)
            with self.assertRaises(ValueError):probe.complete_sources(root,audit)


if __name__=='__main__':unittest.main()
