"""Synthetic semantic corrections; no participant data."""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from asymmetry_emg_semantics import correct_labels,quality_flags,numbers


class SemanticChecks(unittest.TestCase):
    def test_delivery_preserves_sealed_models_and_corrects_flags(self):
        from asymmetry_exploration_report import main
        from asymmetry_exploration_run import save
        from reproduction_io import new_archive,seal,sha,load,verify_archive,snapshot
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'synthetic_study';root.mkdir()
            staging=root/'1.Motion/synthetic.xlsx';staging.parent.mkdir();staging.write_bytes(b'fiction staging')
            previous=new_archive(root,root/'6.Reproducibility/finger_mr_score_preflight_20261202_01')
            save(previous/'run.json',dict(source_snapshots={'1.Motion/synthetic.xlsx':snapshot(staging)}))
            previous_pin=seal(previous)
            upstream=new_archive(root,root/'analysis')
            save(upstream/'run.json',dict(prior_archives=[dict(path=previous.relative_to(root).as_posix(),seal_sha256=previous_pin)]))
            for name in ('performance_models','trial_metrics','emg_models'):
                save(upstream/(name+'.json'),{'Fiction/median_frequency/muscle':{'beta':-3.}})
            save(upstream/'legacy_emg_trial_values.json',{'GridShot/median_frequency/muscle':{'fiction':-2.}})
            save(upstream/'legacy_emg_quality_flags.json',[{'value':-2.}])
            pd.DataFrame([dict(task='GridShot',muscle='Biceps Brachii',metric='median_frequency',
                              angle_emg_beta_sd_per_degree=-.2)]).to_csv(upstream/'emg_summary.csv',index=False)
            for name in ('within_subject.png','paired_angles.png'):(upstream/name).write_bytes(b'synthetic figure bytes')
            (upstream/'REPORT.md').write_text('# Fiction\n\n## 範圍與可解讀性\n\n舊EMG儲存品質flags共 1 個\n\n![figure](emg_heatmap.png)\n',encoding='utf-8')
            (upstream/'REPORT.html').write_text('<h2>範圍與可解讀性</h2>舊EMG儲存品質flags共 1 個',encoding='utf-8')
            pin=seal(upstream);out=root/'report'
            code=main(['--data-root',str(root),'--analysis',str(upstream),'--output',str(out)])
            self.assertEqual(code,0)
            self.assertEqual(load(out/'legacy_emg_quality_flags.json'),[])
            self.assertEqual(load(out/'emg_models.json')['Fiction/median_frequency_slope/muscle']['beta'],-3.)
            self.assertEqual(sha(upstream/'FINAL_HASHES.json'),pin)
            self.assertTrue(load(out/'staging_source_revalidation.json')[0]['unchanged'])
            verify_archive(out)

    def test_simultaneous_labels_do_not_cascade(self):
        source={'Fiction/median_frequency/muscle':{'metric':'median_frequency','beta':-3.},
                'Fiction/frequency_slope/muscle':{'metric':'frequency_slope','beta':2.}}
        fixed=correct_labels(source)
        self.assertIn('Fiction/median_frequency_slope/muscle',fixed)
        self.assertEqual(fixed['Fiction/frequency_slope/muscle'] if 'Fiction/frequency_slope/muscle' in fixed else None,None)
        self.assertEqual(fixed['Fiction/amplitude_slope/muscle']['metric'],'amplitude_slope')
        self.assertEqual(numbers(source),numbers(fixed))

    def test_negative_slopes_are_valid_signs(self):
        values={'Fiction/median_frequency_slope/muscle':{'a':-5.},
                'Fiction/amplitude_slope/muscle':{'a':-3.},
                'Fiction/mean/muscle':{'a':-2.},'Fiction/max/muscle':{'b':2e13}}
        flags=quality_flags(values)
        self.assertEqual(len(flags),2)
        self.assertEqual({x['key'].split('/')[1] for x in flags},{'mean','max'})

    def test_other_metadata_unchanged(self):
        from asymmetry_exploration_run import SHEETS
        self.assertEqual(SHEETS['MedFreq'],('median_frequency_slope',))
        self.assertEqual(SHEETS['iMVCslope'],('amplitude_slope',))
        self.assertEqual(correct_labels('MedFreq / iMVCslope / theta_W'),'MedFreq / iMVCslope / theta_W')
        self.assertEqual(correct_labels('already_median_frequency_slope'),'already_median_frequency_slope')


if __name__=='__main__':unittest.main()
