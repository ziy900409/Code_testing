"""Pure-synthetic pipeline tests for gridshot_jasa_report and gridshot_jasa_run."""
from __future__ import annotations

from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

from gridshot_jasa_report import FIGURE_SPECS, generate_report_and_figures
from gridshot_jasa_run import (
    compute_cortex_order_metadata,
    parse_recording_date,
    prepare_output_archive,
    require_vicon_confirmation,
)
from gridshot_jasa_signal import ALL_MUSCLES, PRIMARY_MUSCLES, SECONDARY_MUSCLES
from gridshot_jasa_stats import run_all_contrasts_and_sensitivities
from reproduction_io import ReproductionError


def _make_synthetic_cohort(seed: int = 20261211):
    """Build a 100% synthetic 12-subject (8 Vicon + 4 Cortex) GridShot JASA dataset."""
    rng = np.random.default_rng(seed)
    subjects = [(f'SYN_V{i:02d}', 'Vicon') for i in range(1, 9)] + [
        (f'SYN_C{i:02d}', 'Cortex') for i in range(1, 5)
    ]
    conditions = ('B', 'I', 'DA', 'HS')
    variants = (
        ('primary_10s_notched', True, 10.0),
        ('sens_10s_unnotched', False, 10.0),
        ('sens_5s_notched', True, 5.0),
    )

    channel_rows = []
    epoch_rows = []
    kinematics_rows = []

    for s_idx, (subj, system) in enumerate(subjects):
        subj_mdf_base = -8.0 + rng.normal(0.0, 1.5)
        subj_rms_base = 10.0 + rng.normal(0.0, 2.0)
        for cond in conditions:
            trial_id = f'{subj}_GridShot_{cond}_01'
            # Synthetic condition effect: B slightly less fatigue on primary muscles
            cond_mdf_shift = 2.5 if cond == 'B' else -0.5 * (1 + conditions.index(cond))
            cond_rms_shift = -2.0 if cond == 'B' else 1.2 * conditions.index(cond)

            # Kinematics 10s & 5s
            slope_spd = -3.0 + (0.6 if cond == 'B' else -0.4) + rng.normal(0.0, 1.2)
            for ep_sec in (10.0, 5.0):
                n_ep = int(round(150.0 / ep_sec))
                kinematics_rows.append(dict(
                    trial=trial_id,
                    subject=subj,
                    system=system,
                    task='GridShot',
                    condition=cond,
                    status='VALID',
                    reason=None,
                    fs_hz=120.0 if system == 'Vicon' else 200.0,
                    epoch_sec=ep_sec,
                    valid_epochs=n_ep,
                    total_epochs=n_ep,
                    speed_0_mm_s=350.0 + s_idx * 5.0,
                    mean_speed_mm_s=340.0 + s_idx * 5.0,
                    total_path_mm=51000.0,
                    slope_speed_pct_min=float(slope_spd + rng.normal(0.0, 0.2)),
                    theilsen_speed_pct_min=float(slope_spd + rng.normal(0.0, 0.25)),
                    slope_speed_mm_s_min=float(slope_spd * 3.5),
                ))
                if ep_sec == 10.0:
                    for k in range(n_ep):
                        t_mid = ((k + 0.5) * ep_sec) / 60.0
                        epoch_rows.append(dict(
                            trial=trial_id,
                            subject=subj,
                            system=system,
                            task='GridShot',
                            condition=cond,
                            record_type='kinematics_speed',
                            variant='kinematics_10s',
                            muscle='__MOUSE_SPEED__',
                            epoch_sec=10.0,
                            epoch_index=k,
                            t_mid_min=t_mid,
                            speed_pct=float(slope_spd * (t_mid - 0.25) + rng.normal(0.0, 1.0)),
                        ))

            for m_idx, muscle in enumerate(ALL_MUSCLES):
                is_prox = muscle in SECONDARY_MUSCLES
                low_snr = bool(is_prox and (s_idx % 3 == 0))
                base_mdf_slope = subj_mdf_base + (cond_mdf_shift if not is_prox else 0.0) + rng.normal(0.0, 2.2)
                base_rms_slope = subj_rms_base + (cond_rms_shift if not is_prox else 0.0) + rng.normal(0.0, 2.8)
                for variant_name, apply_notch, ep_sec in variants:
                    noise_v = rng.normal(0.0, 0.35) if variant_name != 'primary_10s_notched' else 0.0
                    s_mdf = float(base_mdf_slope + noise_v)
                    s_rms = float(base_rms_slope - noise_v)
                    s_mnf = float(s_mdf * 0.92 + rng.normal(0.0, 0.4))
                    if s_rms > 0 and s_mdf < 0:
                        quad = 'Fatigue'
                    elif s_rms > 0 and s_mdf >= 0:
                        quad = 'Force_Increase'
                    elif s_rms <= 0 and s_mdf >= 0:
                        quad = 'Force_Decrease'
                    else:
                        quad = 'Recovery'

                    n_ep = int(round(150.0 / ep_sec))
                    channel_rows.append(dict(
                        trial=trial_id,
                        subject=subj,
                        system=system,
                        task='GridShot',
                        condition=cond,
                        muscle=muscle,
                        muscle_tier='primary' if muscle in PRIMARY_MUSCLES else 'secondary',
                        variant=variant_name,
                        status='VALID',
                        reason=None,
                        fs=2000.0 if system == 'Vicon' else 2148.1481,
                        fs_hz=2000.0 if system == 'Vicon' else 2148.1481,
                        unit='V',
                        apply_notch=apply_notch,
                        epoch_sec=ep_sec,
                        raw_bad_fraction=0.002,
                        guarded_bad_fraction=0.005,
                        n_raw_bad_runs=1,
                        max_raw_bad_run_ms=8.0,
                        bandpass_power_fraction=0.10 if low_snr else 0.72,
                        rms_uv=3.5 if low_snr else 42.0,
                        notch_rms_uv=3.2 if low_snr else 39.5,
                        low_snr_flag=low_snr,
                        valid_epochs=n_ep,
                        total_epochs=n_ep,
                        first_30s_valid_epochs=3 if ep_sec == 10.0 else 6,
                        last_30s_valid_epochs=3 if ep_sec == 10.0 else 6,
                        rms_0=4e-5,
                        mdf_0=95.0,
                        mnf_0=112.0,
                        slope_rms_pct_min=s_rms,
                        slope_mdf_pct_min=s_mdf,
                        slope_mnf_pct_min=s_mnf,
                        slope_mdf_hz_min=s_mdf * 0.95,
                        slope_rms_log2_min=s_rms / 100.0,
                        theilsen_rms_pct_min=s_rms + float(rng.normal(0.0, 0.3)),
                        theilsen_mdf_pct_min=s_mdf + float(rng.normal(0.0, 0.3)),
                        jasa_quadrant=quad,
                        jasa_fatigue_index=float(s_rms - s_mdf),
                    ))
                    if variant_name == 'primary_10s_notched':
                        for k in range(n_ep):
                            t_mid = ((k + 0.5) * ep_sec) / 60.0
                            epoch_rows.append(dict(
                                trial=trial_id,
                                subject=subj,
                                system=system,
                                task='GridShot',
                                condition=cond,
                                record_type='emg',
                                variant=variant_name,
                                muscle=muscle,
                                epoch_sec=ep_sec,
                                epoch_index=k,
                                t_mid_min=t_mid,
                                mdf_pct=float(s_mdf * (t_mid - 0.25) + rng.normal(0.0, 1.5)),
                                rms_pct=float(s_rms * (t_mid - 0.25) + rng.normal(0.0, 2.0)),
                            ))

    # Synthetic Cortex RecordingDate metadata (including one extra retake + one short rest < 60s)
    cortex_recs = []
    for c_i in range(1, 5):
        subj = f'SYN_C{c_i:02d}'
        cond_seq = ['B', 'I', 'DA', 'HS'] if c_i % 2 == 1 else ['HS', 'DA', 'I', 'B']
        base_minute = 0
        for pos, cond in enumerate(cond_seq):
            if c_i == 2 and pos == 2:
                # Extra unselected retake right before DA with short rest (30 s after 160 s recording)
                cortex_recs.append(dict(
                    subject=subj,
                    condition='',
                    trial='',
                    is_selected=False,
                    recording_date_raw=f'2026-01-0{c_i} 10:{base_minute:02d}:00',
                    duration_s=160.0,
                    file_relpath=f'3.EMG/{subj}/SYN_{subj}_GridShot_retake.csv',
                ))
                base_minute += 3  # 180 s start-to-start -> 180 - 160 = 20 s rest (< 60 s)
            cortex_recs.append(dict(
                subject=subj,
                condition=cond,
                trial=f'{subj}_GridShot_{cond}_01',
                is_selected=True,
                recording_date_raw=f'2026-01-0{c_i} 10:{base_minute:02d}:00',
                duration_s=160.0,
                file_relpath=f'3.EMG/{subj}/SYN_{subj}_GridShot_{cond}.csv',
            ))
            base_minute += 5  # 300 s start-to-start -> 140 s rest

    cortex_meta_df, _ = compute_cortex_order_metadata(cortex_recs)
    return (
        pd.DataFrame(channel_rows),
        pd.DataFrame(epoch_rows),
        pd.DataFrame(kinematics_rows),
        cortex_meta_df,
    )


class TestGridShotJasaReportPipeline(unittest.TestCase):
    def test_generate_report_and_figures_synthetic_12_subjects(self):
        channel_df, epoch_df, kinematics_df, cortex_meta_df = _make_synthetic_cohort()
        stats_bundle = run_all_contrasts_and_sensitivities(
            channel_df,
            kinematics_df=kinematics_df,
            cortex_meta_df=cortex_meta_df,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / 'stage_synth'
            manifest = generate_report_and_figures(
                out_dir=out_dir,
                channel_df=channel_df,
                epoch_df=epoch_df,
                kinematics_df=kinematics_df,
                stats_bundle=stats_bundle,
                cortex_meta_df=cortex_meta_df,
                run_meta={'analysis_date': '2026-12-11', 'method_status': 'PROVISIONAL'},
            )

            # All 5 PNG + 5 SVG files exist and are non-empty
            self.assertEqual(len(manifest['figures']), 10)
            for stem, _ in FIGURE_SPECS:
                for ext in ('.png', '.svg'):
                    rel = f'figures/{stem}{ext}'
                    self.assertIn(rel, manifest['figures'])
                    fpath = out_dir / rel
                    self.assertTrue(fpath.is_file(), f'Missing figure: {rel}')
                    self.assertGreater(fpath.stat().st_size, 500, f'Empty figure: {rel}')

            # REPORT.md and REPORT.html exist, contain PROVISIONAL, and have no broken links
            md_path = Path(manifest['report_md'])
            html_path = Path(manifest['report_html'])
            self.assertTrue(md_path.is_file())
            self.assertTrue(html_path.is_file())

            md_text = md_path.read_text(encoding='utf-8')
            html_text = html_path.read_text(encoding='utf-8')
            self.assertIn('PROVISIONAL', md_text)
            self.assertIn('PROVISIONAL', html_text)
            self.assertIn('ORDER_UNVERIFIED', md_text)
            self.assertIn('ORDER_UNVERIFIED', html_text)

            md_links = re.findall(r'!\[[^\]]*\]\((figures/[^)]+)\)', md_text)
            self.assertEqual(len(md_links), len(FIGURE_SPECS))
            for rel in md_links:
                target = out_dir / rel
                self.assertTrue(target.is_file(), f'Broken MD figure link: {rel}')
                self.assertGreater(target.stat().st_size, 0)

            html_srcs = re.findall(r'src="(figures/[^"]+)"', html_text)
            html_hrefs = re.findall(r'href="(figures/[^"]+)"', html_text)
            self.assertEqual(len(html_srcs), len(FIGURE_SPECS))
            self.assertEqual(len(html_hrefs), len(FIGURE_SPECS))
            for rel in html_srcs + html_hrefs:
                target = out_dir / rel
                self.assertTrue(target.is_file(), f'Broken HTML figure link: {rel}')
                self.assertGreater(target.stat().st_size, 0)


class TestGridShotJasaRunGuards(unittest.TestCase):
    def test_prepare_output_archive_rejects_outside_root_and_existing_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = tmp_path / 'study_root'
            data_root.mkdir()
            outside = tmp_path / 'outside_stage'

            # Reject output outside data_root
            with self.assertRaises(ReproductionError):
                prepare_output_archive(data_root, outside)

            # Valid new output inside data_root
            valid_out = data_root / '6.Reproducibility' / 'gridshot_jasa_test_01'
            created = prepare_output_archive(data_root, valid_out)
            self.assertEqual(created, valid_out.resolve())
            self.assertTrue((created / 'INCOMPLETE').is_file())

            # Reject already-existing output directory (append-only guard)
            with self.assertRaises(ReproductionError):
                prepare_output_archive(data_root, valid_out)

    def test_require_vicon_confirmation_guard(self):
        vicon_trials = [{'system': 'Vicon', 'task': 'GridShot'}]
        cortex_trials = [{'system': 'Cortex', 'task': 'GridShot'}]

        with self.assertRaises(ValueError):
            require_vicon_confirmation(vicon_trials, confirmed=False)
        require_vicon_confirmation(vicon_trials, confirmed=True)
        require_vicon_confirmation(cortex_trials, confirmed=False)

    def test_cortex_recording_date_parsing_and_order_rest_calculation(self):
        self.assertIsNotNone(parse_recording_date('2026-03-15 14:23:10'))
        self.assertIsNotNone(parse_recording_date('03/15/2026 14:23:10'))
        self.assertIsNotNone(parse_recording_date('2026-03-15T14:23:10.500'))
        self.assertIsNone(parse_recording_date(''))
        self.assertIsNone(parse_recording_date(None))

        # Deliberately out-of-order inputs + an extra retake before DA causing 25 s short rest
        records = [
            dict(
                subject='SYN_C01',
                condition='DA',
                trial='T_DA',
                is_selected=True,
                recording_date_raw='2026-03-15 10:12:00',
                duration_s=160.0,
                file_relpath='3.EMG/SYN_C01/da.csv',
            ),
            dict(
                subject='SYN_C01',
                condition='B',
                trial='T_B',
                is_selected=True,
                recording_date_raw='2026-03-15 10:00:00',
                duration_s=160.0,
                file_relpath='3.EMG/SYN_C01/b.csv',
            ),
            dict(
                subject='SYN_C01',
                condition='I',
                trial='T_I',
                is_selected=True,
                recording_date_raw='2026-03-15 10:05:00',
                duration_s=160.0,
                file_relpath='3.EMG/SYN_C01/i.csv',
            ),
            dict(
                subject='SYN_C01',
                condition='',
                trial='',
                is_selected=False,
                recording_date_raw='2026-03-15 10:09:00',
                duration_s=155.0,
                file_relpath='3.EMG/SYN_C01/retake.csv',
            ),
            dict(
                subject='SYN_C02',
                condition='B',
                trial='T2_B',
                is_selected=True,
                recording_date_raw='',
                duration_s=160.0,
                file_relpath='3.EMG/SYN_C02/b.csv',
            ),
        ]

        selected_df, inventory = compute_cortex_order_metadata(records)
        self.assertEqual(len(inventory), 5)
        self.assertEqual(len(selected_df), 4)  # Unselected retake excluded from selected_df
        self.assertFalse(selected_df.duplicated(subset=['subject', 'condition']).any())

        c1 = selected_df[selected_df['subject'] == 'SYN_C01'].set_index('condition')
        self.assertEqual(int(c1.loc['B', 'condition_order_index']), 1)
        self.assertEqual(int(c1.loc['I', 'condition_order_index']), 2)
        self.assertEqual(int(c1.loc['DA', 'condition_order_index']), 3)
        self.assertTrue(bool(c1.loc['B', 'has_extra_retake_subject']))
        self.assertEqual(int(c1.loc['B', 'n_gridshot_files_in_dir']), 4)

        # B is first: rest_before_s is NaN, short_rest_flag is False
        self.assertTrue(np.isnan(c1.loc['B', 'rest_before_s']))
        self.assertFalse(bool(c1.loc['B', 'short_rest_flag']))

        # I starts 300s after B (duration 160s) -> rest = 140s (not short)
        self.assertAlmostEqual(float(c1.loc['I', 'rest_before_s']), 140.0, places=6)
        self.assertFalse(bool(c1.loc['I', 'short_rest_flag']))

        # DA starts 180s after unselected retake (duration 155s) -> rest = 25s (< 60s -> short!)
        self.assertAlmostEqual(float(c1.loc['DA', 'rest_before_s']), 25.0, places=6)
        self.assertTrue(bool(c1.loc['DA', 'short_rest_flag']))

        # SYN_C02 has missing RecordingDate -> ORDER_UNVERIFIED
        c2 = selected_df[selected_df['subject'] == 'SYN_C02'].iloc[0]
        self.assertEqual(c2['order_status'], 'ORDER_UNVERIFIED')
        self.assertFalse(bool(c2['has_extra_retake_subject']))
        self.assertFalse(bool(c2['short_rest_flag']))


if __name__ == '__main__':
    unittest.main()
