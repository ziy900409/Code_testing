"""Pure-synthetic tests for the researcher-supplied LargeFlick planned-order mapping (`--order-mapping`).

Covers `largeflick_run.parse_order_mapping_bytes` / `validate_order_mapping` /
`load_and_validate_order_mapping` (every fixed `ORDER_MAPPING_*` error code), the
`planned_slot_source` audit column and governance keys of
`build_cortex_order_audit_and_governance`, and an end-to-end synthetic run proving that the
mapping is descriptive only: every statistical CSV is byte-identical with and without it, the
post-seal validator still passes, and an invalid mapping leaves an INCOMPLETE stage with a fixed
failure code before any raw file is hashed.

Reuses the synthetic study-root builder of `test_largeflick_pipeline`. Contains zero real
participant IDs, source filenames, or empirical study values.
"""
from __future__ import annotations

import contextlib
from copy import deepcopy
import gc
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest

import openpyxl
import pandas as pd

_NON2RUN_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _NON2RUN_DIR / 'tools'
_TESTS_DIR = _NON2RUN_DIR / 'tests'
for _p in (_TOOLS_DIR, _TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import largeflick_run as lf_run  # noqa: E402
import largeflick_stats as lf_stats  # noqa: E402
import largeflick_validate as lf_validate  # noqa: E402
from reproduction_io import load, sha, verify_archive  # noqa: E402
from test_largeflick_pipeline import SYNTH_SUBJECTS, _build_synthetic_study_root  # noqa: E402


ODD_ORDER: list[str] = ['B', 'I', 'DA', 'HS']
EVEN_ORDER: list[str] = ['HS', 'DA', 'I', 'B']

# Every statistical / derived-data CSV written by largeflick_run that must not depend on the mapping.
STATISTICAL_CSVS: tuple[str, ...] = (
    'f1_distal_rms_contrasts.csv',
    'f2_distal_p95env_contrasts.csv',
    'f3_wrist_balance_contrasts.csv',
    'k1_kinematics_contrasts.csv',
    'performance_reference_contrasts.csv',
    'speed_efficiency_and_adjusted_contrasts.csv',
    'f4_fe_cr1_models.csv',
    'f4_fe_partials.csv',
    'sensitivities_consolidated.csv',
    'secondary_appendix_contrasts.csv',
    'subject_paired_differences.csv',
    'joint_subject_concordance.csv',
    'repeatability_within_condition_sd.csv',
    'snr_stratification_audit.csv',
    'system_coverage_summary.csv',
    'trial_kinematics_and_scores.csv',
    'trial_channel_emg.csv',
    'vicon_phase_split_emg.csv',
    'sensor_mapping.csv',
)

PLANNED_ORDER_COLUMNS: tuple[str, ...] = (
    'planned_slot',
    'planned_slot_source',
    'planned_condition_order',
    'planned_condition_sequence',
    'matches_planned_condition_order',
)

# Permuted but valid researcher mapping for the synthetic cohort of test_largeflick_pipeline
# (score subjects S1..S6 Vicon, S9..S12 Cortex; Order slot k plans ODD_ORDER if k is odd else
# EVEN_ORDER; every synthetic subject was recorded in the order of its own-number slot).
PERMUTED_MAPPING_CSV_ROWS: tuple[tuple[str, str], ...] = (
    ('S1', 'S8'),
    ('S2', 's07'),
    ('S3', ''),       # unknown -> RESEARCHER_MAPPING_UNKNOWN
    ('S4', 'S05'),
    ('S5', 'S4'),
    ('S6', 'S03'),
    ('S9', 'S2'),     # observed ODD vs planned EVEN -> False
    ('S10', 'S11'),   # observed EVEN vs planned ODD -> False
    ('S11', ''),      # unknown -> None
    ('S12', 'S06'),   # observed EVEN vs planned EVEN -> True
)
PERMUTED_EXPECTED: dict[str, str | None] = {
    'S1': 'S08', 'S2': 'S07', 'S3': None, 'S4': 'S05', 'S5': 'S04', 'S6': 'S03',
    'S9': 'S02', 'S10': 'S11', 'S11': None, 'S12': 'S06',
}


def _mapping_csv_bytes(
    rows: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
    header: str = 'score_subject,planned_slot',
    bom: bool = True,
    newline: str = '\r\n',
) -> bytes:
    lines = [header, *(','.join(r) for r in rows)]
    text = newline.join(lines) + newline
    return (b'\xef\xbb\xbf' if bom else b'') + text.encode('utf-8')


def _synthetic_planned_order_info(slots: range = range(1, 13)) -> dict[str, Any]:
    out: dict[str, dict[str, Any]] = {}
    for k in slots:
        seq = ODD_ORDER if k % 2 == 1 else EVEN_ORDER
        out[f'S{k:02d}'] = dict(
            slot_number=k,
            slot_label=f'S{k}',
            slot_canonical=f'S{k:02d}',
            planned_system='Vicon' if k <= 8 else 'Cortex',
            planned_conditions=list(seq),
            planned_sequence='->'.join(seq),
        )
    return dict(
        sheet_found=True,
        sheet_name='Order',
        planned_cohort_designation=dict(Vicon='S1..S8', Cortex='S9..S12'),
        slots=out,
    )


def _cortex_entries(subject: str, score_subject: str, order: list[str], day: int) -> list[dict[str, Any]]:
    """One selected Cortex trial per condition, 150 s apart (7-digit slash RecordingDate)."""
    entries: list[dict[str, Any]] = []
    for pos, cond in enumerate(order):
        minute = 10 + (pos * 150) // 60
        second = (pos * 150) % 60
        entries.append(
            dict(
                subject=subject,
                score_subject=score_subject,
                condition=cond,
                capture_trial=1,
                staging_trial=1,
                recording_date_raw=f'2025/02/{day:02d} 14:{minute:02d}:{second:02d}.123456{pos + 1}',
                duration_s=22.0,
                hpf_relpath=f'3.EMG/{subject}/{subject}_{cond}_01_emg.hpf',
                csv_relpath=f'3.EMG/{subject}/{subject}_{cond}_01_emg.csv',
                trigger_status='OK',
                trigger_sensitivity_same_onset=True,
            )
        )
    return entries


class TestOrderMappingParsing(unittest.TestCase):
    """Format, subject-coverage, and Order-sheet slot validation of the mapping CSV."""

    SUBJECTS: tuple[str, ...] = ('S1', 'S2', 'S9', 'S10', 'S11')

    def setUp(self) -> None:
        self.info = _synthetic_planned_order_info()

    def _validate(self, raw: bytes, subjects: tuple[str, ...] | None = None,
                  info: dict[str, Any] | None = None) -> dict[str, str | None]:
        entries = lf_run.parse_order_mapping_bytes(raw)
        return lf_run.validate_order_mapping(
            entries,
            list(self.SUBJECTS if subjects is None else subjects),
            self.info if info is None else info,
        )

    def _assert_code(self, code: str, raw: bytes, **kw: Any) -> None:
        with self.assertRaises(ValueError) as ctx:
            self._validate(raw, **kw)
        self.assertEqual(str(ctx.exception), code)

    def test_valid_mapping_bom_crlf_case_padding_and_blank_slot(self) -> None:
        raw = (
            b'\xef\xbb\xbf'
            b'score_subject,planned_slot\r\n'
            b'S1,S3\r\n'
            b' S2 , s04 \r\n'
            b'S9,S012\r\n'
            b'S10,\r\n'
            b'S11\r\n'
            b'\r\n'
            b',\r\n'
        )
        got = self._validate(raw)
        self.assertEqual(got, {'S1': 'S03', 'S10': None, 'S11': None, 'S2': 'S04', 'S9': 'S12'})
        self.assertEqual(list(got), sorted(got))

    def test_valid_mapping_without_bom_lf_newlines_and_trailing_empty_column(self) -> None:
        raw = _mapping_csv_bytes(
            [('S1', 'S1', ''), ('S2', 'S2', ''), ('S9', 'S9', ''), ('S10', 'S10', ''), ('S11', '', '')],
            header='score_subject,planned_slot,',
            bom=False,
            newline='\n',
        )
        got = self._validate(raw)
        self.assertEqual(got, {'S1': 'S01', 'S2': 'S02', 'S9': 'S09', 'S10': 'S10', 'S11': None})

    def test_header_invalid(self) -> None:
        rows = [('S1', 'S1'), ('S2', 'S2'), ('S9', 'S9'), ('S10', 'S10'), ('S11', 'S11')]
        for header in ('subject,planned_slot', 'planned_slot,score_subject', 'score_subject',
                       'score_subject,planned_slot,extra', 'Score_Subject,Planned_Slot'):
            with self.subTest(header=header):
                self._assert_code('ORDER_MAPPING_HEADER_INVALID', _mapping_csv_bytes(rows, header=header))
        self._assert_code('ORDER_MAPPING_HEADER_INVALID', b'')
        self._assert_code('ORDER_MAPPING_HEADER_INVALID', b'\xef\xbb\xbf')
        # Header must be the first row (no leading data / blank line).
        self._assert_code('ORDER_MAPPING_HEADER_INVALID', b'\r\nscore_subject,planned_slot\r\nS1,S1\r\n')

    def test_row_invalid_extra_field_or_blank_subject(self) -> None:
        self._assert_code(
            'ORDER_MAPPING_ROW_INVALID',
            _mapping_csv_bytes([('S1', 'S1', 'S2'), ('S2', 'S2')]),
        )
        self._assert_code('ORDER_MAPPING_ROW_INVALID', _mapping_csv_bytes([('S1', 'S1'), ('', 'S2')]))

    def test_slot_invalid(self) -> None:
        for bad in ('X5', 'S13', 'S0', 'NA', '3', 'S3a', '?'):
            with self.subTest(slot=bad):
                self._assert_code('ORDER_MAPPING_SLOT_INVALID', _mapping_csv_bytes([('S1', bad)]))

    def test_duplicate_subject(self) -> None:
        raw = _mapping_csv_bytes(
            [('S1', 'S1'), ('S2', 'S2'), ('S9', 'S9'), ('S10', 'S10'), ('S11', 'S11'), ('S1', '')]
        )
        self._assert_code('ORDER_MAPPING_DUPLICATE_SUBJECT', raw)
        with self.assertRaises(ValueError) as ctx:
            lf_run.validate_order_mapping([('S1', 'S01'), ('S1', 'S02')], ['S1'], self.info)
        self.assertEqual(str(ctx.exception), 'ORDER_MAPPING_DUPLICATE_SUBJECT')

    def test_missing_subject(self) -> None:
        raw = _mapping_csv_bytes([('S1', 'S1'), ('S2', 'S2'), ('S9', 'S9'), ('S10', 'S10')])
        self._assert_code('ORDER_MAPPING_MISSING_SUBJECT', raw)
        self._assert_code('ORDER_MAPPING_MISSING_SUBJECT', _mapping_csv_bytes([]))

    def test_unknown_subject(self) -> None:
        raw = _mapping_csv_bytes(
            [('S1', 'S1'), ('S2', 'S2'), ('S9', 'S9'), ('S10', 'S10'), ('S11', 'S11'), ('S99', '')]
        )
        self._assert_code('ORDER_MAPPING_UNKNOWN_SUBJECT', raw)
        # Subject codes are matched exactly as they appear in the score sheet (no renumbering).
        raw_padded = _mapping_csv_bytes(
            [('S01', 'S1'), ('S2', 'S2'), ('S9', 'S9'), ('S10', 'S10'), ('S11', 'S11')]
        )
        self._assert_code('ORDER_MAPPING_UNKNOWN_SUBJECT', raw_padded)

    def test_slot_not_in_order_sheet(self) -> None:
        raw = _mapping_csv_bytes([('S1', 'S1'), ('S2', 'S2'), ('S9', 'S9'), ('S10', 'S10'), ('S11', 'S12')])
        self._assert_code('ORDER_MAPPING_SLOT_NOT_IN_ORDER_SHEET', raw, info=_synthetic_planned_order_info(range(1, 12)))
        no_sheet = dict(sheet_found=False, sheet_name=None, slots={})
        self._assert_code('ORDER_MAPPING_SLOT_NOT_IN_ORDER_SHEET', raw, info=no_sheet)
        # All-blank slots are acceptable even without a parsed Order sheet.
        all_blank = _mapping_csv_bytes([('S1', ''), ('S2', ''), ('S9', ''), ('S10', ''), ('S11', '')])
        self.assertEqual(set(self._validate(all_blank, info=no_sheet).values()), {None})

    def test_slot_not_unique_after_normalisation(self) -> None:
        raw = _mapping_csv_bytes([('S1', 'S3'), ('S2', 'S03'), ('S9', 'S9'), ('S10', ''), ('S11', '')])
        self._assert_code('ORDER_MAPPING_SLOT_NOT_UNIQUE', raw)

    def test_not_utf8_and_malformed(self) -> None:
        self._assert_code('ORDER_MAPPING_NOT_UTF8', 'score_subject,planned_slot\r\n受試者,S1\r\n'.encode('cp950'))
        self._assert_code('ORDER_MAPPING_CSV_MALFORMED', b'score_subject,planned_slot\r\nS1,"S1\r\n')
        self._assert_code('ORDER_MAPPING_CSV_MALFORMED', b'score_subject,planned_slot\r\nS1,"S"1\r\n')
        # Well-formed quoting is accepted.
        got = self._validate(
            b'score_subject,planned_slot\r\n"S1","S1"\r\nS2,S2\r\nS9,"S9"\r\nS10,S10\r\n"S11",""\r\n'
        )
        self.assertEqual(got, {'S1': 'S01', 'S10': 'S10', 'S11': None, 'S2': 'S02', 'S9': 'S09'})

    def test_no_score_subjects(self) -> None:
        self._assert_code('ORDER_MAPPING_NO_SCORE_SUBJECTS', _mapping_csv_bytes([]), subjects=())

    def test_load_and_validate_order_mapping_dry_run_from_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix='lf_order_map_dry_') as tmp:
            tmp_p = Path(tmp)
            wb_path = tmp_p / 'order.xlsx'
            wb = openpyxl.Workbook()
            ws_order = wb.active
            ws_order.title = 'Order'
            ws_order.append(['Subject', 'CohortSystem', 'Cond1', 'Cond2', 'Cond3', 'Cond4'])
            for k in range(1, 13):
                ws_order.append([f'S{k}', 'Vicon' if k <= 8 else 'Cortex',
                                 *(ODD_ORDER if k % 2 == 1 else EVEN_ORDER)])
            wb.save(wb_path)
            wb.close()
            info = lf_run.parse_planned_order_sheet(wb_path)
            self.assertEqual(sorted(info['slots']), [f'S{k:02d}' for k in range(1, 13)])

            map_path = tmp_p / 'order_mapping.csv'
            map_path.write_bytes(
                _mapping_csv_bytes([('S1', 'S12'), ('S2', ''), ('S9', 'S1'), ('S10', 'S2'), ('S11', 'S3')])
            )
            before = map_path.read_bytes()
            got = lf_run.load_and_validate_order_mapping(map_path, list(self.SUBJECTS), info)
            self.assertEqual(got, {'S1': 'S12', 'S10': 'S02', 'S11': 'S03', 'S2': None, 'S9': 'S01'})
            self.assertEqual(map_path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in tmp_p.iterdir()), ['order.xlsx', 'order_mapping.csv'])

            with self.assertRaises(ValueError) as ctx:
                lf_run.load_and_validate_order_mapping(tmp_p / 'absent.csv', list(self.SUBJECTS), info)
            self.assertEqual(str(ctx.exception), 'ORDER_MAPPING_FILE_NOT_FOUND')

    def test_largeflick_score_subjects_uses_largeflick_sheet_rows_only(self) -> None:
        def _row(sheet: str, subject: Any) -> dict[str, Any]:
            return dict(sheet=sheet, excel_row=2, cells=dict(subject=dict(cell='A2', value=subject, cache=subject, type='s')))

        cells = [_row('LargeFlick', 'S2'), _row('LargeFlick', 'S10'), _row('LargeFlick', 'S2'),
                 _row('SmallFlick', 'S77'), _row('NotATaskSheet', 'S88')]
        self.assertEqual(lf_run.largeflick_score_subjects(cells), ['S10', 'S2'])

    def test_failure_code_from_exception(self) -> None:
        self.assertEqual(
            lf_run.failure_code_from_exception(ValueError('ORDER_MAPPING_UNKNOWN_SUBJECT')),
            'ORDER_MAPPING_UNKNOWN_SUBJECT',
        )
        for exc in (KeyError('S1'), ValueError('could not convert string'), ValueError('RAW:X'), None):
            self.assertEqual(lf_run.failure_code_from_exception(exc), 'UNCLASSIFIED_FAILURE')


class TestOrderAuditWithMapping(unittest.TestCase):
    """`build_cortex_order_audit_and_governance` with and without a researcher mapping."""

    VICON_META: tuple[dict[str, str], ...] = (
        dict(subject='SYN_VA', score_subject='S1', system='Vicon'),
        dict(subject='SYN_VB', score_subject='S2', system='Vicon'),
    )
    CORTEX_META: tuple[dict[str, str], ...] = (
        dict(subject='SYN_CA', score_subject='S9', system='Cortex'),
        dict(subject='SYN_CB', score_subject='S10', system='Cortex'),
    )

    def setUp(self) -> None:
        self.info = _synthetic_planned_order_info()
        # Each synthetic Cortex subject is recorded in the order of its own-number slot.
        self.trials = [
            *_cortex_entries('SYN_CA', 'S9', ODD_ORDER, 15),
            *_cortex_entries('SYN_CB', 'S10', EVEN_ORDER, 16),
        ]
        self.extra = {'SYN_CA': [], 'SYN_CB': []}
        self.meta = [dict(m) for m in (*self.VICON_META, *self.CORTEX_META)]

    def _build(self, mapping: dict[str, str | None] | None, **kw: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
        return lf_run.build_cortex_order_audit_and_governance(
            selected_cortex_trials=deepcopy(self.trials),
            extra_by_subject=deepcopy(self.extra),
            planned_order_info=self.info,
            all_subjects_meta=deepcopy(self.meta),
            order_workbook_rel='0.Document/order.xlsx',
            order_workbook_sha256='a' * 64,
            order_mapping=mapping,
            **kw,
        )

    def _rows(self, df: pd.DataFrame, subject: str, n_expected: int = 4) -> pd.DataFrame:
        sub = df[df['subject'] == subject]
        self.assertEqual(len(sub), n_expected, f'unexpected audit row count for {subject}')
        return sub

    @staticmethod
    def _subject_gov(gov: dict[str, Any], subject: str) -> dict[str, Any]:
        hits = [r for r in gov['subjects'] if r['subject'] == subject]
        return hits[0] if len(hits) == 1 else {}

    def test_without_mapping_assumed_source_and_legacy_values(self) -> None:
        df, gov = self._build(None)
        self.assertEqual(list(df.columns[:4]), ['subject', 'score_subject', 'planned_slot', 'planned_slot_source'])
        self.assertTrue((df['planned_slot_source'] == 'ASSUMED_SCORE_SUBJECT_NUMBER').all())
        ca = self._rows(df, 'SYN_CA')
        cb = self._rows(df, 'SYN_CB')
        self.assertEqual(set(ca['planned_slot']), {'S09'})
        self.assertEqual(set(cb['planned_slot']), {'S10'})
        self.assertEqual(set(ca['planned_condition_sequence']), {'B->I->DA->HS'})
        self.assertEqual(set(cb['planned_condition_sequence']), {'HS->DA->I->B'})
        self.assertEqual(list(ca['matches_planned_condition_order']), [True] * 4)
        self.assertEqual(list(cb['matches_planned_condition_order']), [True] * 4)
        self.assertEqual(list(ca['planned_condition_order']), [1, 2, 3, 4])
        self.assertEqual(list(ca['order_verification_status']), ['HPF_7DIGIT_RECORDING_DATE'] * 4)

        self.assertEqual(gov['order_mapping_source'], 'ASSUMED_SCORE_SUBJECT_NUMBER')
        self.assertIsNone(gov['order_mapping_path'])
        self.assertIsNone(gov['order_mapping_sha256'])
        self.assertEqual(gov['planned_cohort_designation'], dict(Vicon='S1..S8', Cortex='S9..S12'))
        self.assertEqual(gov['planned_sequences_by_slot'], self.info['slots'])
        self.assertEqual(self._subject_gov(gov, 'SYN_VA').get('planned_cohort_group'), 'S1..S8')
        self.assertEqual(self._subject_gov(gov, 'SYN_CA').get('planned_cohort_group'), 'S9..S12')
        self.assertEqual(
            gov['vicon_planned_order'],
            [
                dict(subject='SYN_VA', score_subject='S1', planned_slot='S01',
                     planned_condition_sequence='B->I->DA->HS',
                     planned_slot_source='ASSUMED_SCORE_SUBJECT_NUMBER', order_status='ORDER_UNVERIFIED'),
                dict(subject='SYN_VB', score_subject='S2', planned_slot='S02',
                     planned_condition_sequence='HS->DA->I->B',
                     planned_slot_source='ASSUMED_SCORE_SUBJECT_NUMBER', order_status='ORDER_UNVERIFIED'),
            ],
        )

    def test_identity_mapping_reproduces_assumed_audit_values_exactly(self) -> None:
        df_assumed, gov_assumed = self._build(None)
        identity = {'S1': 'S01', 'S2': 'S02', 'S9': 'S09', 'S10': 'S10'}
        df_mapped, gov_mapped = self._build(identity, order_mapping_rel='0.Document/m.csv', order_mapping_sha256='b' * 64)
        self.assertTrue((df_mapped['planned_slot_source'] == 'RESEARCHER_MAPPING').all())
        pd.testing.assert_frame_equal(
            df_assumed.drop(columns=['planned_slot_source']),
            df_mapped.drop(columns=['planned_slot_source']),
        )
        strip = ('planned_slot_source', 'planned_cohort_group')
        self.assertEqual(
            [{k: v for k, v in r.items() if k not in strip} for r in gov_assumed['subjects']],
            [{k: v for k, v in r.items() if k not in strip} for r in gov_mapped['subjects']],
        )
        self.assertEqual(gov_assumed['cortex_hpf_inventory'], gov_mapped['cortex_hpf_inventory'])

    def test_mapping_uses_mapped_slot_and_sets_source(self) -> None:
        mapping = {'S1': 'S07', 'S2': None, 'S9': 'S02', 'S10': 'S04'}
        df, _ = self._build(mapping)
        ca = self._rows(df, 'SYN_CA')
        cb = self._rows(df, 'SYN_CB')
        self.assertEqual(set(ca['planned_slot']), {'S02'})
        self.assertEqual(set(ca['planned_slot_source']), {'RESEARCHER_MAPPING'})
        self.assertEqual(set(ca['planned_condition_sequence']), {'HS->DA->I->B'})
        self.assertEqual(list(ca['matches_planned_condition_order']), [False] * 4)
        self.assertEqual(list(ca['condition']), ODD_ORDER)
        self.assertEqual(list(ca['planned_condition_order']), [4, 3, 2, 1])
        self.assertEqual(set(cb['planned_slot']), {'S04'})
        self.assertEqual(list(cb['matches_planned_condition_order']), [True] * 4)

    def test_blank_slot_gives_unknown_source_and_none_match(self) -> None:
        mapping = {'S1': 'S01', 'S2': 'S02', 'S9': None, 'S10': 'S10'}
        df, gov = self._build(mapping)
        ca = self._rows(df, 'SYN_CA')
        self.assertEqual(set(ca['planned_slot']), {''})
        self.assertEqual(set(ca['planned_slot_source']), {'RESEARCHER_MAPPING_UNKNOWN'})
        self.assertEqual(set(ca['planned_condition_sequence']), {''})
        self.assertTrue(all(v is None for v in ca['matches_planned_condition_order']))
        self.assertTrue(all(isinstance(v, float) and math.isnan(v) for v in ca['planned_condition_order']))
        # Observed chronology is still audited for the unknown-slot subject.
        self.assertEqual(set(ca['observed_condition_sequence']), {'B->I->DA->HS'})
        ca_gov = self._subject_gov(gov, 'SYN_CA')
        self.assertEqual(ca_gov.get('planned_slot_source'), 'RESEARCHER_MAPPING_UNKNOWN')
        self.assertIsNone(ca_gov.get('matches_planned_condition_order', 'MISSING'))
        self.assertEqual(ca_gov.get('planned_sequence'), '')
        cb = self._rows(df, 'SYN_CB')
        self.assertEqual(list(cb['matches_planned_condition_order']), [True] * 4)

    def test_governance_keys_with_mapping(self) -> None:
        info_before = deepcopy(self.info)
        mapping = {'S1': 'S07', 'S2': None, 'S9': 'S02', 'S10': 'S04'}
        _, gov = self._build(mapping, order_mapping_rel='0.Document/order_mapping.csv', order_mapping_sha256='c' * 64)
        self.assertEqual(self.info, info_before, 'planned_order_info must not be mutated')
        self.assertEqual(gov['order_mapping_source'], 'RESEARCHER_MAPPING')
        self.assertEqual(gov['order_mapping_path'], '0.Document/order_mapping.csv')
        self.assertEqual(gov['order_mapping_sha256'], 'c' * 64)
        self.assertEqual(gov['planned_cohort_designation'], 'ASSUMED_DESIGNATION_NOT_USED')
        self.assertEqual(sorted(gov['planned_sequences_by_slot']), sorted(self.info['slots']))
        for slot_name, slot_info in gov['planned_sequences_by_slot'].items():
            self.assertEqual(slot_info['planned_system'], 'ASSUMED_DESIGNATION_NOT_USED')
            self.assertEqual(slot_info['planned_sequence'], self.info['slots'][slot_name]['planned_sequence'])
        for row in gov['subjects']:
            self.assertEqual(row['planned_cohort_group'], 'ASSUMED_DESIGNATION_NOT_USED')
        self.assertEqual(
            gov['vicon_planned_order'],
            [
                dict(subject='SYN_VA', score_subject='S1', planned_slot='S07',
                     planned_condition_sequence='B->I->DA->HS',
                     planned_slot_source='RESEARCHER_MAPPING', order_status='ORDER_UNVERIFIED'),
                dict(subject='SYN_VB', score_subject='S2', planned_slot='',
                     planned_condition_sequence='',
                     planned_slot_source='RESEARCHER_MAPPING_UNKNOWN', order_status='ORDER_UNVERIFIED'),
            ],
        )
        self.assertEqual(gov['vicon_order_verification_status'], 'ORDER_UNVERIFIED')
        with tempfile.TemporaryDirectory(prefix='lf_order_gov_') as tmp:
            lf_run.save_json(Path(tmp) / 'order_governance.json', gov)
            reloaded = json.loads((Path(tmp) / 'order_governance.json').read_text(encoding='utf-8'))
        self.assertEqual(reloaded['vicon_planned_order'], gov['vicon_planned_order'])

    def test_audit_rejects_mapping_that_misses_a_subject_or_names_absent_slot(self) -> None:
        with self.assertRaises(ValueError) as ctx_missing:
            self._build({'S1': 'S01', 'S2': 'S02', 'S9': 'S09'})
        self.assertEqual(str(ctx_missing.exception), 'ORDER_MAPPING_MISSING_SUBJECT')
        self.info = _synthetic_planned_order_info(range(1, 11))
        with self.assertRaises(ValueError) as ctx_slot:
            self._build({'S1': 'S01', 'S2': 'S02', 'S9': 'S12', 'S10': 'S10'})
        self.assertEqual(str(ctx_slot.exception), 'ORDER_MAPPING_SLOT_NOT_IN_ORDER_SHEET')

    def test_s7_order_exclusion_filter_ignores_planned_order_columns(self) -> None:
        """S7/S7b exclude by washout / trigger / retake only, never by planned-order agreement."""
        self.trials[5]['trigger_sensitivity_same_onset'] = False  # SYN_CB second trial flagged
        df_assumed, _ = self._build(None)
        df_mapped, _ = self._build({'S1': None, 'S2': 'S03', 'S9': 'S02', 'S10': None})
        self.assertNotEqual(
            list(df_assumed['matches_planned_condition_order']),
            list(df_mapped['matches_planned_condition_order']),
        )
        chan = pd.DataFrame(
            [
                dict(subject=t['subject'], condition=t['condition'], capture_trial=1, muscle='m', rms_uv=1.0 + i)
                for i, t in enumerate(self.trials)
            ]
        )
        for exclude_retake in (False, True):
            kept_a = lf_stats._filter_cortex_order_exclusions(chan, df_assumed, exclude_retake_subjects=exclude_retake)
            kept_m = lf_stats._filter_cortex_order_exclusions(chan, df_mapped, exclude_retake_subjects=exclude_retake)
            pd.testing.assert_frame_equal(kept_a, kept_m)
            self.assertEqual(len(kept_a), len(chan) - 1)


class TestOrderMappingEndToEnd(unittest.TestCase):
    """Synthetic end-to-end runs: mapping changes only the descriptive audit, never statistics."""

    _tmp_ctx: tempfile.TemporaryDirectory[str]
    root: Path
    paths: dict[str, str]
    _stage_results: dict[str, tuple[int, str]]

    MAPPING_REL = '0.Document/largeflick_order_mapping.csv'
    BAD_UNKNOWN_REL = '0.Document/largeflick_order_mapping_unknown_subject.csv'
    BAD_HEADER_REL = '0.Document/largeflick_order_mapping_bad_header.csv'
    STAGE_BASE = '6.Reproducibility/largeflick_order_map_synth_assumed_01'
    STAGE_MAPPED = '6.Reproducibility/largeflick_order_map_synth_mapped_01'

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_ctx = tempfile.TemporaryDirectory(prefix='lf_order_map_synth_')
        cls.root = Path(cls._tmp_ctx.name).resolve() / 'study_root'
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.paths = _build_synthetic_study_root(cls.root)
        cls._stage_results = {}
        (cls.root / cls.MAPPING_REL).write_bytes(_mapping_csv_bytes(PERMUTED_MAPPING_CSV_ROWS))
        (cls.root / cls.BAD_UNKNOWN_REL).write_bytes(
            _mapping_csv_bytes([*PERMUTED_MAPPING_CSV_ROWS, ('S99', 'S09')])
        )
        (cls.root / cls.BAD_HEADER_REL).write_bytes(
            _mapping_csv_bytes(PERMUTED_MAPPING_CSV_ROWS, header='subject,slot')
        )

    @classmethod
    def tearDownClass(cls) -> None:
        gc.collect()
        cls._tmp_ctx.cleanup()

    def _assert_clean_stdout(self, text: str) -> None:
        for tok in ('SYN_V', 'SYN_C', '.c3d', '.hpf', '.csv', '.xlsx', 'All_Score', 'Traceback',
                    'File "', 'order_mapping', 'S99', '2025_02'):
            self.assertNotIn(tok, text, f'Console stdout leaked forbidden token: {tok!r}')

    def _run_main(self, out_rel: str, mapping_rel: str | None) -> tuple[int, str]:
        argv = [
            '--data-root', str(self.root),
            '--output', out_rel,
            '--audit', self.paths['audit'],
            '--angles', self.paths['angles'],
            '--pairing', self.paths['pairing'],
            '--secondary-report', self.paths['secondary_report'],
            '--order-workbook', self.paths['order_workbook'],
            '--preflight', self.paths['preflight'],
            '--confirm-vicon-numbering-variants',
        ]
        if mapping_rel is not None:
            argv += ['--order-mapping', mapping_rel]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = lf_run.main(argv)
        return int(rc), buf.getvalue()

    def _ensure_stage(self, out_rel: str, mapping_rel: str | None) -> Path:
        cache = type(self)._stage_results
        if out_rel not in cache:
            cache[out_rel] = self._run_main(out_rel, mapping_rel)
        rc, stdout = cache[out_rel]
        self.assertEqual(rc, 0, f'pipeline run failed (rc={rc}); stdout={stdout}')
        self._assert_clean_stdout(stdout)
        stage = self.root / out_rel
        self.assertTrue((stage / 'FINAL_HASHES.json').is_file())
        self.assertFalse((stage / 'INCOMPLETE').exists())
        return stage

    def test_01_mapped_run_seals_and_records_mapping_provenance(self) -> None:
        base = self._ensure_stage(self.STAGE_BASE, None)
        mapped = self._ensure_stage(self.STAGE_MAPPED, self.MAPPING_REL)
        verify_archive(base)
        verify_archive(mapped)
        self.assertIn('ORDER_MAPPING_VALIDATED 8/10', self._stage_results[self.STAGE_MAPPED][1])

        mapping_sha = sha(self.root / self.MAPPING_REL)
        inputs_before = load(mapped / 'inputs_before.json')
        self.assertEqual(inputs_before, load(mapped / 'inputs_after.json'))
        self.assertIn(self.MAPPING_REL, inputs_before)
        self.assertEqual(inputs_before[self.MAPPING_REL]['sha256'], mapping_sha)
        self.assertNotIn(self.MAPPING_REL, load(base / 'inputs_before.json'))

        run_m = load(mapped / 'run.json')
        self.assertEqual(run_m['status'], 'LARGEFLICK_BIOMECHANICS_EXPLORATORY_COMPLETE')
        self.assertEqual(run_m['order_mapping_source'], 'RESEARCHER_MAPPING')
        self.assertEqual(run_m['order_mapping_path'], self.MAPPING_REL)
        self.assertEqual(run_m['order_mapping_sha256'], mapping_sha)
        self.assertEqual(load(mapped / 'parameters.json')['order_mapping'], self.MAPPING_REL)
        run_b = load(base / 'run.json')
        self.assertEqual(run_b['order_mapping_source'], 'ASSUMED_SCORE_SUBJECT_NUMBER')
        self.assertIsNone(run_b['order_mapping_path'])
        self.assertIsNone(run_b['order_mapping_sha256'])

        gov_m = load(mapped / 'order_governance.json')
        self.assertEqual(gov_m['order_mapping_source'], 'RESEARCHER_MAPPING')
        self.assertEqual(gov_m['order_mapping_path'], self.MAPPING_REL)
        self.assertEqual(gov_m['order_mapping_sha256'], mapping_sha)
        self.assertEqual(gov_m['planned_cohort_designation'], 'ASSUMED_DESIGNATION_NOT_USED')
        vicon_score = {sc: subj for subj, sc, system, _ in SYNTH_SUBJECTS if system == 'Vicon'}
        vpo = {r['score_subject']: r for r in gov_m['vicon_planned_order']}
        self.assertEqual(set(vpo), set(vicon_score))
        for sc_subj, row in vpo.items():
            exp_slot = PERMUTED_EXPECTED[sc_subj]
            self.assertEqual(row['subject'], vicon_score[sc_subj])
            self.assertEqual(row['planned_slot'], exp_slot or '')
            self.assertEqual(
                row['planned_slot_source'],
                'RESEARCHER_MAPPING' if exp_slot else 'RESEARCHER_MAPPING_UNKNOWN',
            )
            self.assertEqual(row['order_status'], 'ORDER_UNVERIFIED')
            exp_seq = '' if exp_slot is None else '->'.join(ODD_ORDER if int(exp_slot[1:]) % 2 else EVEN_ORDER)
            self.assertEqual(row['planned_condition_sequence'], exp_seq)
        gov_b = load(base / 'order_governance.json')
        self.assertEqual(gov_b['order_mapping_source'], 'ASSUMED_SCORE_SUBJECT_NUMBER')
        self.assertEqual(gov_b['planned_cohort_designation'], dict(Vicon='S1..S8', Cortex='S9..S12'))
        self.assertEqual(
            {r['planned_slot_source'] for r in gov_b['vicon_planned_order']},
            {'ASSUMED_SCORE_SUBJECT_NUMBER'},
        )

    def test_02_statistics_byte_identical_with_and_without_mapping(self) -> None:
        base = self._ensure_stage(self.STAGE_BASE, None)
        mapped = self._ensure_stage(self.STAGE_MAPPED, self.MAPPING_REL)
        for name in STATISTICAL_CSVS:
            with self.subTest(csv=name):
                pb, pm = base / name, mapped / name
                self.assertTrue(pb.is_file() and pm.is_file(), f'missing {name}')
                if pb.is_file() and pm.is_file():
                    self.assertEqual(pb.read_bytes(), pm.read_bytes(), f'{name} differs with mapping')
        sens = pd.read_csv(mapped / 'sensitivities_consolidated.csv') if (mapped / 'sensitivities_consolidated.csv').is_file() else pd.DataFrame()
        self.assertGreater(len(sens), 0)

        # The descriptive audit itself DID change (otherwise the invariance above proves nothing) ...
        aud_b = pd.read_csv(base / 'cortex_order_audit.csv', keep_default_na=False)
        aud_m = pd.read_csv(mapped / 'cortex_order_audit.csv', keep_default_na=False)
        self.assertEqual(len(aud_b), len(aud_m))
        self.assertEqual(set(aud_b['planned_slot_source']), {'ASSUMED_SCORE_SUBJECT_NUMBER'})
        self.assertEqual(
            set(aud_m['planned_slot_source']), {'RESEARCHER_MAPPING', 'RESEARCHER_MAPPING_UNKNOWN'}
        )
        self.assertNotEqual(
            aud_b['matches_planned_condition_order'].astype(str).tolist(),
            aud_m['matches_planned_condition_order'].astype(str).tolist(),
        )
        self.assertEqual(set(aud_b['matches_planned_condition_order'].astype(str)), {'True'})
        per_subj = aud_m.groupby('score_subject')['matches_planned_condition_order'].agg(lambda s: set(s.astype(str)))
        self.assertEqual(per_subj.get('S9'), {'False'})
        self.assertEqual(per_subj.get('S10'), {'False'})
        self.assertEqual(per_subj.get('S11'), {''})
        self.assertEqual(per_subj.get('S12'), {'True'})
        slots_m = aud_m.groupby('score_subject')['planned_slot'].agg(lambda s: set(s.astype(str)))
        for sc_subj in ('S9', 'S10', 'S11', 'S12'):
            self.assertEqual(slots_m.get(sc_subj), {PERMUTED_EXPECTED[sc_subj] or ''})

        # ... while every non-planned audit column (washout / trigger / retake: the S7 inputs) is identical.
        keep_cols = [c for c in aud_b.columns if c not in PLANNED_ORDER_COLUMNS]
        pd.testing.assert_frame_equal(aud_b[keep_cols], aud_m[keep_cols])

    def test_03_validator_passes_on_mapped_run(self) -> None:
        mapped = self._ensure_stage(self.STAGE_MAPPED, self.MAPPING_REL)
        val_rel = '6.Reproducibility/largeflick_order_map_synth_val_01'
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = lf_validate.main(
                [
                    '--data-root', str(self.root),
                    '--report', self.STAGE_MAPPED,
                    '--report-seal', sha(mapped / 'FINAL_HASHES.json'),
                    '--output', val_rel,
                ]
            )
        self.assertEqual(rc, 0, f'validator failed rc={rc}; stdout={buf.getvalue()}')
        self._assert_clean_stdout(buf.getvalue())
        val_dir = self.root / val_rel
        self.assertTrue((val_dir / 'FINAL_HASHES.json').is_file())
        val_run = load(val_dir / 'run.json')
        self.assertEqual(val_run['status'], 'PASS')
        self.assertEqual(val_run['checks_failed'], 0)
        checks = {c['check']: c for c in load(val_dir / 'validation_checks.json')}
        src_chk = checks.get('source_invariance_before_after_and_on_disk', {})
        self.assertTrue(src_chk.get('passed'))
        self.assertEqual(src_chk.get('files_checked'), len(load(mapped / 'inputs_after.json')))

    def test_04_invalid_mapping_leaves_incomplete_stage_with_fixed_failure_code(self) -> None:
        for out_rel, mapping_rel, code in (
            ('6.Reproducibility/largeflick_order_map_bad_unknown_01', self.BAD_UNKNOWN_REL,
             'ORDER_MAPPING_UNKNOWN_SUBJECT'),
            ('6.Reproducibility/largeflick_order_map_bad_header_01', self.BAD_HEADER_REL,
             'ORDER_MAPPING_HEADER_INVALID'),
            ('6.Reproducibility/largeflick_order_map_absent_01', '0.Document/absent_order_mapping.csv',
             'ORDER_MAPPING_FILE_NOT_FOUND'),
        ):
            with self.subTest(code=code):
                rc, stdout = self._run_main(out_rel, mapping_rel)
                self.assertEqual(rc, 1)
                self._assert_clean_stdout(stdout)
                self.assertIn('INCOMPLETE_LARGEFLICK_BIOMECHANICS_STAGE_SEE_FAILURE', stdout)
                stage = self.root / out_rel
                self.assertTrue((stage / 'INCOMPLETE').is_file())
                self.assertFalse((stage / 'FINAL_HASHES.json').exists())
                run_obj = load(stage / 'run.json')
                self.assertEqual(run_obj['status'], 'INCOMPLETE')
                self.assertEqual(run_obj['failure_code'], code)
                self.assertIn(code, (stage / 'failure.txt').read_text(encoding='utf-8'))
                # Fail-fast: rejected before the input ledger is locked or any raw trial is processed.
                self.assertFalse((stage / 'inputs_before.json').exists())
                self.assertNotIn('LARGEFLICK_TRIALS_PAIRED', stdout)


if __name__ == '__main__':
    unittest.main()
