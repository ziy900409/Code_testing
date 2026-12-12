"""Append-only LargeFlick 20 s EMG x Performance x Kinematics biomechanics pipeline runner.

Implements verification/largeflick_biomechanics/SPEC.md §§2-7:
1. Verifies upstream archive seals (`--audit`, `--angles`, `--pairing`, `--secondary-report`,
   and optional `--preflight`) via `reproduction_io.verify_archive` and tracks every file
   read through an immutable `Inputs` snapshot ledger (`inputs_before.json` == `inputs_after.json`).
2. Verifies exact-cell equivalence of `All_Score.xlsx` and the Cortex staging workbook against
   sealed upstream `score_cells.json` and `staging_cells.json`, plus `Sensor Name` channel
   mapping (enforcing `--confirm-vicon-numbering-variants` when Vicon trials exist).
3. Aligns unique `LargeFlick` keys `(subject, task, condition, capture_trial)` with `All_Score.xlsx`
   under the verified `'capture'` trial policy (`pair_staging_scores`).
4. Extracts 20.0 s native-rate horizontal mouse kinematics (`MOS1-3` / `M1-3`), native-rate
   segmented-bandpass + system-notched / unnotched sEMG metrics (`rms_uv`, 50 ms clean burst
   `p95_env_uv`, `low_snr_flag`), and single-clock Vicon ballistic-flick vs settle phase-split EMG.
5. Audits planned sequences `S1..S12` (`Order` sheet; Vicon `ORDER_UNVERIFIED`) and Cortex `.hpf`
   7-decimal slash `RecordingDate` chronology, between-condition washout (`< 60 s` on condition
   switch), unselected extra LargeFlick retake files, and `trigger1` onset sensitivity. The
   subject -> planned-slot assignment comes from the optional researcher-supplied
   `--order-mapping` CSV (`score_subject,planned_slot`); without it the slot is ASSUMED to equal
   the score-sheet subject code number. The planned-order audit is descriptive only and never
   feeds any statistic.
6. Runs `run_largeflick_statistical_suite`, writes all 20 CSV tables, 6 PNG+SVG figures,
   Traditional Chinese `REPORT.md` / `REPORT.html`, provenance snapshots, `run.json`, and seals
   the output stage via `reproduction_io.seal`.

Console stdout prints ONLY fixed uppercase stage tokens and aggregate integer counts
(never participant IDs, source filenames, empirical values, or raw tracebacks).
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime
import gc
import hashlib
import io
import json
import math
from pathlib import Path, PureWindowsPath
import re
import shutil
import sys
import traceback
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from angle_emg_score import KEY  # noqa: E402
from asymmetry_exploration import canonical_task, numeric_cell, positive_trial  # noqa: E402
from asymmetry_exploration_run import fields, sheet_rows  # noqa: E402
from cortex_staging_exploration import pair_staging_scores  # noqa: E402
from cortex_timing import trigger_diagnostics  # noqa: E402
from emg_cohort import (  # noqa: E402
    CSV_NAMES,
    FloatC3D,
    MUSCLES,
    PREFIXES,
    TASK_SECONDS,
    segment_indices,
    task_emg_start,
)
from hpf_export import decode_hpf  # noqa: E402
from largeflick_kinematics import (  # noqa: E402
     EXTRA_SPEED_THRESHOLDS_MM_S,
    KINEMATICS_CONFIG,
    PRIMARY_SPEED_THRESHOLD_MM_S,
    compute_largeflick_kinematics,
    compute_vicon_phase_emg,
    read_c3d_mouse_points,
)
from largeflick_report import generate_largeflick_report_and_figures  # noqa: E402
from largeflick_signal import (  # noqa: E402
    ALL_MUSCLES,
    PRIMARY_MUSCLES,
    SECONDARY_MUSCLES,
    SPEC_PARAMS,
    analyze_emg_channel,
    parse_hpf_recording_date_info,
    verify_float32_division_clock,
)
from largeflick_stats import (  # noqa: E402
    CONDITIONS,
    CONTRASTS,
    FAMILY_SIZES,
    run_largeflick_statistical_suite,
)
from performance_motion import ENDPOINTS, validate_recordings  # noqa: E402
from reproduction_io import (  # noqa: E402
    UNIT,
    load,
    new_archive,
    no_links,
    provenance,
    seal,
    sha,
    snapshot,
    source,
    verify_archive,
)

TASK_NAME: str = 'LargeFlick'
NOMINAL_DURATION_S: float = float(TASK_SECONDS[TASK_NAME])
SHORT_WASHOUT_THRESHOLD_S: float = 60.0

MUSCLE_TO_PREFIX: dict[str, str] = dict(zip(MUSCLES, PREFIXES))
MUSCLE_TO_CSV_NAME: dict[str, str] = dict(zip(MUSCLES, CSV_NAMES))

EMG_VARIANTS: tuple[tuple[str, bool], ...] = (
    ('primary_notched', True),
    ('sens_unnotched', False),
)

_SLOT_RE = re.compile(r'^S0*(1[0-2]|[1-9])$', re.IGNORECASE)

# Researcher-supplied subject -> planned Order-sheet slot mapping (`--order-mapping`).
ORDER_MAPPING_HEADER: tuple[str, str] = ('score_subject', 'planned_slot')
SLOT_SOURCE_RESEARCHER: str = 'RESEARCHER_MAPPING'
SLOT_SOURCE_RESEARCHER_UNKNOWN: str = 'RESEARCHER_MAPPING_UNKNOWN'
SLOT_SOURCE_ASSUMED: str = 'ASSUMED_SCORE_SUBJECT_NUMBER'
ASSUMED_DESIGNATION_NOT_USED: str = 'ASSUMED_DESIGNATION_NOT_USED'
HARD_CODED_COHORT_DESIGNATION: dict[str, str] = dict(Vicon='S1..S8', Cortex='S9..S12')

_FAILURE_CODE_RE = re.compile(r'^[A-Z][A-Z0-9_]*$')


def _json_convert(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_json(path: Path, obj: Any) -> None:
    clean = _sanitize_for_json(obj)
    Path(path).write_text(
        json.dumps(clean, ensure_ascii=True, indent=2, allow_nan=False, default=_json_convert) + '\n',
        encoding='utf-8',
    )


def save_csv(path: Path, df: pd.DataFrame, default_columns: tuple[str, ...] = ()) -> None:
    out_df = df
    if out_df.empty and len(out_df.columns) == 0 and default_columns:
        out_df = pd.DataFrame(columns=list(default_columns))
    out_df.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g')


class Inputs:
    """Immutable snapshot ledger for every source file read during execution."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.rows: dict[str, dict[str, Any]] = {}
        self.locked: bool = False

    def add(self, rel_name: str, expected_sha: str | None = None) -> Path:
        norm_name = str(rel_name).replace('\\', '/')
        p = source(self.root, norm_name)
        current = snapshot(p)
        if expected_sha is not None and expected_sha != current['sha256']:
            raise ValueError('SOURCE_HASH_DIFFERS')
        if norm_name in self.rows:
            if self.rows[norm_name] != current:
                raise ValueError('SOURCE_CHANGED_WITHIN_RUN')
            return p
        if self.locked:
            raise ValueError('UNREGISTERED_INPUT_AFTER_BEFORE_SNAPSHOT')
        self.rows[norm_name] = current
        return p


def prepare_output_archive(data_root: str | Path, output_path: str | Path) -> Path:
    """Create a new, non-existing append-only output stage inside data_root."""
    root = Path(data_root).resolve()
    out = Path(output_path)
    if not out.is_absolute():
        out = (root / out).resolve()
    else:
        out = out.resolve()
    return new_archive(root, out)


def _resolve_rel_inside_root(root: Path, candidate: str | Path) -> tuple[Path, str]:
    p = Path(candidate)
    if p.is_absolute():
        resolved = p.resolve()
        no_links(resolved, root)
        if not resolved.is_relative_to(root):
            raise ValueError('PATH_OUTSIDE_ROOT')
        rel = resolved.relative_to(root).as_posix()
        return source(root, rel), rel
    rel_norm = str(candidate).replace('\\', '/')
    resolved = source(root, rel_norm)
    return resolved, resolved.relative_to(root).as_posix()


def require_vicon_confirmation(trials: list[dict[str, Any]], confirmed: bool) -> None:
    """Require explicit researcher confirmation flag whenever Vicon trials are present."""
    if any(t.get('system') == 'Vicon' for t in trials) and not confirmed:
        raise ValueError('CONFIRM_VICON_NUMBERING_VARIANTS_REQUIRED')


def selected_vicon_channel(c3d: FloatC3D, prefix: str) -> int:
    """Resolve unique Vicon analog EMG channel index by muscle prefix."""
    found = [i for i, name in enumerate(c3d.labels) if name.startswith(prefix) and 'EMG' in name]
    if len(found) != 1:
        raise ValueError('MISSING_OR_AMBIGUOUS_NAMED_CHANNEL')
    return found[0]


def verify_sensor_mapping(
    workbook_path: Path,
    channel_df: pd.DataFrame,
    out_dir: Path,
    confirm_number_variants: bool = False,
) -> pd.DataFrame:
    """Verify Sensor Name worksheet against MUSCLES, CSV_NAMES, PREFIXES, and observed labels."""
    raw_bytes = workbook_path.read_bytes()
    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=False, keep_links=False)
    try:
        if 'Sensor Name' not in wb.sheetnames:
            raise ValueError('MISSING_SENSOR_NAME_SHEET')
        ws = wb['Sensor Name']
        header = [ws.cell(1, c).value for c in (1, 2, 3)]
        if header != ['黏貼肌肉位置', 'Vicon', 'Cortex']:
            raise ValueError('SENSOR_MAPPING_HEADER_CHANGED')

        prim_df = (
            channel_df[channel_df['variant'] == 'primary_notched'].copy()
            if (not channel_df.empty and 'variant' in channel_df.columns)
            else channel_df.copy()
        )
        if not prim_df.empty and 'raw_channel' in prim_df.columns:
            has_raw = prim_df['raw_channel'].notna() & (prim_df['raw_channel'].astype(str).str.strip() != '')
            prim_df = prim_df.loc[has_raw].copy()
        else:
            prim_df = pd.DataFrame()

        records: list[dict[str, Any]] = []
        for muscle, cortex_name, prefix in zip(MUSCLES, CSV_NAMES, PREFIXES):
            matches = [r for r in range(2, ws.max_row + 1) if ws.cell(r, 3).value == cortex_name]
            if len(matches) != 1:
                raise ValueError('SENSOR_MAPPING_NOT_UNIQUE')
            r_idx = matches[0]
            site_val = ws.cell(r_idx, 1).value
            vicon_name = str(ws.cell(r_idx, 2).value or '').strip()
            if not vicon_name.startswith(prefix):
                raise ValueError('SENSOR_MAPPING_PREFIX_MISMATCH')

            for sys_name, doc_name in (('Vicon', vicon_name), ('Cortex', cortex_name)):
                sub = (
                    prim_df[(prim_df['system'] == sys_name) & (prim_df['muscle'] == muscle)]
                    if not prim_df.empty
                    else pd.DataFrame()
                )
                if sub.empty:
                    records.append(
                        dict(
                            muscle=muscle,
                            documented_site=site_val,
                            system=sys_name,
                            documented_channel=doc_name,
                            raw_channel=doc_name,
                            sheet='Sensor Name',
                            subjects='',
                            site_cell=f'A{r_idx}',
                            channel_cell=f'B{r_idx}' if sys_name == 'Vicon' else f'C{r_idx}',
                            mapping_status='DOCUMENTED_NO_OBSERVED_RECORDS',
                            n_records=0,
                            n_valid_records=0,
                        )
                    )
                    continue

                for observed, obs_grp in sub.groupby('raw_channel', sort=True):
                    obs_str = str(observed)
                    status = 'EXACT_DOCUMENTED_CHANNEL'
                    if obs_str != doc_name:
                        old_m = re.fullmatch(r'(.+\.IM EMG)(\d+)', doc_name)
                        new_m = re.fullmatch(r'(.+\.IM EMG)(\d+)', obs_str)
                        approved = bool(
                            confirm_number_variants
                            and sys_name == 'Vicon'
                            and old_m is not None
                            and new_m is not None
                            and old_m[1] == new_m[1]
                            and abs(int(old_m[2]) - int(new_m[2])) == 1
                        )
                        if not approved:
                            raise ValueError('OBSERVED_CHANNEL_DIFFERS_FROM_DOCUMENTED_MAPPING')
                        status = 'RESEARCHER_CONFIRMED_SAME_MUSCLE_NUMBER_VARIANT'

                    n_valid = (
                        int((obs_grp['status'] == 'VALID').sum())
                        if 'status' in obs_grp.columns
                        else int(len(obs_grp))
                    )
                    records.append(
                        dict(
                            muscle=muscle,
                            documented_site=site_val,
                            system=sys_name,
                            documented_channel=doc_name,
                            raw_channel=obs_str,
                            sheet='Sensor Name',
                            subjects='|'.join(sorted(obs_grp['subject'].astype(str).unique().tolist())),
                            site_cell=f'A{r_idx}',
                            channel_cell=f'B{r_idx}' if sys_name == 'Vicon' else f'C{r_idx}',
                            mapping_status=status,
                            n_records=int(len(obs_grp)),
                            n_valid_records=n_valid,
                        )
                    )

        result_df = pd.DataFrame(records)
        save_csv(out_dir / 'sensor_mapping.csv', result_df)
        return result_df
    finally:
        wb.close()


def _normalize_slot_code(text: Any) -> tuple[int, str] | None:
    if text is None:
        return None
    m = _SLOT_RE.match(str(text).strip())
    if m is None:
        return None
    num = int(m.group(1))
    return num, f'S{num:02d}'


def _extract_condition_tokens(values: list[Any]) -> list[str]:
    found: list[str] = []
    for val in values:
        if val is None:
            continue
        tok = str(val).strip().upper()
        if tok in CONDITIONS and tok not in found:
            found.append(tok)
    return found


def parse_planned_order_sheet(workbook_path: Path) -> dict[str, Any]:
    """Parse planned mouse condition sequences S1..S12 from the Order worksheet."""
    raw_bytes = workbook_path.read_bytes()
    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True, keep_links=False)
    try:
        sheet_name = None
        if 'Order' in wb.sheetnames:
            sheet_name = 'Order'
        else:
            for cand in wb.sheetnames:
                if cand.strip().lower() == 'order':
                    sheet_name = cand
                    break

        if sheet_name is None:
            return dict(
                sheet_found=False,
                sheet_name=None,
                planned_cohort_designation=dict(Vicon='S1..S8', Cortex='S9..S12'),
                slots={},
            )

        ws = wb[sheet_name]
        grid: list[list[Any]] = [list(row) for row in ws.iter_rows(values_only=True)]

        # Locate all cells matching S1..S12 / S01..S12
        slot_hits: list[tuple[int, str, int, int]] = []
        for r_idx, row in enumerate(grid):
            for c_idx, cell_val in enumerate(row):
                norm = _normalize_slot_code(cell_val)
                if norm is not None:
                    slot_hits.append((norm[0], norm[1], r_idx, c_idx))

        slots_out: dict[str, dict[str, Any]] = {}
        if slot_hits:
            distinct_rows = len({r for _, _, r, _ in slot_hits})
            distinct_cols = len({c for _, _, _, c in slot_hits})

            # Group hits by slot number
            by_num: dict[int, list[tuple[int, int]]] = {}
            for num, _, r_idx, c_idx in slot_hits:
                by_num.setdefault(num, []).append((r_idx, c_idx))

            if len(by_num) >= 1 and distinct_rows >= len(by_num) and all(len(v) > 1 for v in by_num.values()):
                # Long-table layout: multiple rows per subject S1..S12
                for num in sorted(by_num):
                    coords = sorted(by_num[num])
                    lf_vals: list[Any] = []
                    all_vals: list[Any] = []
                    for r_i, c_i in coords:
                        row_vals = [v for idx, v in enumerate(grid[r_i]) if idx != c_i]
                        row_txt = ' '.join(str(v).lower() for v in row_vals if v is not None)
                        all_vals.extend(row_vals)
                        if 'largeflick' in row_txt or 'spidershot' in row_txt:
                            lf_vals.extend(row_vals)
                    seq = _extract_condition_tokens(lf_vals)
                    if len(seq) < 2:
                        seq = _extract_condition_tokens(all_vals)
                    slot_key = f'S{num:02d}'
                    slots_out[slot_key] = dict(
                        slot_number=num,
                        slot_label=f'S{num}',
                        slot_canonical=slot_key,
                        planned_system='Vicon' if num <= 8 else 'Cortex',
                        planned_conditions=seq,
                        planned_sequence='->'.join(seq),
                    )
            elif distinct_rows >= distinct_cols:
                # Row-block layout: one row (or merged multi-row block) per subject S1..S12
                first_by_num = sorted((coords[0][0], coords[0][1], num) for num, coords in by_num.items())
                for idx_blk, (r_start, c_slot, num) in enumerate(first_by_num):
                    r_stop = first_by_num[idx_blk + 1][0] if (idx_blk + 1) < len(first_by_num) else len(grid)
                    lf_seq: list[str] = []
                    block_tokens: list[Any] = []
                    for r_i in range(r_start, r_stop):
                        right_vals = grid[r_i][c_slot + 1 :]
                        row_txt = ' '.join(str(v).lower() for v in grid[r_i] if v is not None)
                        if ('largeflick' in row_txt or 'spidershot' in row_txt) and not lf_seq:
                            cand_seq = _extract_condition_tokens(right_vals)
                            if len(cand_seq) >= 2:
                                lf_seq = cand_seq
                        block_tokens.extend(right_vals)
                    seq = lf_seq if lf_seq else _extract_condition_tokens(grid[r_start][c_slot + 1 :])
                    if len(seq) < len(CONDITIONS):
                        blk_seq = _extract_condition_tokens(block_tokens)
                        if len(blk_seq) > len(seq):
                            seq = blk_seq
                    slot_key = f'S{num:02d}'
                    slots_out[slot_key] = dict(
                        slot_number=num,
                        slot_label=f'S{num}',
                        slot_canonical=slot_key,
                        planned_system='Vicon' if num <= 8 else 'Cortex',
                        planned_conditions=seq,
                        planned_sequence='->'.join(seq),
                    )
            else:
                # Column-per-subject layout: S1..S12 across columns
                for num in sorted(by_num):
                    r_slot, c_slot = sorted(by_num[num])[0]
                    col_vals: list[Any] = []
                    lf_vals_c: list[Any] = []
                    for r_i in range(r_slot + 1, len(grid)):
                        val = grid[r_i][c_slot] if c_slot < len(grid[r_i]) else None
                        col_vals.append(val)
                        row_txt = ' '.join(str(v).lower() for v in grid[r_i][:c_slot] if v is not None)
                        if 'largeflick' in row_txt or 'spidershot' in row_txt:
                            lf_vals_c.append(val)
                    seq = _extract_condition_tokens(lf_vals_c)
                    if len(seq) < 2:
                        seq = _extract_condition_tokens(col_vals)
                    slot_key = f'S{num:02d}'
                    slots_out[slot_key] = dict(
                        slot_number=num,
                        slot_label=f'S{num}',
                        slot_canonical=slot_key,
                        planned_system='Vicon' if num <= 8 else 'Cortex',
                        planned_conditions=seq,
                        planned_sequence='->'.join(seq),
                    )

        return dict(
            sheet_found=True,
            sheet_name=sheet_name,
            planned_cohort_designation=dict(Vicon='S1..S8', Cortex='S9..S12'),
            slots=slots_out,
        )
    finally:
        wb.close()


def largeflick_score_subjects(score_cells: list[dict[str, Any]]) -> list[str]:
    """Sorted distinct `subject` codes of the LargeFlick rows of `All_Score.xlsx` (`sheet_rows`)."""
    found: set[str] = set()
    for row in score_cells:
        try:
            sheet_task = canonical_task(row['sheet'])
        except Exception:
            continue
        if sheet_task != TASK_NAME:
            continue
        found.add(str(fields(row)['subject']))
    return sorted(found)


def parse_order_mapping_bytes(raw: bytes) -> list[tuple[str, str | None]]:
    """Parse and format-check a researcher order-mapping CSV (`score_subject,planned_slot`).

    UTF-8 (optional BOM). The first row must be exactly the header `score_subject,planned_slot`;
    each further row holds one score-sheet subject code and an Order-sheet slot code (`S3`, `S03`,
    case-insensitive) or a blank slot (= planned slot unknown). Trailing empty cells and fully
    blank lines are ignored. Returns `(score_subject, canonical 'Snn' slot or None)` in file order.
    Raises `ValueError` with a fixed uppercase code only (never IDs or cell values).
    """
    try:
        text = bytes(raw).decode('utf-8-sig')
    except UnicodeDecodeError:
        raise ValueError('ORDER_MAPPING_NOT_UTF8') from None
    try:
        raw_rows = list(csv.reader(io.StringIO(text, newline=''), strict=True))
    except csv.Error:
        raise ValueError('ORDER_MAPPING_CSV_MALFORMED') from None

    def _trimmed(cells: list[str]) -> list[str]:
        out = [str(c).strip() for c in cells]
        while out and out[-1] == '':
            out.pop()
        return out

    if not raw_rows or tuple(_trimmed(raw_rows[0])) != ORDER_MAPPING_HEADER:
        raise ValueError('ORDER_MAPPING_HEADER_INVALID')

    entries: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    for cells_raw in raw_rows[1:]:
        cells = _trimmed(cells_raw)
        if not cells:
            continue
        if len(cells) > len(ORDER_MAPPING_HEADER) or cells[0] == '':
            raise ValueError('ORDER_MAPPING_ROW_INVALID')
        subj = cells[0]
        slot_txt = cells[1] if len(cells) > 1 else ''
        slot: str | None = None
        if slot_txt != '':
            norm = _normalize_slot_code(slot_txt)
            if norm is None:
                raise ValueError('ORDER_MAPPING_SLOT_INVALID')
            slot = norm[1]
        if subj in seen:
            raise ValueError('ORDER_MAPPING_DUPLICATE_SUBJECT')
        seen.add(subj)
        entries.append((subj, slot))
    return entries


def validate_order_mapping(
    entries: list[tuple[str, str | None]],
    score_subjects: list[str] | set[str] | tuple[str, ...],
    planned_order_info: dict[str, Any],
) -> dict[str, str | None]:
    """Check subject coverage and slot validity of parsed order-mapping entries.

    Every LargeFlick score subject must appear exactly once and no other subject may appear;
    every non-blank slot must exist in the parsed `Order` sheet and non-blank slots must be
    distinct. Returns `{score_subject: canonical slot or None}` sorted by subject.
    """
    expected = {str(s) for s in score_subjects}
    if not expected:
        raise ValueError('ORDER_MAPPING_NO_SCORE_SUBJECTS')
    mapped: dict[str, str | None] = {}
    for subj, slot in entries:
        key = str(subj)
        if key in mapped:
            raise ValueError('ORDER_MAPPING_DUPLICATE_SUBJECT')
        mapped[key] = slot
    if set(mapped) - expected:
        raise ValueError('ORDER_MAPPING_UNKNOWN_SUBJECT')
    if expected - set(mapped):
        raise ValueError('ORDER_MAPPING_MISSING_SUBJECT')
    available_slots = set((planned_order_info or {}).get('slots', {}) or {})
    non_blank = [s for s in mapped.values() if s is not None]
    if any(s not in available_slots for s in non_blank):
        raise ValueError('ORDER_MAPPING_SLOT_NOT_IN_ORDER_SHEET')
    if len(set(non_blank)) != len(non_blank):
        raise ValueError('ORDER_MAPPING_SLOT_NOT_UNIQUE')
    return {k: mapped[k] for k in sorted(mapped)}


def load_and_validate_order_mapping(
    path: str | Path,
    score_subjects: list[str] | set[str] | tuple[str, ...],
    planned_order_info: dict[str, Any],
) -> dict[str, str | None]:
    """Pure dry-run entry point: read, parse, and fully validate an order-mapping CSV file.

    Creates no output stage and writes nothing. `score_subjects` is the LargeFlick score-sheet
    subject list (`largeflick_score_subjects(sheet_rows(All_Score.xlsx))`) and
    `planned_order_info` the result of `parse_planned_order_sheet(order_workbook)`.
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError('ORDER_MAPPING_FILE_NOT_FOUND')
    entries = parse_order_mapping_bytes(p.read_bytes())
    return validate_order_mapping(entries, score_subjects, planned_order_info)


def _resolve_planned_slot(
    score_subject: str,
    order_mapping: dict[str, str | None] | None,
) -> tuple[str, str]:
    """Return `(canonical planned slot or '', planned_slot_source)` for one score subject."""
    if order_mapping is None:
        slot_norm = _normalize_slot_code(score_subject)
        return (slot_norm[1] if slot_norm is not None else ''), SLOT_SOURCE_ASSUMED
    if score_subject not in order_mapping:
        raise ValueError('ORDER_MAPPING_MISSING_SUBJECT')
    slot_val = order_mapping[score_subject]
    if slot_val is None or str(slot_val).strip() == '':
        return '', SLOT_SOURCE_RESEARCHER_UNKNOWN
    slot_norm = _normalize_slot_code(slot_val)
    if slot_norm is None:
        raise ValueError('ORDER_MAPPING_SLOT_INVALID')
    return slot_norm[1], SLOT_SOURCE_RESEARCHER


def failure_code_from_exception(exc: BaseException | None) -> str:
    """Fixed uppercase failure code carried by a pipeline exception, else `UNCLASSIFIED_FAILURE`."""
    msg = str(exc) if exc is not None else ''
    return msg if _FAILURE_CODE_RE.match(msg) else 'UNCLASSIFIED_FAILURE'


def _hpf_duration_seconds(info: dict[str, Any], arrays: dict[str, np.ndarray]) -> float:
    durations: list[float] = []
    for ch in info.get('channels', []):
        name = ch.get('Name', '')
        arr = arrays.get(name)
        try:
            fs = float(ch.get('PerChannelSampleRate', 'nan'))
        except (TypeError, ValueError):
            continue
        if arr is not None and math.isfinite(fs) and fs > 0.0:
            durations.append(float(len(arr)) / fs)
    return float(max(durations)) if durations else float('nan')


def _read_cortex_csv_and_hpf(
    csv_path: Path,
    inp: Inputs,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Read Cortex .csv and sibling .hpf, checking per-sample float32 agreement."""
    frame = pd.read_csv(csv_path)
    hpf_path = csv_path.with_suffix('.hpf')
    if not hpf_path.is_file():
        raise ValueError('MISSING_SIBLING_HPF')
    inp.add(hpf_path.relative_to(inp.root).as_posix())
    hpf_info, hpf_arrays = decode_hpf(hpf_path.read_bytes())
    native_by_name = {r['Name']: r for r in hpf_info.get('channels', [])}
    cols = list(frame.columns)

    streams: dict[str, dict[str, Any]] = {}
    for csv_name in CSV_NAMES:
        if csv_name not in frame.columns or cols.count(csv_name) != 1:
            continue
        col_idx = cols.index(csv_name)
        if col_idx < 1 or not str(cols[col_idx - 1]).startswith('X[s]'):
            continue
        ts_csv = pd.to_numeric(frame.iloc[:, col_idx - 1], errors='coerce').to_numpy(dtype=np.float64)
        x_csv = pd.to_numeric(frame[csv_name], errors='coerce').to_numpy(dtype=np.float64)
        meta = native_by_name.get(csv_name, {})
        arr_raw = hpf_arrays.get(csv_name)
        arr = np.asarray(arr_raw, dtype=np.float64) if arr_raw is not None else None
        equal = bool(
            arr is not None
            and len(arr) <= len(x_csv)
            and np.allclose(arr, x_csv[: len(arr)], rtol=6e-7, atol=1e-12, equal_nan=True)
        )
        unit = meta.get('Unit') if equal else 'unknown'
        streams[csv_name] = dict(
            ts_csv=ts_csv,
            x_csv=x_csv,
            native_array=arr_raw,
            native_meta=meta,
            unit=unit or 'unknown',
            native_values_csv_precision_equal=equal,
            timestamp_column=str(cols[col_idx - 1]),
        )

    header = hpf_info.get('header', {})
    hpf_meta = dict(
        recording_date_raw=str(header.get('RecordingDate', '') or ''),
        duration_s=_hpf_duration_seconds(hpf_info, hpf_arrays),
        hpf_relpath=hpf_path.relative_to(inp.root).as_posix(),
    )
    return streams, hpf_meta


def _is_largeflick_filename(filename: str) -> bool:
    low = filename.lower()
    return ('largeflick' in low) or ('spidershot' in low)


def _discover_extra_cortex_largeflick_files(
    root: Path,
    cortex_subject_dirs: dict[str, Path],
    selected_hpf_relpaths: set[str],
    selected_csv_relpaths: set[str],
    inp: Inputs,
) -> dict[str, list[dict[str, Any]]]:
    """Register and decode any unselected LargeFlick .hpf/.csv files in Cortex EMG folders."""
    extra_by_subject: dict[str, list[dict[str, Any]]] = {}
    for subj in sorted(cortex_subject_dirs):
        subj_dir = cortex_subject_dirs[subj]
        extra_list: list[dict[str, Any]] = []
        if not subj_dir.is_dir():
            extra_by_subject[subj] = extra_list
            continue

        hpf_candidates = sorted(
            p
            for p in subj_dir.iterdir()
            if p.is_file() and p.suffix.lower() == '.hpf' and _is_largeflick_filename(p.name)
        )
        seen_stems: set[str] = set()
        for hpf_p in hpf_candidates:
            hpf_rel = hpf_p.relative_to(root).as_posix()
            if hpf_rel in selected_hpf_relpaths:
                continue
            inp.add(hpf_rel)
            csv_sib = hpf_p.with_suffix('.csv')
            csv_rel = ''
            if csv_sib.is_file():
                csv_rel = csv_sib.relative_to(root).as_posix()
                if csv_rel not in selected_csv_relpaths:
                    inp.add(csv_rel)
            seen_stems.add(hpf_p.stem.casefold())

            rec_raw = ''
            dur_s = float('nan')
            try:
                info, arrays = decode_hpf(hpf_p.read_bytes())
                rec_raw = str(info.get('header', {}).get('RecordingDate', '') or '')
                dur_s = _hpf_duration_seconds(info, arrays)
            except Exception:
                rec_raw = ''
                dur_s = float('nan')
            dt_info = parse_hpf_recording_date_info(rec_raw)
            extra_list.append(
                dict(
                    subject=subj,
                    is_selected=False,
                    hpf_relpath=hpf_rel,
                    csv_relpath=csv_rel,
                    recording_date_raw=rec_raw,
                    recording_datetime_iso=dt_info['dt'].isoformat(sep=' ') if dt_info['dt'] else '',
                    recording_date_fmt=dt_info['fmt_kind'],
                    recording_date_frac_digits=int(dt_info['frac_digits']),
                    duration_s=dur_s,
                )
            )

        # Also check orphan extra .csv files without .hpf
        csv_candidates = sorted(
            p
            for p in subj_dir.iterdir()
            if p.is_file() and p.suffix.lower() == '.csv' and _is_largeflick_filename(p.name)
        )
        for csv_p in csv_candidates:
            csv_rel = csv_p.relative_to(root).as_posix()
            if csv_rel in selected_csv_relpaths or csv_p.stem.casefold() in seen_stems:
                continue
            inp.add(csv_rel)
            extra_list.append(
                dict(
                    subject=subj,
                    is_selected=False,
                    hpf_relpath='',
                    csv_relpath=csv_rel,
                    recording_date_raw='',
                    recording_datetime_iso='',
                    recording_date_fmt=None,
                    recording_date_frac_digits=0,
                    duration_s=float('nan'),
                )
            )
        extra_by_subject[subj] = extra_list
    return extra_by_subject


def build_cortex_order_audit_and_governance(
    selected_cortex_trials: list[dict[str, Any]],
    extra_by_subject: dict[str, list[dict[str, Any]]],
    planned_order_info: dict[str, Any],
    all_subjects_meta: list[dict[str, Any]],
    order_workbook_rel: str,
    order_workbook_sha256: str,
    order_mapping: dict[str, str | None] | None = None,
    order_mapping_rel: str | None = None,
    order_mapping_sha256: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Cortex trial-level order/washout/retake/trigger audit DataFrame and governance JSON.

    `order_mapping` (validated researcher `--order-mapping`, `{score_subject: 'Snn' | None}`)
    supplies each subject's planned Order-sheet slot (`None` = unknown -> empty planned sequence
    -> `matches_planned_condition_order` None). Without it the slot is ASSUMED to equal the
    score-sheet subject code number (legacy behaviour). The planned-order columns are
    descriptive only; no statistic consumes them.
    """
    audit_cols = (
        'subject',
        'score_subject',
        'planned_slot',
        'planned_slot_source',
        'system',
        'task',
        'condition',
        'capture_trial',
        'staging_trial',
        'recording_date_raw',
        'recording_datetime_iso',
        'recording_date_fmt',
        'recording_date_frac_digits',
        'duration_s',
        'chronological_trial_index',
        'observed_condition_block_index',
        'planned_condition_order',
        'observed_condition_sequence',
        'planned_condition_sequence',
        'matches_planned_condition_order',
        'is_condition_switch',
        'within_condition_repeat_rest_s',
        'between_condition_washout_s',
        'washout_sec',
        'short_washout_flag',
        'has_extra_retake_subject',
        'n_largeflick_hpf_in_dir',
        'n_unselected_extra_largeflick_hpf',
        'trigger_status',
        'trigger_sensitivity_same_onset',
        'trigger_sensitivity_flag',
        'order_verification_status',
    )

    slots_map: dict[str, dict[str, Any]] = planned_order_info.get('slots', {})
    using_mapping = order_mapping is not None

    def _slot_for(score_subject: str) -> tuple[str, str]:
        slot, source_tag = _resolve_planned_slot(score_subject, order_mapping)
        if using_mapping and slot and slot not in slots_map:
            raise ValueError('ORDER_MAPPING_SLOT_NOT_IN_ORDER_SHEET')
        return slot, source_tag

    by_subj: dict[str, list[dict[str, Any]]] = {}
    for rec in selected_cortex_trials:
        by_subj.setdefault(str(rec['subject']), []).append(dict(rec))

    audit_rows: list[dict[str, Any]] = []
    cortex_subject_summaries: dict[str, dict[str, Any]] = {}
    inventory_all: list[dict[str, Any]] = []

    for subj in sorted(by_subj):
        sel_items = by_subj[subj]
        extra_items = extra_by_subject.get(subj, [])
        has_extra = len(extra_items) > 0
        n_total_files = len(sel_items) + len(extra_items)

        score_subj = str(sel_items[0].get('score_subject') or '')
        slot_key, slot_source = _slot_for(score_subj)
        planned_entry = slots_map.get(slot_key, {}) if slot_key else {}
        planned_conds: list[str] = list(planned_entry.get('planned_conditions', []))
        planned_seq_str = '->'.join(planned_conds)

        enriched: list[dict[str, Any]] = []
        for idx, it in enumerate(sel_items):
            dt_info = parse_hpf_recording_date_info(it.get('recording_date_raw'))
            enriched.append(
                dict(
                    **it,
                    _parsed_dt=dt_info['dt'],
                    _fmt_kind=dt_info['fmt_kind'],
                    _frac_digits=int(dt_info['frac_digits']),
                    _orig_idx=idx,
                )
            )

        dated = [x for x in enriched if x['_parsed_dt'] is not None]
        undated = [x for x in enriched if x['_parsed_dt'] is None]
        dated.sort(
            key=lambda x: (
                x['_parsed_dt'],
                int(x['capture_trial']),
                str(x.get('hpf_relpath') or ''),
                x['_orig_idx'],
            )
        )

        # Determine observed condition block order across chronological trials
        observed_blocks: list[str] = []
        for x in dated:
            c_str = str(x['condition'])
            if not observed_blocks or observed_blocks[-1] != c_str:
                observed_blocks.append(c_str)
        observed_distinct = list(dict.fromkeys(observed_blocks))
        observed_seq_str = '->'.join(observed_blocks)
        matches_planned = (
            bool(observed_blocks == planned_conds)
            if (planned_conds and len(dated) == len(enriched))
            else None
        )

        block_idx = 0
        subj_washouts: list[float] = []
        n_short_washout = 0
        n_trig_flagged = 0

        for rank, item in enumerate(dated, start=1):
            cond = str(item['condition'])
            if rank == 1:
                block_idx = 1
                is_switch = False
                within_rest = float('nan')
                between_washout = float('nan')
            else:
                prev = dated[rank - 2]
                delta_s = (item['_parsed_dt'] - prev['_parsed_dt']).total_seconds()
                prev_dur = float(prev.get('duration_s', float('nan')))
                rest_s = float(delta_s - prev_dur) if math.isfinite(prev_dur) else float(delta_s)
                if cond == str(prev['condition']):
                    is_switch = False
                    within_rest = rest_s
                    between_washout = float('nan')
                else:
                    block_idx += 1
                    is_switch = True
                    within_rest = float('nan')
                    between_washout = rest_s
                    if math.isfinite(between_washout):
                        subj_washouts.append(between_washout)

            short_washout = bool(
                is_switch
                and math.isfinite(between_washout)
                and (between_washout < SHORT_WASHOUT_THRESHOLD_S)
            )
            if short_washout:
                n_short_washout += 1

            trig_same = item.get('trigger_sensitivity_same_onset')
            trig_flag = bool(trig_same is not True)
            if trig_flag:
                n_trig_flagged += 1

            planned_pos = (
                int(planned_conds.index(cond) + 1)
                if cond in planned_conds
                else float('nan')
            )
            dt_iso = item['_parsed_dt'].isoformat(sep=' ')
            row_out = dict(
                subject=subj,
                score_subject=score_subj,
                planned_slot=slot_key,
                planned_slot_source=slot_source,
                system='Cortex',
                task=TASK_NAME,
                condition=cond,
                capture_trial=int(item['capture_trial']),
                staging_trial=item.get('staging_trial'),
                recording_date_raw=str(item.get('recording_date_raw') or ''),
                recording_datetime_iso=dt_iso,
                recording_date_fmt=item['_fmt_kind'],
                recording_date_frac_digits=item['_frac_digits'],
                duration_s=float(item.get('duration_s', float('nan'))),
                chronological_trial_index=rank,
                observed_condition_block_index=block_idx,
                planned_condition_order=planned_pos,
                observed_condition_sequence=observed_seq_str,
                planned_condition_sequence=planned_seq_str,
                matches_planned_condition_order=matches_planned,
                is_condition_switch=is_switch,
                within_condition_repeat_rest_s=within_rest,
                between_condition_washout_s=between_washout,
                washout_sec=between_washout,
                short_washout_flag=short_washout,
                has_extra_retake_subject=has_extra,
                n_largeflick_hpf_in_dir=n_total_files,
                n_unselected_extra_largeflick_hpf=len(extra_items),
                trigger_status=str(item.get('trigger_status') or ''),
                trigger_sensitivity_same_onset=bool(trig_same) if trig_same is not None else False,
                trigger_sensitivity_flag=trig_flag,
                order_verification_status='HPF_7DIGIT_RECORDING_DATE',
            )
            audit_rows.append(row_out)
            inventory_all.append(
                dict(
                    subject=subj,
                    is_selected=True,
                    condition=cond,
                    capture_trial=int(item['capture_trial']),
                    hpf_relpath=str(item.get('hpf_relpath') or ''),
                    csv_relpath=str(item.get('csv_relpath') or ''),
                    recording_date_raw=row_out['recording_date_raw'],
                    recording_datetime_iso=dt_iso,
                    recording_date_fmt=item['_fmt_kind'],
                    recording_date_frac_digits=item['_frac_digits'],
                    duration_s=row_out['duration_s'],
                )
            )

        for item in undated:
            cond = str(item['condition'])
            trig_same = item.get('trigger_sensitivity_same_onset')
            trig_flag = bool(trig_same is not True)
            if trig_flag:
                n_trig_flagged += 1
            planned_pos = (
                int(planned_conds.index(cond) + 1)
                if cond in planned_conds
                else float('nan')
            )
            row_out = dict(
                subject=subj,
                score_subject=score_subj,
                planned_slot=slot_key,
                planned_slot_source=slot_source,
                system='Cortex',
                task=TASK_NAME,
                condition=cond,
                capture_trial=int(item['capture_trial']),
                staging_trial=item.get('staging_trial'),
                recording_date_raw=str(item.get('recording_date_raw') or ''),
                recording_datetime_iso='',
                recording_date_fmt=None,
                recording_date_frac_digits=0,
                duration_s=float(item.get('duration_s', float('nan'))),
                chronological_trial_index=float('nan'),
                observed_condition_block_index=float('nan'),
                planned_condition_order=planned_pos,
                observed_condition_sequence=observed_seq_str,
                planned_condition_sequence=planned_seq_str,
                matches_planned_condition_order=None,
                is_condition_switch=False,
                within_condition_repeat_rest_s=float('nan'),
                between_condition_washout_s=float('nan'),
                washout_sec=float('nan'),
                short_washout_flag=False,
                has_extra_retake_subject=has_extra,
                n_largeflick_hpf_in_dir=n_total_files,
                n_unselected_extra_largeflick_hpf=len(extra_items),
                trigger_status=str(item.get('trigger_status') or ''),
                trigger_sensitivity_same_onset=bool(trig_same) if trig_same is not None else False,
                trigger_sensitivity_flag=trig_flag,
                order_verification_status='ORDER_UNVERIFIED',
            )
            audit_rows.append(row_out)
            inventory_all.append(
                dict(
                    subject=subj,
                    is_selected=True,
                    condition=cond,
                    capture_trial=int(item['capture_trial']),
                    hpf_relpath=str(item.get('hpf_relpath') or ''),
                    csv_relpath=str(item.get('csv_relpath') or ''),
                    recording_date_raw=row_out['recording_date_raw'],
                    recording_datetime_iso='',
                    recording_date_fmt=None,
                    recording_date_frac_digits=0,
                    duration_s=row_out['duration_s'],
                )
            )

        for ex in extra_items:
            inventory_all.append(dict(ex))

        cortex_subject_summaries[subj] = dict(
            subject=subj,
            score_subject=score_subj,
            planned_slot=slot_key,
            planned_slot_source=slot_source,
            system='Cortex',
            planned_sequence=planned_seq_str,
            observed_block_sequence=observed_seq_str,
            observed_distinct_conditions=observed_distinct,
            matches_planned_condition_order=matches_planned,
            min_between_condition_washout_s=float(min(subj_washouts)) if subj_washouts else None,
            n_short_washout_switch_trials=n_short_washout,
            has_extra_retake_subject=has_extra,
            n_unselected_extra_largeflick_hpf=len(extra_items),
            n_trigger_sensitivity_flagged_trials=n_trig_flagged,
            order_verification_status=(
                'HPF_7DIGIT_RECORDING_DATE' if len(dated) == len(enriched) else 'ORDER_UNVERIFIED'
            ),
        )

    subject_governance_rows: list[dict[str, Any]] = []
    vicon_planned_order: list[dict[str, Any]] = []
    for sm in sorted(all_subjects_meta, key=lambda r: (str(r['system']), str(r['subject']))):
        subj = str(sm['subject'])
        sys_name = str(sm['system'])
        sc_subj = str(sm.get('score_subject') or '')
        slot_key, slot_source = _slot_for(sc_subj)
        planned_entry = slots_map.get(slot_key, {}) if slot_key else {}
        planned_seq = str(planned_entry.get('planned_sequence') or '')
        if sys_name == 'Vicon':
            subject_governance_rows.append(
                dict(
                    subject=subj,
                    score_subject=sc_subj,
                    planned_slot=slot_key,
                    planned_slot_source=slot_source,
                    system='Vicon',
                    planned_cohort_group=(
                        ASSUMED_DESIGNATION_NOT_USED
                        if using_mapping
                        else HARD_CODED_COHORT_DESIGNATION['Vicon']
                    ),
                    planned_sequence=planned_seq,
                    observed_block_sequence=None,
                    matches_planned_condition_order=None,
                    order_verification_status='ORDER_UNVERIFIED',
                    digital_timestamp_note='C3D filesystem mtime reflects export time only; acquisition order unverified in digital headers',
                )
            )
            vicon_planned_order.append(
                dict(
                    subject=subj,
                    score_subject=sc_subj,
                    planned_slot=slot_key,
                    planned_condition_sequence=planned_seq,
                    planned_slot_source=slot_source,
                    order_status='ORDER_UNVERIFIED',
                )
            )
        else:
            csum = cortex_subject_summaries.get(subj, {})
            subject_governance_rows.append(
                dict(
                    subject=subj,
                    score_subject=sc_subj,
                    planned_slot=slot_key,
                    planned_slot_source=slot_source,
                    system='Cortex',
                    planned_cohort_group=(
                        ASSUMED_DESIGNATION_NOT_USED
                        if using_mapping
                        else HARD_CODED_COHORT_DESIGNATION['Cortex']
                    ),
                    **{
                        k: v
                        for k, v in csum.items()
                        if k not in ('subject', 'score_subject', 'planned_slot', 'planned_slot_source', 'system')
                    },
                )
            )

    if using_mapping:
        # The researcher mapping replaces the hard-coded Vicon=S1..S8 / Cortex=S9..S12 designation,
        # so neither it nor the per-slot `planned_system` derived from it is presented as fact.
        planned_by_slot_out: dict[str, dict[str, Any]] = {}
        for slot_name, slot_info in slots_map.items():
            slot_copy = deepcopy(slot_info)
            if 'planned_system' in slot_copy:
                slot_copy['planned_system'] = ASSUMED_DESIGNATION_NOT_USED
            planned_by_slot_out[slot_name] = slot_copy
        cohort_designation_out: Any = ASSUMED_DESIGNATION_NOT_USED
    else:
        planned_by_slot_out = slots_map
        cohort_designation_out = dict(HARD_CODED_COHORT_DESIGNATION)

    order_df = pd.DataFrame(audit_rows, columns=list(audit_cols))
    governance = dict(
        method_status='PROVISIONAL',
        task=TASK_NAME,
        order_workbook=order_workbook_rel,
        order_workbook_sha256=order_workbook_sha256,
        order_sheet_found=bool(planned_order_info.get('sheet_found', False)),
        order_sheet_name=planned_order_info.get('sheet_name'),
        order_mapping_source=SLOT_SOURCE_RESEARCHER if using_mapping else SLOT_SOURCE_ASSUMED,
        order_mapping_path=order_mapping_rel if using_mapping else None,
        order_mapping_sha256=order_mapping_sha256 if using_mapping else None,
        planned_cohort_designation=cohort_designation_out,
        vicon_order_verification_status='ORDER_UNVERIFIED',
        cortex_order_verification_status='HPF_7DIGIT_RECORDING_DATE',
        planned_order_audit_role='DESCRIPTIVE_ONLY_NOT_USED_BY_ANY_STATISTIC',
        short_washout_threshold_s=SHORT_WASHOUT_THRESHOLD_S,
        planned_sequences_by_slot=planned_by_slot_out,
        subjects=subject_governance_rows,
        vicon_planned_order=vicon_planned_order,
        cortex_hpf_inventory=inventory_all,
    )
    return order_df, governance


def _build_channel_row(
    base: dict[str, Any],
    muscle: str,
    variant: str,
    res: dict[str, Any],
    extra: dict[str, Any],
) -> dict[str, Any]:
    row = dict(base)
    row['muscle'] = muscle
    row['muscle_stratum'] = 'Primary_Distal_6' if muscle in PRIMARY_MUSCLES else 'Secondary_Proximal_2'
    row['variant'] = variant
    row.update(extra)
    for k, v in res.items():
        if k in ('z_uv', 'clean_mask'):
            continue
        row[k] = v
    return row


def _build_rejected_channel_row(
    base: dict[str, Any],
    muscle: str,
    variant: str,
    apply_notch: bool,
    reason: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    row = dict(base)
    row.update(
        muscle=muscle,
        muscle_stratum='Primary_Distal_6' if muscle in PRIMARY_MUSCLES else 'Secondary_Proximal_2',
        variant=variant,
        status='REJECTED',
        reason=str(reason),
        fs_hz=float(extra.get('rate_hz', np.nan)),
        apply_notch=bool(apply_notch),
        raw_bad_fraction=np.nan,
        guarded_bad_fraction=np.nan,
        clean_fraction=np.nan,
        n_raw_bad_runs=0,
        max_raw_bad_run_ms=np.nan,
        n_clean_samples=0,
        n_clean_burst_windows=0,
        bandpass_power_fraction=np.nan,
        notch_rms_uv=np.nan,
        low_snr_flag=False,
        rms_uv=np.nan,
        p95_env_uv=np.nan,
        p90_env_uv=np.nan,
        p50_env_uv=np.nan,
        burst_tonic_ratio=np.nan,
        mav_uv=np.nan,
        iemg_uv_s=np.nan,
    )
    row.update(extra)
    return row


def _pair_fingerprint(pair: dict[str, Any]) -> tuple[Any, ...]:
    s = pair['score']
    return (
        pair['motion']['job_id'],
        s['subject'],
        positive_trial(s['score_trial']),
        s['score_source']['sheet'],
        s['score_source']['excel_row'],
    )


def run_pipeline(
    root: Path,
    out: Path,
    audit_arg: str,
    angles_arg: str,
    pairing_arg: str,
    secondary_arg: str,
    order_workbook_arg: str,
    preflight_arg: str | None,
    confirm_vicon_numbering_variants: bool,
    order_mapping_arg: str | None = None,
) -> dict[str, Any]:
    """Execute the complete LargeFlick 20 s biomechanics pipeline inside `out`.

    `order_mapping_arg` (optional, relative to `root`) is the researcher subject -> planned
    Order-sheet slot CSV; it is registered in the input ledger and fully validated (format,
    subject coverage, slots) before any raw file is hashed or any signal is processed.
    """
    started_at = datetime.now().astimezone().isoformat()
    inp = Inputs(root)

    # ------------------------------------------------------------------
    # 1. Upstream Seal & Exact-Cell Verification Gate
    # ------------------------------------------------------------------
    archive_specs: list[tuple[str, str]] = [
        ('audit', audit_arg),
        ('angles', angles_arg),
        ('pairing', pairing_arg),
        ('secondary_report', secondary_arg),
    ]
    if preflight_arg:
        archive_specs.append(('preflight', preflight_arg))

    archive_paths: dict[str, Path] = {}
    archive_inputs: list[dict[str, str]] = []
    for role, rel_arg in archive_specs:
        arc_dir, arc_rel = _resolve_rel_inside_root(root, rel_arg)
        verify_archive(arc_dir)
        seal_path = arc_dir / 'FINAL_HASHES.json'
        inp.add(seal_path.relative_to(root).as_posix())
        seal_digest = sha(seal_path)
        archive_paths[role] = arc_dir
        archive_inputs.append(dict(role=role, path=arc_rel, seal_sha256=seal_digest))
        run_p = arc_dir / 'run.json'
        if run_p.is_file():
            inp.add(run_p.relative_to(root).as_posix())

    audit_dir = archive_paths['audit']
    angles_dir = archive_paths['angles']
    pairing_dir = archive_paths['pairing']
    secondary_dir = archive_paths['secondary_report']

    angles_run = load(inp.add((angles_dir / 'run.json').relative_to(root).as_posix()))
    pairing_run = load(inp.add((pairing_dir / 'run.json').relative_to(root).as_posix()))
    if angles_run.get('definition') is not None and angles_run.get('definition') != 'M-R':
        raise ValueError('UNACCEPTED_UPSTREAM_ANGLES_DEFINITION')
    if pairing_run.get('trial_policy') is not None and pairing_run.get('trial_policy') != 'capture':
        raise ValueError('UNACCEPTED_UPSTREAM_TRIAL_POLICY')

    raw_trials_all = load(inp.add((audit_dir / 'raw_trial_sources.json').relative_to(root).as_posix()))
    for aux_name in ('subjects.csv', 'subject_tasks.csv', 'summary.json'):
        aux_p = audit_dir / aux_name
        if aux_p.is_file():
            inp.add(aux_p.relative_to(root).as_posix())

    all_jobs = load(inp.add((angles_dir / 'jobs.json').relative_to(root).as_posix()))
    identity_mapping = load(inp.add((angles_dir / 'identity_mapping.json').relative_to(root).as_posix()))
    if len(set(identity_mapping.values())) != len(identity_mapping):
        raise ValueError('IDENTITY_MAPPING_NOT_BIJECTIVE')

    angles_score_cells = load(inp.add((angles_dir / 'score_cells.json').relative_to(root).as_posix()))
    sec_score_cells = load(inp.add((secondary_dir / 'score_cells.json').relative_to(root).as_posix()))
    angles_staging_cells = load(inp.add((angles_dir / 'staging_cells.json').relative_to(root).as_posix()))
    prior_pairs_all = load(inp.add((pairing_dir / 'pairs.json').relative_to(root).as_posix()))

    score_xlsx_path = inp.add('All_Score.xlsx')
    fresh_score_cells = sheet_rows(score_xlsx_path)
    if fresh_score_cells != angles_score_cells or fresh_score_cells != sec_score_cells:
        raise ValueError('SCORE_CELLS_CHANGED_REQUIRES_NEW_PAIRING')

    staging_workbook_rel = str(angles_run['staging_workbook'])
    staging_xlsx_path = inp.add(staging_workbook_rel)
    fresh_staging_cells = sheet_rows(staging_xlsx_path)
    if fresh_staging_cells != angles_staging_cells:
        raise ValueError('STAGING_CELLS_CHANGED')

    order_wb_path, order_wb_rel = _resolve_rel_inside_root(root, order_workbook_arg)
    inp.add(order_wb_rel)
    order_wb_sha256 = inp.rows[order_wb_rel]['sha256']
    planned_order_info = parse_planned_order_sheet(order_wb_path)

    # Researcher subject -> planned-slot mapping: register + format-check immediately (fail fast).
    order_mapping_entries: list[tuple[str, str | None]] | None = None
    order_mapping_rel: str | None = None
    order_mapping_sha256: str | None = None
    if order_mapping_arg:
        om_path, order_mapping_rel = _resolve_rel_inside_root(root, order_mapping_arg)
        if not om_path.is_file():
            raise ValueError('ORDER_MAPPING_FILE_NOT_FOUND')
        inp.add(order_mapping_rel)
        order_mapping_sha256 = str(inp.rows[order_mapping_rel]['sha256'])
        om_raw = om_path.read_bytes()
        if hashlib.sha256(om_raw).hexdigest() != order_mapping_sha256:
            raise ValueError('SOURCE_CHANGED_WITHIN_RUN')
        order_mapping_entries = parse_order_mapping_bytes(om_raw)

    print('UPSTREAM_SEALS_AND_EXACT_CELLS_VERIFIED', flush=True)

    # ------------------------------------------------------------------
    # 2. Key Alignment & Score Pairing (`LargeFlick`, `20.0 s`)
    # ------------------------------------------------------------------
    raw_lf = [r for r in raw_trials_all if r.get('task') == TASK_NAME]
    if not raw_lf:
        raise ValueError('NO_LARGEFLICK_TRIALS_IN_AUDIT')

    require_vicon_confirmation(raw_lf, confirm_vicon_numbering_variants)

    jobs_lf = [j for j in all_jobs if j.get('task') == TASK_NAME]
    if not jobs_lf:
        raise ValueError('NO_LARGEFLICK_JOBS_IN_ANGLES')

    systems_by_subject: dict[str, str] = {}
    for j in all_jobs:
        subj = str(j['subject'])
        sys_val = str(j['system'])
        if subj in systems_by_subject and systems_by_subject[subj] != sys_val:
            raise ValueError('SUBJECT_CROSSES_INSTRUMENTS')
        systems_by_subject[subj] = sys_val

    scores_lf: list[dict[str, Any]] = []
    score_sha = inp.rows['All_Score.xlsx']['sha256']
    for row in fresh_score_cells:
        try:
            sheet_task = canonical_task(row['sheet'])
        except Exception:
            continue
        if sheet_task != TASK_NAME:
            continue
        f = fields(row)
        if canonical_task(f['task']) != TASK_NAME or f['subject'] not in identity_mapping:
            raise ValueError('SCORE_IDENTITY_OR_TASK_CONFLICT')
        subj = str(identity_mapping[f['subject']])
        if subj not in systems_by_subject:
            raise ValueError('SCORE_SUBJECT_MISSING_FROM_JOBS')
        item: dict[str, Any] = dict(
            subject=subj,
            score_subject=str(f['subject']),
            system=systems_by_subject[subj],
            task=TASK_NAME,
            condition=str(f['mouse']),
            capture_trial=positive_trial(f['trial']),
            score_trial=f['trial'],
            score_grain='recording_trial',
            score_source=dict(
                workbook='All_Score.xlsx',
                sha256=score_sha,
                **row,
            ),
        )
        for ep_name in ENDPOINTS:
            val = numeric_cell(row['cells'].get(ep_name))
            why = 'VALID'
            if val is None:
                why = 'MISSING_OR_NONNUMERIC' if ep_name in row['cells'] else 'NOT_AVAILABLE_COLUMN'
            elif ep_name == 'accuracy' and not (0.0 <= val <= 100.0):
                why = 'INVALID_PERCENT_RANGE'
            elif ep_name == 'hittcount' and (val < 0.0 or val != int(val)):
                why = 'INVALID_NONNEGATIVE_INTEGER'
            item[ep_name] = float(val) if why == 'VALID' and val is not None else np.nan
            item[f'{ep_name}_status'] = why
        scores_lf.append(item)

    score_frame, score_key_audit = validate_recordings(
        pd.DataFrame(scores_lf, index=pd.RangeIndex(len(scores_lf)))
    )
    job_frame, job_key_audit = validate_recordings(pd.DataFrame(jobs_lf))

    kept_job_ids = set(job_frame['job_id'].tolist())
    unique_jobs_lf = [j for j in jobs_lf if j['job_id'] in kept_job_ids]
    positions = list(score_frame.index)
    if (
        len(set(positions)) != len(positions)
        or not set(positions).issubset(set(range(len(scores_lf))))
        or any(
            tuple(scores_lf[i][k] for k in KEY) != tuple(score_frame.loc[i, k] for k in KEY)
            for i in positions
        )
    ):
        raise ValueError('SCORE_QUARANTINE_POSITION_CONFLICT')
    unique_scores_lf = [deepcopy(scores_lf[i]) for i in positions]

    pairs_lf, pair_failures, unmatched_jobs = pair_staging_scores(
        unique_scores_lf, unique_jobs_lf, 'capture'
    )
    prior_pairs_lf = [p for p in prior_pairs_all if p['motion']['task'] == TASK_NAME]
    if sorted(map(_pair_fingerprint, pairs_lf)) != sorted(map(_pair_fingerprint, prior_pairs_lf)):
        raise ValueError('PAIRING_DIFFERS_FROM_VERIFIED_CAPTURE_POLICY')

    matched_scores_by_job = {p['motion']['job_id']: p['score'] for p in pairs_lf}
    if len(matched_scores_by_job) != len(pairs_lf):
        raise ValueError('RECORDING_HAS_MULTIPLE_SCORES')

    jobs_by_id = {j['job_id']: j for j in unique_jobs_lf}
    raw_by_id = {r['trial']: r for r in raw_lf if r.get('trial') in kept_job_ids}
    if set(raw_by_id.keys()) != set(jobs_by_id.keys()):
        raise ValueError('AUDIT_RAW_SOURCES_MISMATCH_UNIQUE_JOBS')

    # Subject-coverage + Order-sheet slot validation of the researcher mapping, before any raw
    # motion/EMG file is hashed or processed (fail fast on a bad mapping file).
    order_mapping: dict[str, str | None] | None = None
    if order_mapping_entries is not None:
        order_mapping = validate_order_mapping(
            order_mapping_entries,
            largeflick_score_subjects(fresh_score_cells),
            planned_order_info,
        )
        for jid in jobs_by_id:
            s_pair = matched_scores_by_job.get(jid)
            job_score_subj = str(
                raw_by_id[jid].get('score_subject')
                or (s_pair.get('score_subject') if s_pair else '')
            )
            if job_score_subj not in order_mapping:
                raise ValueError('ORDER_MAPPING_MISSING_SUBJECT')
        n_mapped_slots = sum(1 for v in order_mapping.values() if v is not None)
        print(f'ORDER_MAPPING_VALIDATED {n_mapped_slots}/{len(order_mapping)}', flush=True)

    # Pre-register all raw motion, EMG, sibling .hpf, and extra Cortex .hpf/.csv files
    # so inputs_before.json captures the complete immutable input universe upfront.
    selected_cortex_csvs: set[str] = set()
    selected_cortex_hpfs: set[str] = set()
    cortex_subject_dirs: dict[str, Path] = {}
    ordered_job_ids = sorted(
        jobs_by_id.keys(),
        key=lambda jid: (
            str(jobs_by_id[jid]['system']),
            str(jobs_by_id[jid]['subject']),
            str(jobs_by_id[jid]['condition']),
            positive_trial(jobs_by_id[jid]['capture_trial']),
        ),
    )

    for jid in ordered_job_ids:
        r_src = raw_by_id[jid]
        j_src = jobs_by_id[jid]
        for k_chk in ('subject', 'system', 'task', 'condition'):
            if str(r_src[k_chk]) != str(j_src[k_chk]):
                raise ValueError(f'RAW_JOB_METADATA_CONFLICT:{k_chk}')
        if positive_trial(r_src['capture_trial']) != positive_trial(j_src['capture_trial']):
            raise ValueError('RAW_JOB_CAPTURE_TRIAL_CONFLICT')
        if r_src.get('start_1based') != j_src.get('start_1based'):
            raise ValueError('RAW_JOB_START_CONFLICT')

        m_info = r_src['motion']
        e_info = r_src['emg']
        if m_info.get('path') != j_src.get('path') or m_info.get('sha256') != j_src.get('sha256'):
            raise ValueError('RAW_JOB_MOTION_PATH_OR_SHA_CONFLICT')

        inp.add(m_info['path'], m_info['sha256'])
        ep = inp.add(e_info['path'], e_info['sha256'])
        if str(r_src['system']) == 'Cortex':
            ep_rel = ep.relative_to(root).as_posix()
            selected_cortex_csvs.add(ep_rel)
            cortex_subject_dirs[str(r_src['subject'])] = ep.parent
            hpf_sib = ep.with_suffix('.hpf')
            if not hpf_sib.is_file():
                raise ValueError('MISSING_SIBLING_HPF')
            hpf_rel = hpf_sib.relative_to(root).as_posix()
            inp.add(hpf_rel)
            selected_cortex_hpfs.add(hpf_rel)

    extra_cortex_by_subj = _discover_extra_cortex_largeflick_files(
        root=root,
        cortex_subject_dirs=cortex_subject_dirs,
        selected_hpf_relpaths=selected_cortex_hpfs,
        selected_csv_relpaths=selected_cortex_csvs,
        inp=inp,
    )

    # Lock input ledger and persist inputs_before.json prior to signal/stats computation
    inp.locked = True
    save_json(out / 'inputs_before.json', inp.rows)
    save_json(out / 'archive_inputs.json', archive_inputs)

    print(f'LARGEFLICK_TRIALS_PAIRED {len(ordered_job_ids)}', flush=True)

    # ------------------------------------------------------------------
    # 3. Signal, Kinematics & Vicon Single-C3D Phase Extraction
    # ------------------------------------------------------------------
    trial_rows: list[dict[str, Any]] = []
    channel_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    selected_cortex_order_entries: list[dict[str, Any]] = []
    subjects_meta_seen: dict[str, dict[str, str]] = {}
    trial_failures: list[dict[str, Any]] = []

    for idx_tr, jid in enumerate(ordered_job_ids, start=1):
        r_src = raw_by_id[jid]
        s_match = matched_scores_by_job.get(jid)
        subj = str(r_src['subject'])
        score_subj = str(r_src.get('score_subject') or (s_match.get('score_subject') if s_match else ''))
        sys_name = str(r_src['system'])
        cond = str(r_src['condition'])
        cap_trial = positive_trial(r_src['capture_trial'])
        stag_trial = r_src.get('staging_trial')
        score_trial = positive_trial(s_match['score_trial']) if s_match is not None else None
        start_1based_raw = r_src.get('start_1based')
        if start_1based_raw is None:
            raise ValueError('MISSING_START_1BASED')
        start_1based = int(start_1based_raw)
        if sys_name == 'Vicon' and start_1based != 1:
            raise ValueError('VICON_ORIGIN_CONFLICT')

        subjects_meta_seen[subj] = dict(subject=subj, score_subject=score_subj, system=sys_name)

        motion_rel = str(r_src['motion']['path'])
        motion_sha = str(r_src['motion']['sha256'])
        emg_rel = str(r_src['emg']['path'])
        emg_sha = str(r_src['emg']['sha256'])

        mp = inp.add(motion_rel, motion_sha)
        ep = inp.add(emg_rel, emg_sha)

        # --- 3A. 20.0 s Horizontal Mouse Kinematics ---
        try:
            pts = read_c3d_mouse_points(mp, sys_name)
            kin = compute_largeflick_kinematics(
                pts['points'],
                pts['residuals'],
                pts['fs'],
                start_1based=start_1based,
                length_to_mm=pts['length_to_mm'],
                seconds=int(round(NOMINAL_DURATION_S)),
                return_arrays=(sys_name == 'Vicon'),
            )
        except Exception as kin_exc:
            kin = dict(
                status='KINEMATICS_UNAVAILABLE',
                reason=str(kin_exc),
                fs_hz=np.nan,
                exposure_s=np.nan,
                mean_speed_mm_s=np.nan,
                total_path_mm=np.nan,
                median_speed_mm_s=np.nan,
                peak_speed_p90_mm_s=np.nan,
                peak_speed_p95_mm_s=np.nan,
                max_speed_mm_s=np.nan,
                low_speed_fraction_50=np.nan,
                moving_speed_median_50=np.nan,
                low_speed_fraction_25=np.nan,
                low_speed_fraction_100=np.nan,
                low_speed_fraction_150=np.nan,
                moving_intervals_50=None,
                low_speed_intervals_50=None,
                speed=np.empty(0, dtype=np.float64),
                moving_mask_50=np.empty(0, dtype=bool),
            )

        trial_rows.append(
            dict(
                trial=jid,
                subject=subj,
                score_subject=score_subj,
                system=sys_name,
                task=TASK_NAME,
                condition=cond,
                capture_trial=cap_trial,
                staging_trial=stag_trial,
                score_trial=score_trial,
                start_1based=start_1based,
                Score=float(s_match['Score']) if (s_match is not None and pd.notna(s_match['Score'])) else np.nan,
                accuracy=float(s_match['accuracy']) if (s_match is not None and pd.notna(s_match['accuracy'])) else np.nan,
                hittcount=float(s_match['hittcount']) if (s_match is not None and pd.notna(s_match['hittcount'])) else np.nan,
                kinematics_status=str(kin['status']),
                kinematics_reason=str(kin.get('reason') or ''),
                motion_fs_hz=float(kin.get('fs_hz', np.nan)),
                kinematics_exposure_s=float(kin.get('exposure_s', np.nan)),
                mean_speed_mm_s=float(kin['mean_speed_mm_s']),
                total_path_mm=float(kin['total_path_mm']),
                peak_speed_p95_mm_s=float(kin['peak_speed_p95_mm_s']),
                peak_speed_p90_mm_s=float(kin['peak_speed_p90_mm_s']),
                median_speed_mm_s=float(kin['median_speed_mm_s']),
                max_speed_mm_s=float(kin.get('max_speed_mm_s', np.nan)),
                low_speed_fraction_50=float(kin['low_speed_fraction_50']),
                low_speed_fraction_25=float(kin['low_speed_fraction_25']),
                low_speed_fraction_100=float(kin['low_speed_fraction_100']),
                low_speed_fraction_150=float(kin['low_speed_fraction_150']),
                moving_speed_median_50=float(kin['moving_speed_median_50']),
                motion_path=motion_rel,
                motion_sha256=motion_sha,
                emg_path=emg_rel,
                emg_sha256=emg_sha,
            )
        )

        # --- 3B. Native-Rate 20.0 s EMG & Vicon Single-C3D Phase Split ---
        base_ch = dict(
            trial=jid,
            subject=subj,
            score_subject=score_subj,
            system=sys_name,
            task=TASK_NAME,
            condition=cond,
            capture_trial=cap_trial,
            staging_trial=stag_trial,
            score_trial=score_trial,
            start_1based=start_1based,
        )
        sync_status = 'task_origin_provisional' if sys_name == 'Vicon' else 'trigger_mapping_provisional'
        order_status_trial = 'ORDER_UNVERIFIED' if sys_name == 'Vicon' else 'HPF_7DIGIT_RECORDING_DATE_PENDING'

        c_motion: FloatC3D | None = None
        c_emg: FloatC3D | None = None
        try:
            trigger_status: str | None = None
            trigger_same_onset: bool | None = None
            trigger_index: int | None = None
            streams: dict[str, dict[str, Any]] | None = None

            if sys_name == 'Vicon':
                c_emg = FloatC3D(ep)
                emg_start_s = 0.0
            elif sys_name == 'Cortex':
                if r_src.get('stage_emg_filename_matches_manifest') is not True:
                    raise ValueError('STAGING_EMG_MISMATCH')
                c_motion = FloatC3D(mp)
                trig_indices = [
                    i for i, lbl in enumerate(c_motion.labels) if str(lbl).strip().lower() == 'trigger1'
                ]
                if len(trig_indices) != 1:
                    raise ValueError('TRIGGER_CHANNEL_AMBIGUOUS')
                trig_diag = trigger_diagnostics(c_motion.channel(trig_indices[0]), c_motion.fa)
                trigger_status = str(trig_diag.get('status'))
                trigger_same_onset = bool(trig_diag.get('sensitivity_same_onset'))
                trigger_index = trig_diag.get('selected_index')
                if trigger_index is None:
                    raise ValueError('UNRESOLVED_TRIGGER_' + trigger_status)
                emg_start_s = task_emg_start(start_1based, c_motion.fm, int(trigger_index), c_motion.fa)
                streams, hpf_meta = _read_cortex_csv_and_hpf(ep, inp)
                dt_chk = parse_hpf_recording_date_info(hpf_meta['recording_date_raw'])
                order_status_trial = (
                    'HPF_7DIGIT_RECORDING_DATE' if dt_chk['dt'] is not None else 'ORDER_UNVERIFIED'
                )
                selected_cortex_order_entries.append(
                    dict(
                        subject=subj,
                        score_subject=score_subj,
                        condition=cond,
                        capture_trial=cap_trial,
                        staging_trial=stag_trial,
                        recording_date_raw=hpf_meta['recording_date_raw'],
                        duration_s=hpf_meta['duration_s'],
                        hpf_relpath=hpf_meta['hpf_relpath'],
                        csv_relpath=emg_rel,
                        trigger_status=trigger_status,
                        trigger_sensitivity_same_onset=trigger_same_onset,
                    )
                )
            else:
                raise ValueError(f'UNSUPPORTED_SYSTEM:{sys_name}')

            for muscle in ALL_MUSCLES:
                extra_meta: dict[str, Any] = dict(
                    source_path=emg_rel,
                    source_sha256=emg_sha,
                    motion_path=motion_rel,
                    motion_sha256=motion_sha,
                    synchronization_status=sync_status,
                    order_status=order_status_trial,
                    emg_start_seconds=float(emg_start_s),
                    trigger_index=trigger_index,
                    trigger_status=trigger_status,
                    trigger_sensitivity_same_onset=trigger_same_onset,
                )
                try:
                    if sys_name == 'Vicon':
                        assert c_emg is not None
                        prefix = MUSCLE_TO_PREFIX[muscle]
                        ch_idx = selected_vicon_channel(c_emg, prefix)
                        full_sig = c_emg.channel(ch_idx)
                        fs = float(c_emg.fa)
                        unit = str(c_emg.units[ch_idx]).strip()
                        lo, hi = segment_indices(fs, len(full_sig), emg_start_s, NOMINAL_DURATION_S)
                        x_seg = np.asarray(full_sig[lo:hi], dtype=np.float64)
                        blank_mask = None
                        extra_meta.update(
                            raw_channel=str(c_emg.labels[ch_idx]),
                            unit=unit,
                            rate_hz=fs,
                            raw_start=int(lo),
                            raw_stop=int(hi),
                            native_values_csv_precision_equal=None,
                            clock_max_abs_err_s=0.0,
                            blank_ts_in_window=0,
                        )
                    else:
                        assert streams is not None
                        csv_name = MUSCLE_TO_CSV_NAME[muscle]
                        if csv_name not in streams:
                            raise ValueError('MISSING_NAMED_CSV_CHANNEL')
                        st = streams[csv_name]
                        if not st['native_values_csv_precision_equal']:
                            raise ValueError('NATIVE_HPF_CSV_PRECISION_MISMATCH')
                        fs = float(st['native_meta'].get('PerChannelSampleRate', 'nan'))
                        unit = str(st['unit']).strip()
                        arr_native = st['native_array']
                        n_native = len(arr_native)
                        clock_info = verify_float32_division_clock(
                            st['ts_csv'][:n_native],
                            fs=fs,
                            tol_s=float(SPEC_PARAMS['f32_tol_s']),
                        )
                        lo, hi = segment_indices(fs, n_native, emg_start_s, NOMINAL_DURATION_S)
                        if hi > len(st['ts_csv']):
                            raise ValueError('NOMINAL_SLICE_EXCEEDS_CSV_ROWS')
                        x_seg = np.asarray(arr_native[lo:hi], dtype=np.float64)
                        blank_mask = ~np.isfinite(st['ts_csv'][lo:hi])
                        extra_meta.update(
                            raw_channel=csv_name,
                            unit=unit,
                            rate_hz=fs,
                            raw_start=int(lo),
                            raw_stop=int(hi),
                            native_values_csv_precision_equal=True,
                            clock_max_abs_err_s=float(clock_info['max_abs_err_s']),
                            blank_ts_in_window=int(np.sum(blank_mask)),
                        )

                    for variant_name, apply_notch in EMG_VARIANTS:
                        need_arrays = bool(sys_name == 'Vicon' and variant_name == 'primary_notched')
                        res_emg = analyze_emg_channel(
                            x_seg,
                            fs=fs,
                            system=sys_name,
                            unit=unit,
                            blank_ts_mask=blank_mask,
                            apply_notch=apply_notch,
                            nominal_sec=NOMINAL_DURATION_S,
                            return_arrays=need_arrays,
                        )
                        channel_rows.append(
                            _build_channel_row(base_ch, muscle, variant_name, res_emg, extra_meta)
                        )

                        if need_arrays:
                            assert c_emg is not None
                            if (
                                kin['status'] == 'VALID_KINEMATICS'
                                and res_emg['status'] == 'VALID'
                                and len(kin.get('moving_mask_50', ())) > 0
                            ):
                                ph_res = compute_vicon_phase_emg(
                                    z_uv=res_emg['z_uv'],
                                    clean_mask=res_emg['clean_mask'],
                                    fa=float(c_emg.fa),
                                    fm=float(c_emg.fm),
                                    ratio=int(c_emg.ratio),
                                    moving_mask_50=kin['moving_mask_50'],
                                )
                            else:
                                ph_res = dict(
                                    status='INSUFFICIENT_PHASE_SUPPORT',
                                    reason='KINEMATICS_OR_CHANNEL_UNAVAILABLE',
                                    flick_rms_uv=np.nan,
                                    settle_rms_uv=np.nan,
                                    log2_flick_to_settle=np.nan,
                                    flick_clean_s=0.0,
                                    settle_clean_s=0.0,
                                )
                            phase_rows.append(
                                dict(
                                    **base_ch,
                                    muscle=muscle,
                                    fa_hz=float(c_emg.fa),
                                    fm_hz=float(c_emg.fm),
                                    analog_ratio=int(c_emg.ratio),
                                    **ph_res,
                                )
                            )
                except Exception as ch_exc:
                    for variant_name, apply_notch in EMG_VARIANTS:
                        channel_rows.append(
                            _build_rejected_channel_row(
                                base_ch, muscle, variant_name, apply_notch, str(ch_exc), extra_meta
                            )
                        )
                    if sys_name == 'Vicon':
                        phase_rows.append(
                            dict(
                                **base_ch,
                                muscle=muscle,
                                fa_hz=float(c_emg.fa) if c_emg is not None else np.nan,
                                fm_hz=float(c_emg.fm) if c_emg is not None else np.nan,
                                analog_ratio=int(c_emg.ratio) if c_emg is not None else 0,
                                status='INSUFFICIENT_PHASE_SUPPORT',
                                reason=str(ch_exc),
                                flick_rms_uv=np.nan,
                                settle_rms_uv=np.nan,
                                log2_flick_to_settle=np.nan,
                                flick_clean_s=0.0,
                                settle_clean_s=0.0,
                            )
                        )
        except Exception as tr_exc:
            trial_failures.append(dict(trial_index=idx_tr, system=sys_name, reason=str(tr_exc)))
            for muscle in ALL_MUSCLES:
                for variant_name, apply_notch in EMG_VARIANTS:
                    channel_rows.append(
                        _build_rejected_channel_row(
                            base_ch,
                            muscle,
                            variant_name,
                            apply_notch,
                            str(tr_exc),
                            dict(
                                source_path=emg_rel,
                                source_sha256=emg_sha,
                                motion_path=motion_rel,
                                motion_sha256=motion_sha,
                                synchronization_status='unresolved',
                                order_status=order_status_trial,
                            ),
                        )
                    )
                if sys_name == 'Vicon':
                    phase_rows.append(
                        dict(
                            **base_ch,
                            muscle=muscle,
                            fa_hz=np.nan,
                            fm_hz=np.nan,
                            analog_ratio=0,
                            status='INSUFFICIENT_PHASE_SUPPORT',
                            reason=str(tr_exc),
                            flick_rms_uv=np.nan,
                            settle_rms_uv=np.nan,
                            log2_flick_to_settle=np.nan,
                            flick_clean_s=0.0,
                            settle_clean_s=0.0,
                        )
                    )
        finally:
            if c_motion is not None:
                c_motion.close()
                del c_motion
            if c_emg is not None:
                c_emg.close()
                del c_emg

        if idx_tr % 24 == 0 or idx_tr == len(ordered_job_ids):
            print(f'TRIAL_PROGRESS {idx_tr}/{len(ordered_job_ids)}', flush=True)
            gc.collect()

    trial_df = pd.DataFrame(trial_rows)
    channel_df = pd.DataFrame(channel_rows)
    phase_df = pd.DataFrame(phase_rows)

    # Verify Sensor Name worksheet against all observed channel labels & write sensor_mapping.csv
    sensor_mapping_df = verify_sensor_mapping(
        workbook_path=order_wb_path,
        channel_df=channel_df,
        out_dir=out,
        confirm_number_variants=confirm_vicon_numbering_variants,
    )

    # ------------------------------------------------------------------
    # 4. Order Governance & Cortex .hpf 7-Decimal RecordingDate Audit
    # ------------------------------------------------------------------
    # `planned_order_info` was parsed from the same ledger-registered workbook bytes in step 1.
    cortex_order_df, order_governance = build_cortex_order_audit_and_governance(
        selected_cortex_trials=selected_cortex_order_entries,
        extra_by_subject=extra_cortex_by_subj,
        planned_order_info=planned_order_info,
        all_subjects_meta=list(subjects_meta_seen.values()),
        order_workbook_rel=order_wb_rel,
        order_workbook_sha256=order_wb_sha256,
        order_mapping=order_mapping,
        order_mapping_rel=order_mapping_rel,
        order_mapping_sha256=order_mapping_sha256,
    )
    save_csv(out / 'cortex_order_audit.csv', cortex_order_df)
    save_json(out / 'order_governance.json', order_governance)

    # ------------------------------------------------------------------
    # 5. Statistical Suite, Figures, Reports, Provenance & Invariance Gate
    # ------------------------------------------------------------------
    print('COMPUTING_LARGEFLICK_STATISTICAL_SUITE', flush=True)
    suite = run_largeflick_statistical_suite(
        channel_df=channel_df,
        trial_df=trial_df,
        phase_df=phase_df if not phase_df.empty else None,
        cortex_order_df=cortex_order_df if not cortex_order_df.empty else None,
    )

    save_csv(out / 'trial_kinematics_and_scores.csv', trial_df)
    save_csv(out / 'trial_channel_emg.csv', channel_df)
    save_csv(
        out / 'vicon_phase_split_emg.csv',
        phase_df,
        default_columns=(
            'trial', 'subject', 'system', 'task', 'condition', 'capture_trial',
            'muscle', 'status', 'reason', 'flick_rms_uv', 'settle_rms_uv',
            'log2_flick_to_settle', 'flick_clean_s', 'settle_clean_s',
        ),
    )
    save_csv(out / 'f1_distal_rms_contrasts.csv', suite['f1_df'])
    save_csv(out / 'f2_distal_p95env_contrasts.csv', suite['f2_df'])
    save_csv(out / 'f3_wrist_balance_contrasts.csv', suite['f3_df'])
    save_csv(out / 'k1_kinematics_contrasts.csv', suite['k1_df'])
    save_csv(out / 'performance_reference_contrasts.csv', suite['perf_contrasts_df'])
    save_csv(out / 'speed_efficiency_and_adjusted_contrasts.csv', suite['speed_efficiency_and_adj_df'])
    save_csv(out / 'f4_fe_cr1_models.csv', suite['fe_models_df'])
    save_csv(
        out / 'f4_fe_partials.csv',
        suite['fe_partials_df'],
        default_columns=(
            'subject', 'system', 'condition', 'capture_trial', 'emg_W',
            'emg_partial', 'outcome_partial', 'fitted', 'residual',
            'family', 'model_tag', 'system_scope', 'entity', 'outcome_name',
            'outcome_value', 'beta_emg', 'p_bonferroni',
        ),
    )
    save_csv(out / 'secondary_appendix_contrasts.csv', suite['secondary_appendix_df'])
    save_csv(out / 'subject_paired_differences.csv', suite['subject_paired_diffs_df'])
    save_csv(out / 'joint_subject_concordance.csv', suite['joint_concordance_df'])
    save_csv(out / 'repeatability_within_condition_sd.csv', suite['repeatability_sd_df'])
    save_csv(out / 'sensitivities_consolidated.csv', suite['sensitivities_summary_df'])
    save_csv(out / 'snr_stratification_audit.csv', suite['snr_audit_df'])
    save_csv(out / 'system_coverage_summary.csv', suite['coverage_df'])

    # Copy code & SPEC provenance into stage archive
    for rel_unit in (
        'tools/largeflick_signal.py',
        'tools/largeflick_kinematics.py',
        'tools/largeflick_stats.py',
        'tools/largeflick_report.py',
        'tools/largeflick_run.py',
        'tools/largeflick_validate.py',
        'verification/largeflick_biomechanics/SPEC.md',
    ):
        src_p = UNIT / rel_unit
        if src_p.is_file():
            shutil.copyfile(src_p, out / src_p.name)

    run_params = dict(
        task=TASK_NAME,
        nominal_duration_s=NOMINAL_DURATION_S,
        signal_spec_params=SPEC_PARAMS,
        kinematics_config=KINEMATICS_CONFIG,
        primary_speed_threshold_mm_s=PRIMARY_SPEED_THRESHOLD_MM_S,
        extra_speed_thresholds_mm_s=list(EXTRA_SPEED_THRESHOLDS_MM_S),
        short_washout_threshold_s=SHORT_WASHOUT_THRESHOLD_S,
        primary_muscles=list(PRIMARY_MUSCLES),
        secondary_muscles=list(SECONDARY_MUSCLES),
        conditions=list(CONDITIONS),
        contrasts=[f'{b}-{c}' for b, c in CONTRASTS],
        family_sizes=FAMILY_SIZES,
        emg_variants=[dict(name=v, apply_notch=n) for v, n in EMG_VARIANTS],
        confirm_vicon_numbering_variants=bool(confirm_vicon_numbering_variants),
        upstream_archives=archive_inputs,
        order_workbook=order_wb_rel,
        order_mapping=order_mapping_rel,
        order_mapping_source=order_governance['order_mapping_source'],
        staging_workbook=staging_workbook_rel,
        method_status='PROVISIONAL',
    )
    save_json(out / 'parameters.json', run_params)
    save_json(out / 'code_provenance.json', provenance())

    # Aggregate QC counts for the report (primary_notched variant rows of the channel table).
    qc_prim = (
        channel_df[channel_df['variant'] == 'primary_notched']
        if (not channel_df.empty and 'variant' in channel_df.columns)
        else pd.DataFrame()
    )

    def _qc_count(mask: Any) -> int:
        return int(np.count_nonzero(np.asarray(mask, dtype=bool)))

    def _qc_col(col: str) -> pd.Series:
        if qc_prim.empty or col not in qc_prim.columns:
            return pd.Series([], dtype=object)
        return qc_prim[col].astype(str)

    def _qc_subjects(sys_name: str) -> int:
        if qc_prim.empty or not {'system', 'subject'}.issubset(qc_prim.columns):
            return 0
        return int(qc_prim.loc[qc_prim['system'] == sys_name, 'subject'].nunique())

    qc_status = _qc_col('status')
    qc_counts = dict(
        n_trials=int(qc_prim['trial'].nunique()) if (not qc_prim.empty and 'trial' in qc_prim.columns) else 0,
        n_channel_rows=int(len(qc_prim)),
        n_valid_channel_rows=_qc_count(qc_status == 'VALID'),
        n_rejected_channel_rows=_qc_count(qc_status == 'REJECTED'),
        n_insufficient_clean_support_channel_rows=_qc_count(qc_status == 'INSUFFICIENT_CLEAN_SUPPORT'),
        n_envelope_insufficient=_qc_count(_qc_col('envelope_status') == 'INSUFFICIENT_CLEAN_BURST_WINDOWS'),
        n_hpf_csv_precision_mismatch=(
            _qc_count((qc_status == 'REJECTED') & (_qc_col('reason') == 'NATIVE_HPF_CSV_PRECISION_MISMATCH'))
            if ('reason' in qc_prim.columns and 'status' in qc_prim.columns)
            else 0
        ),
        n_vicon_subjects=_qc_subjects('Vicon'),
        n_cortex_subjects=_qc_subjects('Cortex'),
    )

    print('GENERATING_LARGEFLICK_FIGURES_AND_REPORTS', flush=True)
    completed_at = datetime.now().astimezone().isoformat()
    report_manifest = generate_largeflick_report_and_figures(
        out_dir=out,
        suite_results=suite,
        run_metadata=dict(
            started_at=started_at,
            completed_at=completed_at,
            analysis_date=completed_at[:10],
            method_status='PROVISIONAL',
            order_governance=order_governance,
            qc_counts=qc_counts,
        ),
    )

    # Re-hash all tracked input files and verify 100% byte & metadata invariance
    inputs_after = {name: snapshot(source(root, name)) for name in inp.rows}
    save_json(out / 'inputs_after.json', inputs_after)
    if inputs_after != inp.rows:
        raise ValueError('SOURCE_INPUT_CHANGED_DURING_RUN')

    for entry in archive_inputs:
        verify_archive(source(root, entry['path']), entry['seal_sha256'])

    prim_ch = (
        channel_df[channel_df['variant'] == 'primary_notched']
        if not channel_df.empty
        else pd.DataFrame()
    )
    n_prim_valid = int((prim_ch['status'] == 'VALID').sum()) if not prim_ch.empty else 0
    n_prim_low_snr = (
        int(prim_ch.loc[prim_ch['status'] == 'VALID', 'low_snr_flag'].eq(True).sum())
        if (not prim_ch.empty and 'low_snr_flag' in prim_ch.columns)
        else 0
    )
    n_kin_valid = (
        int((trial_df['kinematics_status'] == 'VALID_KINEMATICS').sum())
        if not trial_df.empty
        else 0
    )
    n_phase_valid = (
        int((phase_df['status'] == 'VALID_PHASE').sum())
        if (not phase_df.empty and 'status' in phase_df.columns)
        else 0
    )
    n_short_washout = (
        int(cortex_order_df['short_washout_flag'].eq(True).sum())
        if (not cortex_order_df.empty and 'short_washout_flag' in cortex_order_df.columns)
        else 0
    )
    n_extra_retake_files = sum(len(v) for v in extra_cortex_by_subj.values())

    run_summary = dict(
        status='LARGEFLICK_BIOMECHANICS_EXPLORATORY_COMPLETE',
        method_status='PROVISIONAL',
        formal_percent_mvc_available=False,
        started_at=started_at,
        completed_at=completed_at,
        source_invariance=True,
        upstream_archive_invariance=True,
        score_exact_cell_equivalence=True,
        staging_exact_cell_equivalence=True,
        confirm_vicon_numbering_variants=bool(confirm_vicon_numbering_variants),
        order_mapping_source=order_governance['order_mapping_source'],
        order_mapping_path=order_governance['order_mapping_path'],
        order_mapping_sha256=order_governance['order_mapping_sha256'],
        n_subjects=int(trial_df['subject'].nunique()) if not trial_df.empty else 0,
        n_trials=int(len(trial_df)),
        n_paired_scores=int(len(pairs_lf)),
        n_quarantined_score_rows=int(len(scores_lf) - len(unique_scores_lf)),
        n_quarantined_job_rows=int(len(jobs_lf) - len(unique_jobs_lf)),
        n_unmatched_jobs=int(len(unmatched_jobs)),
        n_pair_failures=int(len(pair_failures)),
        n_trial_processing_failures=int(len(trial_failures)),
        n_valid_kinematics_trials=n_kin_valid,
        n_channel_rows_total=int(len(channel_df)),
        n_primary_channel_rows=int(len(prim_ch)),
        n_primary_valid_channels=n_prim_valid,
        n_primary_low_snr_valid_channels=n_prim_low_snr,
        primary_status_counts=(
            dict(Counter(prim_ch['status'].astype(str))) if not prim_ch.empty else {}
        ),
        n_vicon_phase_rows=int(len(phase_df)),
        n_vicon_phase_valid=n_phase_valid,
        n_cortex_order_rows=int(len(cortex_order_df)),
        n_cortex_short_washout_switch_trials=n_short_washout,
        n_cortex_extra_retake_files=n_extra_retake_files,
        n_sensor_mapping_rows=int(len(sensor_mapping_df)),
        figures_png_count=len(report_manifest['figures_png']),
        figures_svg_count=len(report_manifest['figures_svg']),
        report_files=['REPORT.md', 'REPORT.html'],
        score_key_audit_rows=int(len(score_key_audit)),
        motion_key_audit_rows=int(len(job_key_audit)),
    )
    save_json(out / 'run.json', run_summary)
    return run_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, help='Study data root directory')
    parser.add_argument(
        '--output',
        required=True,
        help='New non-existing output stage directory inside --data-root',
    )
    parser.add_argument(
        '--audit',
        default='6.Reproducibility/emg_source_completeness_20261203_02',
        help='Relative path to sealed upstream EMG source completeness archive',
    )
    parser.add_argument(
        '--angles',
        default='6.Reproducibility/cortex_staging_mr_angles_20261202_02',
        help='Relative path to sealed upstream Cortex staging M-R angles archive',
    )
    parser.add_argument(
        '--pairing',
        default='6.Reproducibility/cortex_staging_mr_analysis_20261202_01',
        help='Relative path to sealed upstream capture pairing archive',
    )
    parser.add_argument(
        '--secondary-report',
        default='6.Reproducibility/accuracy_hittcount_report_20261203_02',
        help='Relative path to sealed upstream secondary accuracy/hittcount report archive',
    )
    parser.add_argument(
        '--order-workbook',
        default='0.Document/3.滑鼠特性測試順序與表格_非對稱滑鼠研究run3_2502.xlsx',
        help='Relative path to order and Sensor Name workbook under --data-root',
    )
    parser.add_argument(
        '--preflight',
        default=None,
        help='Optional relative path to sealed preflight stage under --data-root',
    )
    parser.add_argument(
        '--confirm-vicon-numbering-variants',
        action='store_true',
        help='Explicit researcher confirmation for off-by-1 Vicon channel numbering variants',
    )
    parser.add_argument(
        '--order-mapping',
        default=None,
        help=(
            'Optional relative path (under --data-root) to the researcher UTF-8 CSV '
            '`score_subject,planned_slot` assigning each LargeFlick score-sheet subject its '
            'Order-sheet slot (blank slot = unknown). Without it the planned slot is ASSUMED to '
            'equal the score-sheet subject code number. Descriptive order audit only.'
        ),
    )
    args = parser.parse_args(argv)

    root = Path(args.data_root).resolve()
    try:
        out = prepare_output_archive(root, args.output)
    except Exception:
        print('REJECTED_LARGEFLICK_OUTPUT_DESTINATION', flush=True)
        return 2

    try:
        run_pipeline(
            root=root,
            out=out,
            audit_arg=args.audit,
            angles_arg=args.angles,
            pairing_arg=args.pairing,
            secondary_arg=args.secondary_report,
            order_workbook_arg=args.order_workbook,
            preflight_arg=args.preflight,
            confirm_vicon_numbering_variants=bool(args.confirm_vicon_numbering_variants),
            order_mapping_arg=args.order_mapping,
        )
        seal(out)
        print('SEALED_LARGEFLICK_BIOMECHANICS_STAGE', flush=True)
        return 0
    except Exception as exc:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        save_json(
            out / 'run.json',
            dict(
                status='INCOMPLETE',
                method_status='PROVISIONAL',
                failure='See failure.txt; never append or reuse stage',
                failure_code=failure_code_from_exception(exc),
            ),
        )
        print('INCOMPLETE_LARGEFLICK_BIOMECHANICS_STAGE_SEE_FAILURE', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
