"""Append-only GridShot 150 s JASA fatigue pipeline runner.

Reads sealed upstream audit inputs under --data-root, computes native-rate EMG JASA
slopes (Vicon C3D and Cortex HPF+CSV), horizontal mouse speed covariates, paired
statistics and fixed sensitivities, generates figures + Traditional Chinese reports,
verifies source invariance, and seals the new output archive.

Console output contains ONLY aggregate counts and stage codes (never subject IDs
or source filenames).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import gc
import json
from pathlib import Path
import shutil
import sys
import traceback
from typing import Any

import numpy as np
import pandas as pd

from cortex_timing import trigger_diagnostics
from emg_cohort import (
    CSV_NAMES,
    FloatC3D,
    MUSCLES,
    PREFIXES,
    TASK_SECONDS,
    segment_indices,
    task_emg_start,
)
from gridshot_jasa_kinematics import compute_speed_slope, read_c3d_mouse_points
from gridshot_jasa_report import generate_report_and_figures
from gridshot_jasa_signal import (
    ALL_MUSCLES,
    PRIMARY_MUSCLES,
    SECONDARY_MUSCLES,
    SPEC_PARAMS,
    fit_jasa_channel,
    verify_float32_division_clock,
)
from gridshot_jasa_stats import (
    CONTRASTS,
    PRIMARY_FAMILY_SIZE,
    run_all_contrasts_and_sensitivities,
)
from hpf_export import decode_hpf
from reproduction_io import (
    UNIT,
    load,
    new_archive,
    provenance,
    seal,
    sha,
    snapshot,
    source,
    verify_archive,
)

MUSCLE_TO_PREFIX = dict(zip(MUSCLES, PREFIXES))
MUSCLE_TO_CSV_NAME = dict(zip(MUSCLES, CSV_NAMES))

EMG_VARIANTS: tuple[tuple[str, bool, float], ...] = (
    ('primary_10s_notched', True, 10.0),
    ('sens_10s_unnotched', False, 10.0),
    ('sens_5s_notched', True, 5.0),
)
KINEMATICS_EPOCH_SECS: tuple[float, ...] = (10.0, 5.0)
SHORT_REST_THRESHOLD_S: float = 60.0

_RECORDING_DATE_FORMATS: tuple[str, ...] = (
    '%Y-%m-%d %H:%M:%S.%f',
    '%Y-%m-%d %H:%M:%S',
    '%Y-%m-%dT%H:%M:%S.%f',
    '%Y-%m-%dT%H:%M:%S',
    '%Y/%m/%d %H:%M:%S.%f',
    '%Y/%m/%d %H:%M:%S',
    '%m/%d/%Y %H:%M:%S.%f',
    '%m/%d/%Y %H:%M:%S',
    '%m/%d/%Y %I:%M:%S %p',
    '%Y/%m/%d %I:%M:%S %p',
    '%d/%m/%Y %H:%M:%S',
)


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
        return fval if np.isfinite(fval) else None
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


def save_csv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g')


class Inputs:
    """Tracks immutable input file snapshots across the entire run."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.rows: dict[str, dict[str, Any]] = {}

    def add(self, rel_name: str, expected_sha: str | None = None) -> Path:
        norm_name = str(rel_name).replace('\\', '/')
        p = source(self.root, norm_name)
        current = snapshot(p)
        if expected_sha and expected_sha != current['sha256']:
            raise ValueError('SOURCE_HASH_DIFFERS')
        if norm_name in self.rows and self.rows[norm_name] != current:
            raise ValueError('SOURCE_CHANGED_WITHIN_RUN')
        self.rows[norm_name] = current
        return p


def prepare_output_archive(data_root: str | Path, output_path: str | Path) -> Path:
    """Validate and create a new, non-existing output archive inside data_root."""
    root = Path(data_root).resolve()
    out = Path(output_path)
    if not out.is_absolute():
        out = (root / out).resolve()
    else:
        out = out.resolve()
    return new_archive(root, out)


def require_vicon_confirmation(trials: list[dict[str, Any]], confirmed: bool) -> None:
    """Enforce explicit researcher confirmation for Vicon channel-number variants."""
    if any(t.get('system') == 'Vicon' for t in trials) and not confirmed:
        raise ValueError('CONFIRM_VICON_NUMBERING_VARIANTS_REQUIRED')


def selected_vicon_channel(c3d: FloatC3D, prefix: str) -> int:
    """Resolve a unique Vicon analog EMG channel by named muscle prefix."""
    found = [i for i, name in enumerate(c3d.labels) if name.startswith(prefix) and 'EMG' in name]
    if len(found) != 1:
        raise ValueError('MISSING_OR_AMBIGUOUS_NAMED_CHANNEL')
    return found[0]


def parse_recording_date(text: str | None) -> datetime | None:
    """Parse HPF HeaderInfoV1 RecordingDate string into a datetime object."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    # Strip trailing timezone designator if present for consistent naive local comparison.
    s_clean = s[:-1] if s.endswith('Z') else s
    try:
        dt = datetime.fromisoformat(s_clean)
        return dt.replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in _RECORDING_DATE_FORMATS:
        try:
            return datetime.strptime(s_clean, fmt)
        except ValueError:
            continue
    return None


def compute_cortex_order_metadata(
    recordings: list[dict[str, Any]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute chronological condition order, rest intervals, and retake flags for Cortex subjects.

    Each entry in `recordings` describes one GridShot recording (selected or extra sibling)
    with keys:
      - subject: str
      - condition: str (empty string allowed for unselected sibling retakes)
      - trial: str (empty string allowed for unselected sibling retakes)
      - is_selected: bool
      - recording_date_raw: str | None
      - duration_s: float | None
      - file_relpath: str

    Returns:
      (selected_meta_df, full_inventory_rows)
      `selected_meta_df` contains strictly one row per selected (subject, condition),
      compatible with `gridshot_jasa_stats.run_all_contrasts_and_sensitivities`.
    """
    selected_cols = [
        'subject', 'system', 'trial', 'condition', 'recording_date_raw',
        'recording_datetime_iso', 'duration_s', 'recording_order_index',
        'condition_order_index', 'rest_before_s', 'rest_basis',
        'short_rest_flag', 'has_extra_retake_subject', 'n_gridshot_files_in_dir',
        'order_status', 'file_relpath',
    ]
    if not recordings:
        return pd.DataFrame(columns=selected_cols), []

    by_subject: dict[str, list[dict[str, Any]]] = {}
    for rec in recordings:
        by_subject.setdefault(str(rec['subject']), []).append(dict(rec))

    selected_rows: list[dict[str, Any]] = []
    inventory_rows: list[dict[str, Any]] = []

    for subj in sorted(by_subject):
        items = by_subject[subj]
        n_files = len(items)
        has_extra = any(not bool(r.get('is_selected', False)) for r in items)

        parsed_items = []
        for idx, r in enumerate(items):
            raw_date = r.get('recording_date_raw')
            dt = parse_recording_date(raw_date)
            dur = r.get('duration_s')
            try:
                dur_f = float(dur) if dur is not None else float('nan')
            except (TypeError, ValueError):
                dur_f = float('nan')
            if not np.isfinite(dur_f) or dur_f <= 0.0:
                dur_f = float('nan')
            parsed_items.append(dict(
                subject=subj,
                system='Cortex',
                trial=str(r.get('trial') or ''),
                condition=str(r.get('condition') or ''),
                is_selected=bool(r.get('is_selected', False)),
                recording_date_raw='' if raw_date is None else str(raw_date),
                parsed_dt=dt,
                duration_s=dur_f,
                file_relpath=str(r.get('file_relpath') or ''),
                _orig_idx=idx,
            ))

        dated = [x for x in parsed_items if x['parsed_dt'] is not None]
        undated = [x for x in parsed_items if x['parsed_dt'] is None]
        dated.sort(key=lambda x: (x['parsed_dt'], x['file_relpath'], x['_orig_idx']))

        cond_rank = 0
        for rec_rank, item in enumerate(dated, start=1):
            if rec_rank == 1:
                rest_before_s = float('nan')
                rest_basis = 'first_recording'
            else:
                prev = dated[rec_rank - 2]
                delta_s = (item['parsed_dt'] - prev['parsed_dt']).total_seconds()
                if np.isfinite(prev['duration_s']):
                    rest_before_s = float(delta_s - prev['duration_s'])
                    rest_basis = 'end_to_start'
                else:
                    rest_before_s = float(delta_s)
                    rest_basis = 'start_to_start'

            short_rest = bool(np.isfinite(rest_before_s) and rest_before_s < SHORT_REST_THRESHOLD_S)
            if item['is_selected']:
                cond_rank += 1
                c_order: int | float = cond_rank
            else:
                c_order = float('nan')

            out_row = {
                'subject': item['subject'],
                'system': 'Cortex',
                'trial': item['trial'],
                'condition': item['condition'],
                'is_selected': item['is_selected'],
                'recording_date_raw': item['recording_date_raw'],
                'recording_datetime_iso': item['parsed_dt'].isoformat(sep=' '),
                'duration_s': item['duration_s'],
                'recording_order_index': rec_rank,
                'condition_order_index': c_order,
                'rest_before_s': rest_before_s,
                'rest_basis': rest_basis,
                'short_rest_flag': short_rest,
                'has_extra_retake_subject': has_extra,
                'n_gridshot_files_in_dir': n_files,
                'order_status': 'HPF_RECORDING_DATE',
                'file_relpath': item['file_relpath'],
            }
            inventory_rows.append(out_row)
            if item['is_selected']:
                selected_rows.append({k: out_row[k] for k in selected_cols})

        for item in undated:
            out_row = {
                'subject': item['subject'],
                'system': 'Cortex',
                'trial': item['trial'],
                'condition': item['condition'],
                'is_selected': item['is_selected'],
                'recording_date_raw': item['recording_date_raw'],
                'recording_datetime_iso': '',
                'duration_s': item['duration_s'],
                'recording_order_index': float('nan'),
                'condition_order_index': float('nan'),
                'rest_before_s': float('nan'),
                'rest_basis': 'unavailable',
                'short_rest_flag': False,
                'has_extra_retake_subject': has_extra,
                'n_gridshot_files_in_dir': n_files,
                'order_status': 'ORDER_UNVERIFIED',
                'file_relpath': item['file_relpath'],
            }
            inventory_rows.append(out_row)
            if item['is_selected']:
                selected_rows.append({k: out_row[k] for k in selected_cols})

    selected_df = pd.DataFrame(selected_rows, columns=selected_cols)
    if not selected_df.empty and selected_df.duplicated(subset=['subject', 'condition']).any():
        raise ValueError('DUPLICATE_SELECTED_CORTEX_SUBJECT_CONDITION')
    return selected_df, inventory_rows


def _hpf_duration_seconds(info: dict[str, Any], arrays: dict[str, np.ndarray]) -> float:
    durations = []
    for ch in info.get('channels', []):
        name = ch.get('Name', '')
        arr = arrays.get(name)
        try:
            fs = float(ch.get('PerChannelSampleRate', 'nan'))
        except (TypeError, ValueError):
            continue
        if arr is not None and np.isfinite(fs) and fs > 0:
            durations.append(float(len(arr)) / fs)
    return float(max(durations)) if durations else float('nan')


def _read_cortex_csv_and_hpf(csv_path: Path, inp: Inputs) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    frame = pd.read_csv(csv_path)
    hpf_path = csv_path.with_suffix('.hpf')
    if not hpf_path.is_file():
        raise ValueError('MISSING_SIBLING_HPF')
    inp.add(hpf_path.relative_to(inp.root).as_posix())
    hpf_info, hpf_arrays = decode_hpf(hpf_path.read_bytes())
    native_by_name = {r['Name']: r for r in hpf_info['channels']}
    cols = list(frame.columns)

    streams: dict[str, dict[str, Any]] = {}
    for csv_name in CSV_NAMES:
        if csv_name not in frame or cols.count(csv_name) != 1:
            continue
        idx = cols.index(csv_name)
        if idx < 1 or not str(cols[idx - 1]).startswith('X[s]'):
            continue
        ts_csv = frame.iloc[:, idx - 1].to_numpy(dtype=float)
        x_csv = frame[csv_name].to_numpy(dtype=float)
        meta = native_by_name.get(csv_name, {})
        arr = hpf_arrays.get(csv_name)
        equal = bool(
            arr is not None
            and len(arr) <= len(x_csv)
            and np.isfinite(x_csv[:len(arr)]).all()
            and np.allclose(arr, x_csv[:len(arr)], rtol=6e-7, atol=1e-12)
        )
        unit = meta.get('Unit') if equal else 'unknown'
        streams[csv_name] = dict(
            ts_csv=ts_csv,
            x_csv=x_csv,
            native_array=arr,
            native_meta=meta,
            unit=unit or 'unknown',
            native_values_csv_precision_equal=equal,
            timestamp_column=str(cols[idx - 1]),
        )

    header = hpf_info.get('header', {})
    hpf_meta = dict(
        recording_date_raw=header.get('RecordingDate', ''),
        duration_s=_hpf_duration_seconds(hpf_info, hpf_arrays),
        hpf_relpath=hpf_path.relative_to(inp.root).as_posix(),
    )
    return streams, hpf_meta


def _scan_extra_cortex_gridshot_files(
    cortex_subject_dirs: dict[str, Path],
    selected_csv_relpaths: set[str],
    inp: Inputs,
) -> list[dict[str, Any]]:
    extra_records: list[dict[str, Any]] = []
    for subj in sorted(cortex_subject_dirs):
        subj_dir = cortex_subject_dirs[subj]
        if not subj_dir.is_dir():
            continue
        candidates = sorted(
            p for p in subj_dir.iterdir()
            if p.is_file() and p.suffix.lower() == '.csv' and 'gridshot' in p.name.lower()
        )
        for csv_p in candidates:
            rel = csv_p.relative_to(inp.root).as_posix()
            if rel in selected_csv_relpaths:
                continue
            inp.add(rel)
            hpf_p = csv_p.with_suffix('.hpf')
            rec_date = ''
            dur_s = float('nan')
            if hpf_p.is_file():
                hpf_rel = hpf_p.relative_to(inp.root).as_posix()
                inp.add(hpf_rel)
                try:
                    info, arrays = decode_hpf(hpf_p.read_bytes())
                    rec_date = str(info.get('header', {}).get('RecordingDate', ''))
                    dur_s = _hpf_duration_seconds(info, arrays)
                except Exception:
                    rec_date = ''
                    dur_s = float('nan')
            extra_records.append(dict(
                subject=subj,
                condition='',
                trial='',
                is_selected=False,
                recording_date_raw=rec_date,
                duration_s=dur_s,
                file_relpath=rel,
            ))
    return extra_records


def _build_channel_row(
    base: dict[str, Any],
    muscle: str,
    variant: str,
    res: dict[str, Any],
    extra: dict[str, Any],
) -> dict[str, Any]:
    row = dict(base)
    row['muscle'] = muscle
    row['muscle_tier'] = 'primary' if muscle in PRIMARY_MUSCLES else 'secondary'
    row['variant'] = variant
    row.update(extra)
    for k, v in res.items():
        if k == 'epochs':
            continue
        row[k] = v
    # Preserve canonical aliases from SPEC contract alongside native signal keys.
    row['fs_hz'] = res.get('fs', extra.get('rate_hz'))
    row['valid_epochs'] = res.get('n_valid_epochs', 0)
    row['total_epochs'] = res.get('n_epochs', 0)
    row['first_30s_valid_epochs'] = res.get('n_start_valid_epochs', 0)
    row['last_30s_valid_epochs'] = res.get('n_end_valid_epochs', 0)
    return row


def _build_rejected_channel_row(
    base: dict[str, Any],
    muscle: str,
    variant: str,
    apply_notch: bool,
    epoch_sec: float,
    reason: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    row = dict(base)
    row.update(
        muscle=muscle,
        muscle_tier='primary' if muscle in PRIMARY_MUSCLES else 'secondary',
        variant=variant,
        status='REJECTED',
        reason=str(reason),
        apply_notch=bool(apply_notch),
        epoch_sec=float(epoch_sec),
        low_snr_flag=False,
        valid_epochs=0,
        total_epochs=int(round(150.0 / epoch_sec)),
        first_30s_valid_epochs=0,
        last_30s_valid_epochs=0,
        slope_rms_pct_min=np.nan,
        slope_mdf_pct_min=np.nan,
        slope_mnf_pct_min=np.nan,
        jasa_quadrant=None,
        jasa_fatigue_index=np.nan,
    )
    row.update(extra)
    return row


def run(
    root: Path,
    out: Path,
    audit_path: Path,
    confirm_vicon_numbering_variants: bool,
) -> dict[str, Any]:
    started_at = datetime.now().astimezone().isoformat()
    inp = Inputs(root)

    # 1. Verify upstream audit archive seal
    verify_archive(audit_path)
    audit_rel = audit_path.relative_to(root).as_posix()
    audit_seal = sha(audit_path / 'FINAL_HASHES.json')
    archive_refs = [dict(path=audit_rel, seal=audit_seal)]

    raw_trials_all = load(inp.add((audit_path / 'raw_trial_sources.json').relative_to(root).as_posix()))
    for aux_name in ('subjects.csv', 'subject_tasks.csv', 'run.json'):
        aux_p = audit_path / aux_name
        if aux_p.is_file():
            inp.add(aux_p.relative_to(root).as_posix())

    gridshot_trials = [j for j in raw_trials_all if j.get('task') == 'GridShot']
    if not gridshot_trials:
        raise ValueError('NO_GRIDSHOT_TRIALS_IN_AUDIT')

    require_vicon_confirmation(gridshot_trials, confirm_vicon_numbering_variants)

    print(f'GRIDSHOT_TRIALS_TOTAL {len(gridshot_trials)}', flush=True)

    run_params = dict(
        SPEC_PARAMS,
        primary_muscles=list(PRIMARY_MUSCLES),
        secondary_muscles=list(SECONDARY_MUSCLES),
        contrasts=[f'{b}-{c}' for b, c in CONTRASTS],
        primary_family_size=PRIMARY_FAMILY_SIZE,
        emg_variants=[dict(name=v, apply_notch=n, epoch_sec=e) for v, n, e in EMG_VARIANTS],
        kinematics_epoch_secs=list(KINEMATICS_EPOCH_SECS),
        short_rest_threshold_s=SHORT_REST_THRESHOLD_S,
        confirm_vicon_numbering_variants=bool(confirm_vicon_numbering_variants),
        audit_stage=audit_rel,
    )
    save_json(out / 'parameters.json', run_params)
    save_json(out / 'code_version.json', provenance())
    save_json(out / 'archive_inputs.json', archive_refs)

    # Copy code/spec provenance into archive (read-only mirror)
    for rel_unit in (
        'tools/gridshot_jasa_signal.py',
        'tools/gridshot_jasa_kinematics.py',
        'tools/gridshot_jasa_stats.py',
        'tools/gridshot_jasa_report.py',
        'tools/gridshot_jasa_run.py',
        'verification/gridshot_jasa_fatigue/SPEC.md',
    ):
        src_p = UNIT / rel_unit
        if src_p.is_file():
            shutil.copyfile(src_p, out / src_p.name)

    channel_rows: list[dict[str, Any]] = []
    epoch_rows: list[dict[str, Any]] = []
    kinematics_rows: list[dict[str, Any]] = []
    cortex_recording_entries: list[dict[str, Any]] = []
    cortex_subject_dirs: dict[str, Path] = {}
    selected_cortex_csvs: set[str] = set()
    trial_failures: list[dict[str, Any]] = []

    seconds = float(TASK_SECONDS['GridShot'])

    for idx_trial, j in enumerate(gridshot_trials, start=1):
        base = {
            k: j.get(k)
            for k in (
                'trial', 'subject', 'score_subject', 'system', 'task',
                'condition', 'capture_trial', 'staging_trial', 'start_1based',
            )
        }
        system = str(j['system'])
        sync_status = 'task_origin_provisional' if system == 'Vicon' else 'trigger_mapping_provisional'
        order_status_trial = 'ORDER_UNVERIFIED' if system == 'Vicon' else 'HPF_RECORDING_DATE_PENDING'

        c_motion: FloatC3D | None = None
        c_emg: FloatC3D | None = None

        try:
            mp = inp.add(j['motion']['path'], j['motion']['sha256'])
            ep = inp.add(j['emg']['path'], j['emg']['sha256'])

            # --- Kinematics (independent; failure does not block EMG) ---
            try:
                pts = read_c3d_mouse_points(mp, system)
                start_1based = int(j['start_1based']) if j.get('start_1based') is not None else 1
                for k_ep_sec in KINEMATICS_EPOCH_SECS:
                    kres = compute_speed_slope(
                        pts['points'],
                        pts['residuals'],
                        pts['fs'],
                        start_1based,
                        pts['length_to_mm'],
                        seconds=int(round(seconds)),
                        epoch_sec=k_ep_sec,
                    )
                    krow = dict(base)
                    krow.update(
                        motion_path=j['motion']['path'],
                        motion_sha256=j['motion']['sha256'],
                        point_unit=pts.get('unit'),
                        length_to_mm=pts.get('length_to_mm'),
                    )
                    for k, v in kres.items():
                        if k != 'epochs':
                            krow[k] = v
                    kinematics_rows.append(krow)
                    for ep_dict in kres.get('epochs', []):
                        erow = dict(base)
                        erow.update(
                            record_type='kinematics_speed',
                            variant=f'kinematics_{int(round(k_ep_sec))}s',
                            muscle='__MOUSE_SPEED__',
                            epoch_sec=float(k_ep_sec),
                            **ep_dict,
                        )
                        epoch_rows.append(erow)
            except Exception as k_exc:
                for k_ep_sec in KINEMATICS_EPOCH_SECS:
                    krow = dict(base)
                    krow.update(
                        motion_path=j['motion']['path'],
                        motion_sha256=j['motion']['sha256'],
                        status='KINEMATICS_UNAVAILABLE',
                        reason=str(k_exc),
                        epoch_sec=float(k_ep_sec),
                        valid_epochs=0,
                        total_epochs=int(round(seconds / k_ep_sec)),
                        slope_speed_pct_min=np.nan,
                    )
                    kinematics_rows.append(krow)

            # --- EMG ---
            trigger_same_onset: bool | None = None
            trigger_status: str | None = None
            streams: dict[str, dict[str, Any]] | None = None

            if system == 'Vicon':
                c_emg = FloatC3D(ep)
                emg_start_s = 0.0
            elif system == 'Cortex':
                if j.get('stage_emg_filename_matches_manifest') is not True:
                    raise ValueError('STAGING_EMG_MISMATCH')
                c_motion = FloatC3D(mp)
                trig_indices = [i for i, lbl in enumerate(c_motion.labels) if lbl.lower() == 'trigger1']
                if len(trig_indices) != 1:
                    raise ValueError('TRIGGER_CHANNEL_AMBIGUOUS')
                trigger = trigger_diagnostics(c_motion.channel(trig_indices[0]), c_motion.fa)
                trigger_status = str(trigger.get('status'))
                trigger_same_onset = bool(trigger.get('sensitivity_same_onset'))
                ti = trigger.get('selected_index')
                if ti is None:
                    raise ValueError('UNRESOLVED_TRIGGER_' + trigger_status)
                emg_start_s = task_emg_start(j['start_1based'], c_motion.fm, ti, c_motion.fa)
                streams, hpf_meta = _read_cortex_csv_and_hpf(ep, inp)
                order_status_trial = 'HPF_RECORDING_DATE' if parse_recording_date(hpf_meta['recording_date_raw']) else 'ORDER_UNVERIFIED'

                ep_rel = ep.relative_to(inp.root).as_posix()
                selected_cortex_csvs.add(ep_rel)
                cortex_subject_dirs[str(j['subject'])] = ep.parent
                cortex_recording_entries.append(dict(
                    subject=str(j['subject']),
                    condition=str(j['condition']),
                    trial=str(j['trial']),
                    is_selected=True,
                    recording_date_raw=hpf_meta['recording_date_raw'],
                    duration_s=hpf_meta['duration_s'],
                    file_relpath=ep_rel,
                ))
            else:
                raise ValueError(f'UNSUPPORTED_SYSTEM: {system}')

            for muscle in ALL_MUSCLES:
                extra_meta: dict[str, Any] = dict(
                    source_path=j['emg']['path'],
                    source_sha256=j['emg']['sha256'],
                    synchronization_status=sync_status,
                    order_status=order_status_trial,
                    emg_start_seconds=float(emg_start_s),
                    trigger_status=trigger_status,
                    trigger_sensitivity_same_onset=trigger_same_onset,
                )
                try:
                    if system == 'Vicon':
                        assert c_emg is not None
                        prefix = MUSCLE_TO_PREFIX[muscle]
                        ch_idx = selected_vicon_channel(c_emg, prefix)
                        full = c_emg.channel(ch_idx)
                        fs = float(c_emg.fa)
                        unit = str(c_emg.units[ch_idx])
                        lo, hi = segment_indices(fs, len(full), emg_start_s, seconds)
                        x_seg = np.asarray(full[lo:hi], dtype=float)
                        blank_mask = None
                        extra_meta.update(
                            raw_channel=str(c_emg.labels[ch_idx]),
                            rate_hz=fs,
                            raw_start=int(lo),
                            raw_stop=int(hi),
                            native_values_csv_precision_equal=None,
                            clock_max_abs_err_s=0.0,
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
                        unit = str(st['unit'])
                        clock_info = verify_float32_division_clock(st['ts_csv'], fs, tol_s=SPEC_PARAMS['f32_tol_s'])
                        arr = st['native_array']
                        lo, hi = segment_indices(fs, len(arr), emg_start_s, seconds)
                        if hi > len(st['ts_csv']):
                            raise ValueError('NOMINAL_SLICE_EXCEEDS_CSV_ROWS')
                        x_seg = np.asarray(arr[lo:hi], dtype=float)
                        blank_mask = ~np.isfinite(st['ts_csv'][lo:hi])
                        extra_meta.update(
                            raw_channel=csv_name,
                            rate_hz=fs,
                            raw_start=int(lo),
                            raw_stop=int(hi),
                            native_values_csv_precision_equal=True,
                            clock_max_abs_err_s=float(clock_info['max_abs_err_s']),
                            blank_ts_in_window=int(np.sum(blank_mask)),
                        )

                    for variant_name, apply_notch, ep_sec in EMG_VARIANTS:
                        res = fit_jasa_channel(
                            x_seg,
                            fs=fs,
                            system=system,
                            blank_ts_mask=blank_mask,
                            apply_notch=apply_notch,
                            epoch_sec=ep_sec,
                            unit=unit,
                            total_sec=seconds,
                        )
                        channel_rows.append(_build_channel_row(base, muscle, variant_name, res, extra_meta))
                        for ep_dict in res.get('epochs', []):
                            erow = dict(base)
                            erow.update(
                                record_type='emg',
                                variant=variant_name,
                                muscle=muscle,
                                muscle_tier='primary' if muscle in PRIMARY_MUSCLES else 'secondary',
                                epoch_sec=float(ep_sec),
                                apply_notch=bool(apply_notch),
                                **ep_dict,
                            )
                            epoch_rows.append(erow)
                except Exception as ch_exc:
                    for variant_name, apply_notch, ep_sec in EMG_VARIANTS:
                        channel_rows.append(
                            _build_rejected_channel_row(
                                base, muscle, variant_name, apply_notch, ep_sec, str(ch_exc), extra_meta
                            )
                        )
        except Exception as tr_exc:
            trial_failures.append(dict(trial_index=idx_trial, system=system, reason=str(tr_exc)))
            for muscle in ALL_MUSCLES:
                for variant_name, apply_notch, ep_sec in EMG_VARIANTS:
                    channel_rows.append(
                        _build_rejected_channel_row(
                            base,
                            muscle,
                            variant_name,
                            apply_notch,
                            ep_sec,
                            str(tr_exc),
                            dict(
                                source_path=j['emg']['path'],
                                source_sha256=j['emg']['sha256'],
                                synchronization_status='unresolved',
                                order_status=order_status_trial,
                            ),
                        )
                    )
        finally:
            if c_motion is not None:
                c_motion.close()
            if c_emg is not None:
                c_emg.close()

        if idx_trial % 12 == 0 or idx_trial == len(gridshot_trials):
            print(f'TRIAL_PROGRESS {idx_trial}/{len(gridshot_trials)}', flush=True)
            gc.collect()

    # 2. Scan sibling Cortex *GridShot*.csv files and compute order/rest metadata
    extra_cortex = _scan_extra_cortex_gridshot_files(cortex_subject_dirs, selected_cortex_csvs, inp)
    cortex_meta_df, cortex_inventory = compute_cortex_order_metadata(cortex_recording_entries + extra_cortex)
    save_json(out / 'cortex_gridshot_inventory.json', cortex_inventory)

    channel_df = pd.DataFrame(channel_rows)
    epoch_df = pd.DataFrame(epoch_rows)
    kinematics_df = pd.DataFrame(kinematics_rows)

    print('COMPUTING_STATS_AND_SENSITIVITIES', flush=True)
    stats_bundle = run_all_contrasts_and_sensitivities(
        channel_df,
        kinematics_df=kinematics_df if not kinematics_df.empty else None,
        cortex_meta_df=cortex_meta_df if not cortex_meta_df.empty else None,
    )

    # 3. Save all tabular outputs
    save_csv(out / 'channel_results.csv', channel_df)
    save_csv(out / 'epoch_timeseries.csv', epoch_df)
    save_csv(out / 'kinematics_results.csv', kinematics_df)
    save_csv(out / 'cortex_order_meta.csv', cortex_meta_df)

    for key in (
        'primary_f1_mdf',
        'primary_f2_rms',
        'secondary_proximal',
        'secondary_metrics',
        'jasa_quadrant_counts',
        'speed_contrasts',
        'sensitivities',
        'cortex_order_summary',
    ):
        df_item = stats_bundle.get(key)
        if not isinstance(df_item, pd.DataFrame):
            df_item = pd.DataFrame(df_item or [])
        save_csv(out / f'{key}.csv', df_item)

    # 4. Generate figures and reports
    print('GENERATING_FIGURES_AND_REPORTS', flush=True)
    completed_at = datetime.now().astimezone().isoformat()
    run_meta = dict(
        started_at=started_at,
        completed_at=completed_at,
        analysis_date=completed_at[:10],
        method_status='PROVISIONAL',
    )
    report_manifest = generate_report_and_figures(
        out_dir=out,
        channel_df=channel_df,
        epoch_df=epoch_df,
        kinematics_df=kinematics_df,
        stats_bundle=stats_bundle,
        cortex_meta_df=cortex_meta_df,
        run_meta=run_meta,
    )

    # 5. Verify input invariance & upstream archive seal
    save_json(out / 'inputs_before.json', inp.rows)
    inputs_after = {name: snapshot(source(root, name)) for name in inp.rows}
    save_json(out / 'inputs_after.json', inputs_after)
    if inp.rows != inputs_after:
        raise ValueError('INPUT_CHANGED')
    verify_archive(audit_path, audit_seal)

    primary_ch = channel_df[channel_df['variant'] == 'primary_10s_notched'] if not channel_df.empty else pd.DataFrame()
    valid_primary = int((primary_ch['status'] == 'VALID').sum()) if not primary_ch.empty else 0
    low_snr_primary = int(primary_ch['low_snr_flag'].eq(True).sum()) if (
        not primary_ch.empty and 'low_snr_flag' in primary_ch.columns
    ) else 0
    kin_10s = kinematics_df[np.isclose(pd.to_numeric(kinematics_df['epoch_sec'], errors='coerce'), 10.0)] if (
        not kinematics_df.empty and 'epoch_sec' in kinematics_df.columns
    ) else pd.DataFrame()
    valid_kin_10s = int((kin_10s['status'] == 'VALID').sum()) if not kin_10s.empty else 0

    run_summary = dict(
        status='GRIDSHOT_JASA_EXPLORATORY_COMPLETE',
        method_status='PROVISIONAL',
        started_at=started_at,
        completed_at=completed_at,
        source_invariance=True,
        upstream_archive_invariance=True,
        confirm_vicon_numbering_variants=bool(confirm_vicon_numbering_variants),
        trials_total=len(gridshot_trials),
        trial_failures_count=len(trial_failures),
        channel_records_total=len(channel_df),
        primary_channel_records=len(primary_ch),
        primary_valid_channels=valid_primary,
        primary_low_snr_channels=low_snr_primary,
        primary_status_counts=dict(Counter(primary_ch['status'].astype(str))) if not primary_ch.empty else {},
        primary_reason_counts=dict(Counter(primary_ch['reason'].dropna().astype(str))) if (
            not primary_ch.empty and 'reason' in primary_ch.columns
        ) else {},
        kinematics_10s_valid_trials=valid_kin_10s,
        kinematics_10s_total_trials=len(kin_10s),
        cortex_order_rows=len(cortex_meta_df),
        cortex_extra_gridshot_files=len(extra_cortex),
        figures_generated=len(report_manifest['figures']),
        report_files=['REPORT.md', 'REPORT.html'],
    )
    save_json(out / 'run.json', run_summary)
    return run_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, help='Study data root directory')
    parser.add_argument('--output', required=True, help='New non-existing output directory inside --data-root')
    parser.add_argument(
        '--audit',
        default='6.Reproducibility/emg_source_completeness_20261203_02',
        help='Relative path to sealed upstream audit archive under --data-root',
    )
    parser.add_argument(
        '--confirm-vicon-numbering-variants',
        action='store_true',
        help='Explicit confirmation mirroring emg_condition_activity Vicon channel resolution',
    )
    args = parser.parse_args(argv)

    root = Path(args.data_root).resolve()
    out = prepare_output_archive(root, Path(args.output))
    try:
        audit_path = source(root, args.audit)
        run(root, out, audit_path, confirm_vicon_numbering_variants=bool(args.confirm_vicon_numbering_variants))
        seal(out)
        print('SEALED_GRIDSHOT_JASA_STAGE', flush=True)
        return 0
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        save_json(out / 'run.json', dict(status='INCOMPLETE', failure='See failure.txt; never append or reuse stage'))
        print('INCOMPLETE_GRIDSHOT_JASA_STAGE_SEE_FAILURE', flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
