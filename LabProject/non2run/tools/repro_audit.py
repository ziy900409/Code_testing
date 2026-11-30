"""Read historical inputs; write participant-bearing evidence ONLY under data_root.

This inventory does not import or execute the historical analysis scripts.
Directory identities express provenance, not verified real-world person identity.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parents[3]
TASK_REPEATS = {"SmallFlick": 3, "SmallTrack": 3, "LargeFlick": 3, "GridShot": 1}
CONDITIONS = ("B", "DA", "HS", "I")
SUMMARY_SHEETS = {"arm_motion", "FingerIncludeAngle", "FingerAngle", "MedFreq",
                  "iMVC_cal", "iMVCslope", "emg_table"}
META_COLUMNS = {"subject", "task", "mouse", "trial", "trial_num", "method",
                "filename", "file_name", "data_name", "\u6a94\u540d", "direction",
                "axis", "type", "\u4f4d\u7f6e"}
SOURCE_COLUMNS = ("\u6a94\u540d", "file_name", "filename", "data_name")
ERROR_VALUES = {"#REF!", "#DIV/0!", "#VALUE!", "#N/A", "#NAME?", "#NUM!", "#NULL!"}
TRIAL_RE = re.compile(r"^(?P<alias>[^_]+)_(?P<task>SmallFlick|SmallTrack|LargeFlick|GridShot)_(?P<mouse>[^_]+)_(?P<trial>\d+)(?:_|$)")


def inside(path: Path, parent: Path) -> bool:
    return path.resolve().is_relative_to(parent.resolve())


def validate_destination(data_root: Path, output: Path, repo: Path = REPO) -> None:
    if not data_root.is_dir():
        raise ValueError("Data root must be an existing directory.")
    if inside(data_root, repo) or inside(repo, data_root):
        raise ValueError("Data root and repository must be separate directory trees.")
    if output.resolve() == data_root.resolve() or not inside(output, data_root):
        raise ValueError("Report destination must be a child of data root.")
    if inside(output, repo):
        raise ValueError("Participant-bearing reports cannot be written in the repository.")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stem(value) -> str:
    return PureWindowsPath(str(value)).stem


def parse_trial(value) -> dict:
    match = TRIAL_RE.match(stem(value))
    return {**match.groupdict(), "trial": int(match["trial"])} if match else {}


def issue(code: str, **details) -> dict:
    return {"code": code, **details}


def git_output(*args: str) -> str:
    result = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                            encoding="utf-8", errors="replace", check=False)
    if result.returncode:
        raise RuntimeError("Unable to inspect requested local Git reference.")
    return result.stdout.strip()


def provenance(ref: str) -> dict:
    commit = git_output("rev-parse", "--verify", ref + "^{commit}")
    files = git_output("ls-tree", "-r", "--name-only", commit, "--",
                       "LabProject/non2run", "LabProject/function").splitlines()
    source_files = [p for p in files if p.endswith((".py", ".R", ".sky"))]
    blobs = []
    for path in source_files:
        data = subprocess.check_output(["git", "-C", str(REPO), "show", commit + ":" + path])
        blobs.append({"path": path, "sha256": hashlib.sha256(data).hexdigest()})
    packages = {}
    for name in ("openpyxl", "ezc3d", "numpy", "pandas", "scipy", "matplotlib", "detecta", "pingouin", "xlsxwriter"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"candidate_ref": ref, "candidate_commit": commit,
            "audit_tool_sha256": sha256(Path(__file__)),
            "candidate_commit_time": git_output("show", "-s", "--format=%cI", commit),
            "non2run_last_change": git_output("log", "-1", "--format=%H %cI", commit, "--", "LabProject/non2run"),
            "working_head": git_output("rev-parse", "HEAD"),
            "source_files": blobs, "python": sys.version, "packages": packages,
            "note": "Local refs only; candidate sources were hashed, not executed or copied."}


def discover(data_root: Path, sample_headers: bool) -> tuple[list, list, list, list]:
    identities, inventory, headers, problems = [], [], [], []
    for system, folder in (("Vicon", "1.Vicon"), ("Cortex", "2.Cortex")):
        acquisition = data_root / "1.Motion" / folder
        if not acquisition.is_dir():
            problems.append(issue("missing_acquisition_directory", system=system))
            continue
        for participant in sorted(acquisition.iterdir()):
            if not participant.is_dir() or participant.name.startswith("."):
                continue
            canonical = system + ":" + participant.name
            aliases, sampled = set(), False
            # Cortex VCFiles contains alternate exports: inventory but do not count twice.
            files = sorted(p for p in participant.rglob("*") if p.is_file()
                           and p.suffix.lower() == ".c3d" and not p.name.startswith("."))
            primary = []
            for path in files:
                if not inside(path, data_root):
                    problems.append(issue("input_symlink_outside_data_root", canonical_id=canonical))
                    continue
                trial = parse_trial(path.name)
                is_primary = system == "Vicon" or path.parent == participant
                if is_primary:
                    primary.append(path)
                    if trial:
                        aliases.add(trial["alias"])
                stat = path.stat()
                record = {"canonical_id": canonical, "system": system,
                          "directory_id": participant.name, "path": str(path.relative_to(data_root)),
                          "filename": path.name, "stem": path.stem, "primary_export": is_primary,
                          "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, **trial}
                inventory.append(record)
                if sample_headers and is_primary and trial and not sampled:
                    sampled = True
                    if importlib.util.find_spec("ezc3d") is None:
                        problems.append(issue("header_sampling_dependency_missing", canonical_id=canonical))
                    else:
                        import ezc3d
                        try:
                            c = ezc3d.c3d(str(path))
                            headers.append({"canonical_id": canonical, "path": record["path"],
                                            "point_header": dict(c["header"]["points"]),
                                            "analog_header": dict(c["header"]["analogs"]),
                                            "analog_labels": c["parameters"]["ANALOG"]["LABELS"]["value"]})
                            del c
                        except Exception as exc:
                            problems.append(issue("header_unreadable", canonical_id=canonical,
                                                  path=record["path"], error_type=type(exc).__name__))
            calibration = {}
            for kind in ("tpose_elbow", "tpose_hand"):
                calibration[kind] = [str(p.relative_to(data_root)) for p in primary if kind in p.name.lower()]
                if len(calibration[kind]) != 1:
                    problems.append(issue("calibration_missing_or_multiple", canonical_id=canonical,
                                          kind=kind, count=len(calibration[kind])))
            mvc = data_root / "4.ProcessData" / participant.name / (participant.name + "_all_MVC.xlsx")
            mvc_exists = mvc.is_file() and inside(mvc, data_root)
            if not mvc_exists:
                problems.append(issue("mvc_summary_missing", canonical_id=canonical))
            identities.append({"canonical_id": canonical, "system": system,
                               "directory_id": participant.name, "file_aliases": sorted(aliases),
                               "identity_status": "directory_provenance_only_pending_person_confirmation",
                               "primary_c3d_count": len(primary), "mvc_exists": mvc_exists,
                               "mvc_path": str(mvc.relative_to(data_root)), "calibration": calibration})
    return identities, inventory, headers, problems


class Resolver:
    def __init__(self, inventory: list):
        self.inventory = [r for r in inventory if r["primary_export"]]
        self.by_stem = defaultdict(list)
        for record in self.inventory:
            self.by_stem[record["stem"].casefold()].append(record)

    def resolve(self, value) -> tuple[str | None, str, dict]:
        if value in (None, "", 0):
            return None, "no_source", {}
        normalized = str(value).replace("/", "\\").casefold()
        matches = self.by_stem.get(stem(value).casefold(), [])
        explicit = [r for r in matches if str(PureWindowsPath(r["path"])).casefold() in normalized]
        chosen = explicit or matches
        ids = {r["canonical_id"] for r in chosen}
        if len(ids) == 1:
            return next(iter(ids)), "path" if explicit else "unique_basename", chosen[0]
        return None, "ambiguous_basename" if ids else "source_not_found", {}


def inspect_emg_inventory(data_root: Path, identities: list) -> tuple[list, list]:
    root = data_root / "3.EMG"
    lookup = {r["directory_id"]: r["canonical_id"] for r in identities if r["system"] == "Cortex"}
    records, problems = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".csv" or path.name.startswith("."):
            continue
        if not inside(path, data_root):
            problems.append(issue("input_symlink_outside_data_root"))
            continue
        relative = path.relative_to(root)
        folder = relative.parts[0] if len(relative.parts) > 1 else ""
        stat = path.stat()
        records.append({"canonical_id": lookup.get(folder), "directory_id": folder,
                        "path": str(path.relative_to(data_root)), "filename": path.name,
                        "is_mvc": "MVC" in path.stem.upper(), "bytes": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                        "status": "mapped_directory" if folder in lookup else "unassigned_supplemental_source"})
    unassigned = sorted({r["directory_id"] for r in records if r["canonical_id"] is None})
    for folder in unassigned:
        problems.append(issue("emg_supplemental_directory_unassigned", directory_id=folder))
    return records, problems


def inspect_staging(data_root: Path, identities: list, name: str) -> tuple[list, list, list]:
    from openpyxl import load_workbook
    path = data_root / "1.Motion" / "2.Cortex" / name
    if not path.is_file() or not inside(path, data_root):
        return [], [], [issue("staging_missing", staging_name=name)]
    subjects = {r["directory_id"]: r for r in identities if r["system"] == "Cortex"}
    rows, problems = [], []
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for directory_id, identity in subjects.items():
            if directory_id not in workbook.sheetnames:
                problems.append(issue("staging_sheet_missing", canonical_id=identity["canonical_id"]))
                continue
            iterator = workbook[directory_id].iter_rows(values_only=True)
            header = next(iterator, ())
            required = {"Motion_File_C3D", "EMG_File", "start", "Trial", "Mouse", "Task"}
            if not required.issubset(header):
                problems.append(issue("staging_schema_missing", canonical_id=identity["canonical_id"]))
                continue
            for row_number, values in enumerate(iterator, 2):
                row = dict(zip(header, values))
                motion = row.get("Motion_File_C3D")
                if not motion:
                    continue
                trial = parse_trial(motion)
                motion_path = data_root / "1.Motion" / "2.Cortex" / directory_id / str(motion)
                emg_name = row.get("EMG_File")
                emg_path = data_root / "3.EMG" / directory_id / str(emg_name or "")
                start = row.get("start")
                is_task = bool(trial)
                start_valid = isinstance(start, (int, float)) and not isinstance(start, bool) and math.isfinite(start) and start >= 0 and float(start).is_integer()
                staging_trial = row.get("Trial")
                staging_trial_valid = isinstance(staging_trial, (int, float)) and not isinstance(staging_trial, bool) and math.isfinite(staging_trial) and staging_trial > 0 and float(staging_trial).is_integer()
                record = {"canonical_id": identity["canonical_id"], "staging_row": row_number,
                          "motion_filename": motion, "emg_filename": emg_name,
                          "motion_exists": motion_path.is_file() and inside(motion_path, data_root),
                          "emg_exists": bool(emg_name) and emg_path.is_file() and inside(emg_path, data_root),
                          "start_frame": start, "start_valid": start_valid,
                          "is_task": is_task, **trial,
                          "capture_trial": trial.get("trial"),
                          "staging_trial": staging_trial,
                          "staging_trial_valid": staging_trial_valid,
                          "trial_labels_agree": staging_trial_valid and staging_trial == trial.get("trial")}
                rows.append(record)
                if is_task:
                    for field in ("motion_exists", "emg_exists", "start_valid", "staging_trial_valid"):
                        if not record[field]:
                            problems.append(issue("staging_" + field + "_failed", **record))
                    if row.get("Mouse") != trial.get("mouse") or row.get("Task") != trial.get("task"):
                        problems.append(issue("staging_filename_condition_mismatch", **record))
                    if not record["trial_labels_agree"]:
                        problems.append(issue("staging_capture_trial_label_disagreement", **record))
    finally:
        workbook.close()
    return rows, [{"path": str(path.relative_to(data_root)), "sha256": sha256(path)}], problems


def inspect_mvc(data_root: Path, identities: list) -> tuple[list, list, list]:
    from openpyxl import load_workbook
    summaries, hashes, problems = [], [], []
    for identity in identities:
        if not identity["mvc_exists"]:
            continue
        path = data_root / identity["mvc_path"]
        hashes.append({"path": identity["mvc_path"], "sha256": sha256(path)})
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                iterator = workbook.worksheets[0].iter_rows(values_only=True)
                header = next(iterator, ())
                last = None
                row_count = 0
                for values in iterator:
                    if any(v is not None for v in values):
                        last = values
                        row_count += 1
                # Historical scripts select last row, columns 3 onward.
                denominators = list(last[2:]) if last else []
                invalid = [str(header[i + 2]) for i, value in enumerate(denominators)
                           if not isinstance(value, (int, float)) or isinstance(value, bool)
                           or not math.isfinite(value) or value <= 0]
                label_valid = bool(last) and any("max" in str(v).casefold() for v in last[:2])
                summaries.append({"canonical_id": identity["canonical_id"], "path": identity["mvc_path"],
                                  "data_rows": row_count, "denominator_columns": list(header[2:]),
                                  "denominator_count": len(denominators), "invalid_columns": invalid,
                                  "last_row_has_max_label": label_valid,
                                  "scope": "positivity/schema only; muscle-channel correspondence not verified"})
                if invalid or not denominators or not label_valid:
                    problems.append(issue("mvc_denominator_or_summary_label_invalid", canonical_id=identity["canonical_id"],
                                          invalid_columns=invalid, last_row_has_max_label=label_valid))
            finally:
                workbook.close()
        except Exception as exc:
            problems.append(issue("mvc_unreadable", canonical_id=identity["canonical_id"], error_type=type(exc).__name__))
    return summaries, hashes, problems


def selected_trials(inventory: list, staging: list) -> list:
    selected = []
    for r in inventory:
        if r["system"] == "Vicon" and r["primary_export"] and r.get("task"):
            selected.append(r)
    selected.extend(r for r in staging if r.get("is_task") and r["motion_exists"])
    return selected


def condition_matrix(identities: list, inventory: list, staging: list) -> tuple[list, list]:
    grouped = defaultdict(list)
    for row in selected_trials(inventory, staging):
        grouped[row["canonical_id"], row["task"], row["mouse"]].append(row)
    matrix, problems = [], []
    for identity in identities:
        for task, expected in TASK_REPEATS.items():
            for mouse in CONDITIONS:
                key = identity["canonical_id"], task, mouse
                records = grouped.get(key, [])
                sources = {r.get("path", r.get("motion_filename")) for r in records}
                count = len(sources)
                status = "complete_count" if count == expected else "insufficient_count" if count < expected else "excess_count"
                if len(records) != count:
                    status = "duplicate_selection"
                disagreements = sum(not r["trial_labels_agree"] for r in records if "trial_labels_agree" in r)
                result = {"canonical_id": key[0], "task": task, "mouse": mouse,
                          "expected_repetitions_provisional": expected, "selected_rows": len(records),
                          "distinct_source_files": count, "status": status,
                          "capture_trial_labels": sorted({r["trial"] for r in records}),
                          "staging_trial_labels": sorted({r["staging_trial"] for r in records if r.get("staging_trial_valid")}),
                          "label_disagreements": disagreements,
                          "label_status": "needs_review" if disagreements else "no_disagreement_observed"}
                matrix.append(result)
                if status != "complete_count":
                    problems.append(issue("condition_" + status, **result))
    return matrix, problems


def trial_matrix(identities: list, inventory: list, staging: list) -> tuple[list, list]:
    selected = selected_trials(inventory, staging)
    counts = Counter((r["canonical_id"], r["task"], r["mouse"], r["trial"]) for r in selected)
    matrix, problems = [], []
    for identity in identities:
        for task, repetitions in TASK_REPEATS.items():
            for mouse in CONDITIONS:
                for repeat in range(1, repetitions + 1):
                    key = identity["canonical_id"], task, mouse, repeat
                    count = counts.get(key, 0)
                    row = dict(zip(("canonical_id", "task", "mouse", "trial"), key))
                    row.update(selected_records=count, status="present" if count == 1 else "label_not_observed" if count == 0 else "multiple")
                    matrix.append(row)
                    if count != 1:
                        problems.append(issue("trial_" + row["status"], **row))
    for key, count in counts.items():
        if key[2] not in CONDITIONS or key[3] not in range(1, TASK_REPEATS.get(key[1], 0) + 1):
            problems.append(issue("trial_outside_assumed_design", canonical_id=key[0], task=key[1], mouse=key[2], trial=key[3], count=count))
    return matrix, problems


def numeric_fingerprint(row: dict) -> str | None:
    # Comparable named metrics only: exclude paths, identities and metadata.
    metrics = {}
    for key, value in row.items():
        if key and key not in META_COLUMNS and isinstance(value, (int, float)) and not isinstance(value, bool):
            metrics[key] = format(value, ".15g")
    if not metrics:
        return None
    return hashlib.sha256(json.dumps(metrics, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def inspect_workbooks(data_root: Path, resolver: Resolver, identities: list) -> tuple[list, list, list, list]:
    from openpyxl import load_workbook
    summaries, fingerprints, anomalies, files = [], [], [], []
    all_ids = {r["canonical_id"] for r in identities}
    paths = sorted(p for p in (data_root / "4. Statistics").rglob("*.xlsx")
                   if not p.name.startswith((".", "~$")))
    for number, path in enumerate(paths, 1):
        if not inside(path, data_root):
            anomalies.append(issue("input_symlink_outside_data_root"))
            continue
        relative = str(path.relative_to(data_root))
        files.append({"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size})
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
        except Exception as exc:
            anomalies.append(issue("workbook_unreadable", workbook=relative, error_type=type(exc).__name__))
            continue
        try:
            for sheet in workbook:
                iterator = sheet.iter_rows(values_only=True)
                header = next(iterator, ())
                header = [str(v).strip() if v is not None else "" for v in header]
                source_columns = [key for key in SOURCE_COLUMNS if key in header]
                if not source_columns and "subject" not in header:
                    continue
                ids, emitted_ids, trial_keys = set(), set(), set()
                resolution_counts, qc = Counter(), Counter()
                rows_count = 0
                for row_number, values in enumerate(iterator, 2):
                    if not any(v is not None for v in values):
                        continue
                    rows_count += 1
                    row = dict(zip(header, values))
                    value = next((row[k] for k in source_columns if row.get(k)), None)
                    canonical, resolution, raw = resolver.resolve(value)
                    resolution_counts[resolution] += 1
                    if canonical:
                        ids.add(canonical)
                        if raw.get("task"):
                            trial_keys.add((canonical, raw["task"], raw["mouse"], raw["trial"]))
                    emitted = row.get("subject")
                    if emitted is not None:
                        emitted_ids.add(str(emitted))
                    row_codes = []
                    if ("subject" in row and row["subject"] in (0, "", None)) or ("mouse" in row and row["mouse"] in (0, "", None)):
                        row_codes.append("invalid_identity_or_condition")
                    if value and not canonical:
                        row_codes.append(resolution)
                    for key, cell in row.items():
                        if isinstance(cell, str) and cell in ERROR_VALUES:
                            row_codes.append("excel_error_cell")
                        elif isinstance(cell, (int, float)) and not isinstance(cell, bool):
                            if not math.isfinite(cell):
                                row_codes.append("nonfinite_numeric")
                            elif key not in META_COLUMNS and abs(cell) > 1e12:
                                row_codes.append("extreme_numeric_screen")
                    for code in set(row_codes):
                        qc[code] += 1
                        if sum(qc.values()) <= 50:
                            anomalies.append(issue(code, workbook=relative, sheet=sheet.title, row=row_number,
                                                   source=value, canonical_id=canonical))
                    if sheet.title in SUMMARY_SHEETS:
                        fingerprint = numeric_fingerprint(row)
                        if fingerprint:
                            fingerprints.append({"workbook": relative, "sheet": sheet.title, "row": row_number,
                                                 "canonical_id": canonical, "source": value, "fingerprint": fingerprint})
                summaries.append({"workbook": relative, "sheet": sheet.title, "rows": rows_count,
                                  "canonical_ids": sorted(ids), "canonical_count": len(ids),
                                  "missing_directory_ids": sorted(all_ids - ids),
                                  "emitted_subject_ids": sorted(emitted_ids), "unique_source_trials": len(trial_keys),
                                  "resolution_counts": dict(resolution_counts), "qc_row_counts": dict(qc),
                                  "anomaly_examples_capped_per_sheet": 50,
                                  "coverage_note": "Source-derived only; averaged sheets contain representative filenames, not all contributing trials."})
        finally:
            workbook.close()
        print(f"Workbook inspection: {number}/{len(paths)}", flush=True)
    return summaries, fingerprints, anomalies, files


def merge_candidates(fingerprints: list) -> list:
    grouped = defaultdict(Counter)
    for row in fingerprints:
        grouped[row["workbook"], row["sheet"]][row["fingerprint"]] += 1
    results = []
    for (target, sheet), target_values in grouped.items():
        # Plain All_<task>.xlsx is a candidate consolidation, never an asserted final.
        if not re.fullmatch(r"All_(SmallFlick|SmallTrack|LargeFlick|GridShot)\.xlsx", PureWindowsPath(target).name):
            continue
        for (source, source_sheet), source_values in grouped.items():
            if source == target or source_sheet != sheet or PureWindowsPath(source).parent != PureWindowsPath(target).parent:
                continue
            overlap = sum((target_values & source_values).values())
            if overlap:
                results.append({"target": target, "sheet": sheet, "candidate_source": source,
                                "matching_metric_rows": overlap, "target_metric_rows": sum(target_values.values()),
                                "source_metric_rows": sum(source_values.values()),
                                "interpretation": "15-significant-digit metric equality; evidence of overlap, not proof of a manual merge."})
    return results


def write_csv(path: Path, rows: list) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            encoded = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            # Prevent Excel treating input filenames or identifiers as formulas.
            encoded = {k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v for k, v in encoded.items()}
            writer.writerow(encoded)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New report directory strictly inside data root.")
    parser.add_argument("--expected-participants", type=int, default=12)
    parser.add_argument("--candidate-ref", default="origin/workfeature")
    parser.add_argument("--staging-name", default="ZowieAsymmetry3run_StagingFile_0327.xlsx")
    parser.add_argument("--sample-headers", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Read everything, print aggregate counts, write nothing.")
    args = parser.parse_args(argv)
    data_root = args.data_root.resolve()
    output = args.output or data_root / "6.Reproducibility" / datetime.now(timezone.utc).strftime("audit_%Y%m%dT%H%M%SZ")
    validate_destination(data_root, output)
    if output.exists():
        raise ValueError("Report directory already exists; choose a new destination to preserve prior evidence.")
    if args.expected_participants <= 0 or Path(args.staging_name).name != args.staging_name:
        raise ValueError("Expected count must be positive; staging name must be a filename.")
    code = provenance(args.candidate_ref)
    print("Code provenance recorded; inspecting acquisition directories.", flush=True)
    identities, inventory, headers, problems = discover(data_root, args.sample_headers)
    emg_inventory, emg_issues = inspect_emg_inventory(data_root, identities)
    problems.extend(emg_issues)
    if len(identities) != args.expected_participants:
        problems.append(issue("participant_directory_count_mismatch", expected=args.expected_participants, observed=len(identities)))
    staging, staging_files, staging_issues = inspect_staging(data_root, identities, args.staging_name)
    problems.extend(staging_issues)
    mvc_summaries, mvc_files, mvc_issues = inspect_mvc(data_root, identities)
    problems.extend(mvc_issues)
    print("Acquisition, staging and MVC inspection complete; inspecting workbooks.", flush=True)
    matrix, trial_issues = trial_matrix(identities, inventory, staging)
    problems.extend(trial_issues)
    conditions, condition_issues = condition_matrix(identities, inventory, staging)
    problems.extend(condition_issues)
    summaries, fingerprints, anomalies, workbook_files = inspect_workbooks(data_root, Resolver(inventory), identities)
    problems.extend(anomalies)
    candidates = merge_candidates(fingerprints)
    overview = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "expected_participants": args.expected_participants, "observed_directory_identities": len(identities),
                "raw_c3d_files": len(inventory), "workbooks_checked": len(workbook_files),
                "matrix_status": dict(Counter(r["status"] for r in matrix)),
                "condition_status": dict(Counter(r["status"] for r in conditions)),
                "issue_examples": len(problems), "full_qc_counts_in": "workbook_coverage.csv",
                "header_sampling": "one task per directory" if args.sample_headers else "disabled",
                "status": "inventory_complete_analysis_not_rerun",
                "assumptions": {"task_repeats_provisional": TASK_REPEATS, "mouse_conditions_provisional": CONDITIONS,
                                "identity_basis": "acquisition system + raw directory; person identity not confirmed",
                                "numeric_screen": "abs(metric)>1e12 flags corruption candidates, not a physiological acceptance threshold"}}
    if args.dry_run:
        print(json.dumps(overview, ensure_ascii=True, indent=2))
        return 0
    validate_destination(data_root, output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "INCOMPLETE").write_text("Audit export in progress.\n", encoding="utf-8")
    tables = {"identity_map": identities, "raw_inventory": inventory, "staging_links": staging,
              "emg_inventory": emg_inventory,
              "mvc_summary": mvc_summaries,
              "trial_completeness": matrix, "workbook_coverage": summaries, "row_fingerprints": fingerprints,
              "condition_completeness": conditions,
              "merge_candidates": candidates, "issues": problems}
    for name, rows in tables.items():
        write_csv(output / (name + ".csv"), rows)
    for name, value in {"audit_summary": overview, "code_provenance": code, "sample_headers": headers,
                        "input_hashes": staging_files + mvc_files + workbook_files}.items():
        (output / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report = ["# Reproducibility inventory", "", "Sources were read; historical analysis was not executed.",
              "Directory identity is provenance only. Do not merge on emitted subject aliases.",
              "Task repetitions/conditions are provisional structural assumptions.",
              "No missing values or invalid rows have been replaced or corrected.", "",
              "## Identity and completeness", "", f"Expected: {args.expected_participants}; observed: {len(identities)}.",
              "See identity_map.csv, staging_links.csv, condition_completeness.csv and trial_completeness.csv.",
              "Condition counts and trial labels are separate: absent expected labels do not prove a missing recording.", "",
              "## Existing workbook coverage", "", "| Workbook | Sheet | Rows | Resolved identities | Missing identities |",
              "|---|---|---:|---:|---| "]
    for row in summaries:
        if row["sheet"] == "arm_motion":
            report.append(f"| {row['workbook']} | {row['sheet']} | {row['rows']} | {row['canonical_count']} | {', '.join(row['missing_directory_ids'])} |")
    report.extend(["", "## Interpretation limits", "", "Workbook coverage uses resolvable source filenames, not subject aliases alone.",
                   "Metric fingerprints identify matching content; they do not prove a manual merge or establish chronological provenance.",
                   "SHA-256 hashes cover staging/MVC/statistics workbooks. Raw recordings use size/mtime metadata only.",
                   "Sample headers do not validate all recordings, marker quality or synchronization.",
                   "Anomaly examples are capped per sheet; workbook_coverage.csv contains the uncapped row counts.",
                   "See issues.csv before choosing any workbook as the complete baseline."])
    (output / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    outputs = [{"path": p.name, "sha256": sha256(p)} for p in sorted(output.iterdir()) if p.name != "INCOMPLETE"]
    (output / "output_hashes.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    (output / "INCOMPLETE").unlink()
    print("Audit complete; reports saved inside the requested data root. Source files were not modified.")
    print(json.dumps({k: overview[k] for k in ("expected_participants", "observed_directory_identities", "workbooks_checked", "condition_status", "matrix_status")}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # Never spill participant-bearing exception details to a repository log.
        print("Audit failed (" + type(exc).__name__ + "). No source data were modified; check permissions, paths and dependencies.", file=sys.stderr)
        raise SystemExit(1)
