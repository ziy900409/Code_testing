"""Read-only archive inspection and separately versioned navigation (stdlib only).

No scientific modules are imported. Research policy and observations live at the
explicit archive root; this module contains no project-specific stage selection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
from datetime import datetime, timezone
from urllib.parse import quote, unquote
import uuid


HEX = re.compile(r"[0-9a-fA-F]{64}\Z")
MARKERS = {"FINAL_HASHES.json", "output_hashes.json", "run.json", "INCOMPLETE"}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate JSON key")
            obj[key] = value
        return obj
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def safe(root, relative):
    """Reject traversal, Windows drives/ADS, symlinks and junctions on any host."""
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        raise ValueError("invalid relative path")
    value = relative.replace("\\", "/")
    p = PurePosixPath(value)
    if (p.is_absolute() or PureWindowsPath(value).drive or ":" in value
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError("unsafe relative path")
    root = root.resolve()
    current = root
    for part in p.parts:
        current = current / part
        if current.is_symlink() or getattr(current, "is_junction", lambda: False)():
            raise ValueError("linked path")
    if not current.resolve().is_relative_to(root):
        raise ValueError("escaped root")
    return current


def walk(root):
    """Do not descend through links, even links staying inside the archive."""
    for base, directories, files in os.walk(root, followlinks=False):
        directories.sort()
        for name in directories:
            safe(root, (Path(base) / name).relative_to(root).as_posix())
        if Path(base) == root:
            directories[:] = [d for d in directories if d != "navigation"]
        for name in sorted(files):
            path = Path(base) / name
            relative = path.relative_to(root).as_posix()
            if relative == "README.md":
                continue
            safe(root, relative)
            yield path


def inventory(root):
    root = root.resolve()
    return {p.relative_to(root).as_posix(): {"sha256": digest(p), "size": p.stat().st_size}
            for p in walk(root)}


def difference(before, after):
    return {"added": sorted(after.keys() - before.keys()),
            "removed": sorted(before.keys() - after.keys()),
            "changed": sorted(k for k in before.keys() & after.keys() if before[k] != after[k]),
            "unchanged": before == after, "checked_at": now(),
            "scope": "all archive files except root README.md and navigation/**; SHA-256 + size"}


def manifest_rows(value):
    """Two historical encodings; preserve unknown formats instead of guessing."""
    if isinstance(value, dict) and value and all(isinstance(v, str) and HEX.fullmatch(v) for v in value.values()):
        return "path_sha256_map", list(value.items())
    if isinstance(value, list) and value and all(isinstance(v, dict) and
            isinstance(v.get("path"), str) and isinstance(v.get("sha256"), str) and
            HEX.fullmatch(v["sha256"]) for v in value):
        return "path_sha256_records", [(v["path"], v["sha256"]) for v in value]
    return "UNKNOWN", []


def inspect_manifest(root, path, files):
    root, path = root.resolve(), path.resolve()
    result = {"path": path.relative_to(root).as_posix(), "sha256": digest(path),
              "format": "UNKNOWN", "checked_at": now(), "result": "UNKNOWN",
              "scope": "listed files relative to manifest directory only; unlisted files not certified",
              "checked_files": 0, "issues": []}
    try:
        fmt, rows = manifest_rows(load_json(path))
        result["format"] = fmt
        seen = set()
        for relative, expected in rows:
            target = safe(path.parent, relative)
            key = target.relative_to(root).as_posix()
            canonical = key.casefold()
            if canonical in seen:
                result["issues"].append({"code": "DUPLICATE_MANIFEST_ENTRY", "path": key})
            seen.add(canonical)
            actual = files.get(key)
            if actual is None:
                result["issues"].append({"code": "MISSING_MANIFEST_TARGET", "path": key})
            elif actual["sha256"].lower() != expected.lower():
                result["issues"].append({"code": "HASH_MISMATCH", "path": key})
            result["checked_files"] += 1
        if fmt != "UNKNOWN":
            result["result"] = "FAIL" if result["issues"] else "PASS_LISTED_FILES"
    except Exception as exc:
        result["result"] = "FAIL"
        result["issues"].append({"code": "UNREADABLE_OR_UNSAFE_MANIFEST", "error_type": type(exc).__name__})
    return result


def discover(root):
    root = root.resolve()
    directories = set()
    stages = set()
    for base, dirs, names in os.walk(root, followlinks=False):
        dirs.sort()
        if Path(base) == root:
            dirs[:] = [d for d in dirs if d != "navigation"]
        for name in dirs:
            p = Path(base) / name
            rel = p.relative_to(root).as_posix()
            safe(root, rel)
            directories.add(rel)
            if Path(base) == root:
                stages.add(rel)
        if Path(base) != root and MARKERS.intersection(names):
            stages.add(Path(base).relative_to(root).as_posix())
    return sorted(stages), sorted(directories)


def reference_path(text, root):
    if not isinstance(text, str):
        return None
    value = text.replace("\\", "/")
    prefix = root.name + "/"
    if value.startswith(prefix):
        return value[len(prefix):]
    if value.startswith(root.as_posix() + "/"):
        return value[len(root.as_posix()) + 1:]
    return None


def extract_dependencies(value, root, source, pointer=""):
    rows = []
    if isinstance(value, dict):
        # Older run files store path/hash in adjacent fields rather than objects.
        for key in ("prior_path", "baseline_relative", "audit_relative", "selection_input_relative"):
            adjacent = reference_path(value.get(key), root)
            if adjacent:
                pin = value.get("prior_seal_sha256") if key == "prior_path" else value.get("baseline_seal_sha256") if key == "baseline_relative" else None
                if key == "baseline_relative" and pin is None:
                    # Preserve explicit unpinned reference; do not invent a seal.
                    pin = value.get("baseline_output_hashes_sha256")
                rows.append({"path": adjacent, "fixed_seal_sha256": pin,
                             "basis": f"{source}#{pointer}/{key}", "kind": "recorded_reference"})
        rel = reference_path(value.get("path"), root)
        expected = value.get("seal_sha256") or value.get("batch_seal_sha256")
        if rel:
            recorded_path = rel
            if value.get("batch_seal_sha256") and not value.get("seal_sha256"):
                rel += "/batch"
            entry = {"path": rel, "recorded_path": recorded_path, "fixed_seal_sha256": expected,
                     "basis": f"{source}#{pointer or '/'}", "kind": "recorded_reference"}
            snapshot = value.get("snapshot", {})
            entry["fixed_artifact_sha256"] = value.get("sha256") or (snapshot.get("sha256") if isinstance(snapshot, dict) else None)
            if isinstance(value.get("files"), dict):
                entry["recorded_files"] = value["files"]
            rows.append(entry)
        for key, item in value.items():
            # Raw signal snapshots and provenance are not stage relationships.
            if key not in ("source_snapshots", "source_snapshots_after", "provenance"):
                rows.extend(extract_dependencies(item, root, source, pointer + "/" + key))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            rows.extend(extract_dependencies(item, root, source, pointer + "/" + str(i)))
    return rows


def source_checks(run, root, cache=None):
    """Hash only declared original inputs; never parse participant signals."""
    results = []
    for name in ("source_snapshots", "input_snapshots"):
        values = run.get(name, {})
        if not isinstance(values, dict):
            continue
        for relative, meta in values.items():
            expected = meta if isinstance(meta, str) else meta.get("sha256") if isinstance(meta, dict) else None
            if not isinstance(expected, str) or not HEX.fullmatch(expected):
                continue
            entry = {"path": relative, "expected_sha256": expected, "checked_at": now()}
            try:
                target = safe(root.parent, relative)
                cache = {} if cache is None else cache
                if target not in cache:
                    cache[target] = digest(target)
                entry["actual_sha256"] = cache[target]
                entry["result"] = "PASS" if entry["actual_sha256"] == expected else "FAIL"
            except Exception as exc:
                entry.update(result="FAIL", error_type=type(exc).__name__)
            results.append(entry)
    return results


def inspect_stage(root, relative, files, override, verify_sources=False, source_cache=None):
    override = copy.deepcopy(override)
    stage = safe(root, relative)
    manifests = [inspect_manifest(root, stage / name, files) for name in
                 ("FINAL_HASHES.json", "output_hashes.json") if (stage / name).exists()]
    row = {"id": "stage-" + hashlib.sha256(relative.encode()).hexdigest()[:20], "path": relative,
           "topic": [], "definition": "UNKNOWN", "role": "unclassified",
           "current_for": [], "historical_for": [], "supporting_for": [],
           "execution_status": "UNKNOWN", "data_completeness": "UNKNOWN",
           "method_status": "UNKNOWN", "upstream": [], "independent_verification": [],
           "successors": [], "entries": {}, "evidence": [], "unknowns": [],
           "manifests": manifests, "metadata_checks": [], "source_checks": [],
           "source_check_scope": "declared run.json source_snapshots/input_snapshots SHA-256 only; other original sources NOT_CHECKED"}
    if (stage / "INCOMPLETE").exists():
        row["execution_status"] = "INCOMPLETE"
        row["evidence"].append(relative + "/INCOMPLETE")
    run = {}
    # Parse only stage-control metadata, not metric/signal/cell contents.
    for p in sorted(stage.iterdir()):
        name = p.name
        if not p.is_file() or name.lower() not in ("run.json", "checks.json", "mr_scope.json"):
            continue
        record = {"path": p.relative_to(root).as_posix(), "sha256": digest(p)}
        try:
            value = load_json(p)
            if not isinstance(value, (dict, list)) or (name == "run.json" and not isinstance(value, dict)):
                raise ValueError("metadata must be an object")
            record["result"] = "READABLE"
            record["document_type"] = type(value).__name__
            if isinstance(value, list):
                row["metadata_checks"].append(record)
                continue
            if isinstance(value.get("definition"), str):
                record["recorded_definition"] = value["definition"]
            if name == "run.json":
                run = value
                row["recorded_execution_status"] = value.get("status", "UNKNOWN")
                row["recorded_method_status"] = value.get("method_judge", value.get("method_approval", "UNKNOWN"))
            if value.get("all_passed") is True or value.get("independent_checks_passed") is True:
                record["recorded_validation"] = "ALL_PASSED_RECORDED_NOT_REEXECUTED"
            row["upstream"].extend(extract_dependencies(value, root, record["path"]))
        except Exception as exc:
            record.update(result="UNREADABLE", error_type=type(exc).__name__)
            row["unknowns"].append({"question": "metadata unreadable", "basis": record["path"]})
        row["metadata_checks"].append(record)
    # The policy is a reviewed research artifact, never inferred from date/mtime.
    forbidden = set(override) - {"topic", "definition", "role", "current_for", "historical_for",
        "supporting_for", "execution_status", "data_completeness", "method_status", "upstream",
        "independent_verification", "successors", "entries", "evidence", "unknowns", "notes"}
    if forbidden:
        raise ValueError("unknown policy fields")
    for key, value in override.items():
        if key in ("upstream", "evidence", "unknowns"):
            row[key].extend(value)
        else:
            row[key] = value
    if (stage / "INCOMPLETE").exists():
        row["execution_status"] = "INCOMPLETE"
    for category, names in {
        "report": ("REPORT.html", "REPORT.md", "SUPPLEMENT.md", "speaker_notes.md"),
        "tables": ("trial_metrics.csv", "trial_metrics.json", "subject_condition.csv", "subject_condition.json",
                   "models.json", "pairs.json", "workbook_cells.json", "emg_quality.json", "mvc_workbooks.json"),
        "checks": ("checks.json", "CHECKS.json", "independent_verification.json", "independent_trials.json",
                   "four_marker_qc.json", "render_checks.json", "STATUS.json"),
        "protocol": ("run.json", "request.json", "researcher_policy.json"),
    }.items():
        row["entries"].setdefault(category, [])
        row["entries"][category].extend(relative + "/" + n for n in names if (stage / n).exists())
        row["entries"][category] = sorted(set(row["entries"][category]))
    row["entries"].setdefault("figures", [])
    row["entries"]["figures"].extend(p.relative_to(root).as_posix() for p in sorted(stage.glob("*"))
                                      if p.suffix.lower() in (".png", ".pdf", ".svg"))
    row["entries"]["figures"] = sorted(set(row["entries"]["figures"]))
    if verify_sources:
        row["source_checks"] = source_checks(run, root, source_cache)
    if not override:
        row["unknowns"].append({"question": "No reviewed scope/data/method classification; inspect parent and local metadata",
                                "basis": relative})
    for dep in row["upstream"]:
        try:
            target = safe(root, dep["path"])
            if target.is_file():
                dep["kind"] = "artifact_reference"
                expected = dep.get("fixed_artifact_sha256")
                dep["artifact_sha256"] = digest(target)
                dep["artifact_result"] = ("PASS" if dep["artifact_sha256"] == expected else "FAIL") if expected else "UNPINNED"
                dep["seal_result"] = "ARTIFACT_NOT_STAGE_SEAL"
                if not expected:
                    row["unknowns"].append({"question": "Legacy artifact reference has no recorded fixed SHA-256; current bytes observed only", "basis": dep["basis"]})
                continue
            if isinstance(dep.get("recorded_files"), dict) and (target / "INCOMPLETE").exists():
                dep["recorded_file_checks"] = []
                for file, expected in dep["recorded_files"].items():
                    actual = digest(safe(target, file))
                    dep["recorded_file_checks"].append({"path": file, "sha256": actual,
                                                        "result": "PASS" if actual == expected else "FAIL"})
                dep["seal_result"] = "UNSEALED_INCOMPLETE"
                dep["recorded_files_result"] = "PASS" if all(c["result"] == "PASS" for c in dep["recorded_file_checks"]) else "FAIL"
                continue
            candidates = [target / n for n in ("FINAL_HASHES.json", "output_hashes.json") if (target / n).exists()]
            hashes = {digest(p): p.relative_to(root).as_posix() for p in candidates}
            expected = dep.get("fixed_seal_sha256")
            dep["seal_result"] = ("PASS" if expected in hashes else "FAIL") if expected else "UNPINNED"
            dep["observed_seals"] = hashes
            if not expected:
                row["unknowns"].append({"question": "Legacy upstream has no recorded fixed seal hash in this metadata; observed seals do not prove the historical pin", "basis": dep["basis"]})
        except Exception as exc:
            dep.update(seal_result="FAIL", error_type=type(exc).__name__)
    # Parent failure never propagates into this child's status.
    row["parent_path"] = next((p.as_posix() for p in PurePosixPath(relative).parents if p.as_posix() != "."), None)
    return row


def make_catalog(root, policy, repo, files, verify_sources=False):
    root, repo = root.resolve(), repo.resolve()
    stages, directories = discover(root)
    source_cache = {}
    rows = [inspect_stage(root, p, files, policy.get("stages", {}).get(p, {}), verify_sources, source_cache) for p in stages]
    return {"schema_version": 1, "generated_at": now(), "archive_root": str(root), "repo_root": str(repo),
            "generator": {"path": "LabProject/non2run/tools/archive_navigation.py", "sha256": digest(Path(__file__))},
            "selection_rule": "reviewed purpose and evidence in POLICY.json; never date, mtime or sequence",
            "topics": policy.get("topics", {}), "stages": rows, "directories": directories,
            "inventory_file_count": len(files), "top_level_stage_count": sum("/" not in p for p in stages),
            "policy_unseen_paths": sorted(set(policy.get("stages", {})) - set(stages)),
            "integrity_scope": "all existing archive bytes hashed; each manifest checked only over its listed files; scientific verifiers NOT_RUN",
            "original_source_unique_files_checked": len(source_cache),
            "source_check_requested": verify_sources}


def validate(catalog, root, repo):
    issues = []
    def issue(code, path, **extra):
        issues.append({"code": code, "path": path, **extra})
    rows = catalog["stages"]
    for key in ("id", "path"):
        seen = set()
        for row in rows:
            value = row[key].casefold()
            if value in seen:
                issue("DUPLICATE_" + key.upper(), row["path"])
            seen.add(value)
    paths = {r["path"] for r in rows}
    discovered, directories = discover(root)
    if paths != set(discovered) or catalog["directories"] != directories:
        issue("INCOMPLETE_DIRECTORY_COVERAGE", ".")
    for p in catalog.get("policy_unseen_paths", []):
        issue("POLICY_STAGE_MISSING", p)
    for row in rows:
        rel = row["path"]
        try:
            safe(root, rel)
        except ValueError:
            issue("UNSAFE_PATH", rel)
            continue
        for group, links in row["entries"].items():
            for link in links:
                try:
                    base = repo if group in ("code", "spec", "verify") else root
                    if not safe(base, link).exists():
                        issue("MISSING_LINK", link)
                except ValueError:
                    issue("UNSAFE_LINK", link)
        for link in row["evidence"]:
            # repo: prefix is explicit, never a relative escape from archive root.
            base, value = (repo, link[5:]) if link.startswith("repo:") else (root, link)
            try:
                if not safe(base, value.split("#")[0]).exists():
                    issue("MISSING_EVIDENCE", link)
            except ValueError:
                issue("UNSAFE_EVIDENCE", link)
        if row["current_for"]:
            if not row["evidence"] or row["definition"] == "UNKNOWN":
                issue("CURRENT_WITHOUT_BASIS", rel)
            if row["execution_status"] == "INCOMPLETE":
                issue("CURRENT_INCOMPLETE", rel)
            if not row["manifests"] or any(m["result"] != "PASS_LISTED_FILES" for m in row["manifests"]):
                issue("CURRENT_INTEGRITY_UNCONFIRMED", rel)
            if "finger_mr_score" in row["current_for"] and row["definition"] == "I-M":
                issue("MR_IM_CONFUSION", rel)
            for meta in row["metadata_checks"]:
                definition = meta.get("recorded_definition")
                if definition in ("M-R", "I-M") and definition != row["definition"]:
                    issue("DEFINITION_EVIDENCE_CONFLICT", rel)
        for meta in row["metadata_checks"]:
            if meta["result"] == "UNREADABLE":
                issue("UNREADABLE_METADATA", meta["path"])
        for manifest in row["manifests"]:
            if manifest["result"] != "PASS_LISTED_FILES":
                issue("MANIFEST_" + manifest["result"], manifest["path"], details=manifest["issues"])
        for dep in row["upstream"]:
            if dep.get("kind") == "artifact_reference":
                if dep["artifact_result"] != "PASS":
                    issue("UPSTREAM_ARTIFACT_" + dep["artifact_result"], rel, target=dep["path"])
                continue
            if dep["path"] not in paths:
                issue("MISSING_UPSTREAM_STAGE", dep["path"])
            if dep["seal_result"] == "UNSEALED_INCOMPLETE" and dep.get("recorded_files_result") == "PASS":
                continue
            if dep["seal_result"] != "PASS":
                issue("UPSTREAM_" + dep["seal_result"], rel, target=dep["path"])
        for verify in row["independent_verification"]:
            if verify["path"] not in paths or not verify.get("scope") or not verify.get("basis"):
                issue("INVALID_VERIFICATION_REFERENCE", rel)
        for successor in row["successors"]:
            if successor["path"] not in paths or not successor.get("scope"):
                issue("INVALID_SUCCESSOR", rel)
        for source in row["source_checks"]:
            if source["result"] != "PASS":
                issue("SOURCE_HASH_FAIL", source["path"])
    for topic, info in catalog["topics"].items():
        for use in info.get("required_roles", []):
            if not any(topic in r["current_for"] and r["role"] == use for r in rows):
                issue("MISSING_CURRENT_ROLE", topic, role=use)
    return issues


def link(root, output, target, label=None):
    relative = os.path.relpath(target, output.parent).replace("\\", "/")
    return f"[{label or target.name}]({quote(relative, safe='/.:')})"


def render(catalog, root, repo):
    outputs = {}
    current = root / "navigation/CURRENT.md"
    intro = ("# Current research navigation\n\nGenerated from CATALOG.json / reviewed POLICY.json. "
             "Current means applicable to the named question, not method approval. "
             "See snapshots for exact check time, scope and exceptions.\n\n")
    current_text = intro
    for topic, info in catalog["topics"].items():
        topic_file = root / f"navigation/topics/{topic}.md"
        current_text += f"## {info['title']}\n\n" + link(root, current, topic_file, "Definition, limits and history") + "\n\n"
        text = f"# {info['title']}\n\n{info['definition']}\n\n"
        text += "## Scope and limits\n\n" + "\n\n".join(info.get("limits", [])) + "\n\n"
        text += "## Applicable entries and history\n\n"
        for row in catalog["stages"]:
            if topic not in row["topic"] + row["current_for"] + row["historical_for"] + row["supporting_for"]:
                continue
            scopes = "; ".join(f"{key}: {', '.join(row[key]) or '—'}" for key in
                               ("current_for", "historical_for", "supporting_for"))
            block = f"### {row['path']} · {row['role']}\n\n{row['definition']}\n\n{scopes}\n\n"
            block += (f"Execution: {row['execution_status']}; data: {row['data_completeness']}; "
                      f"method: {row['method_status']}.\n\n")
            for group, links in row["entries"].items():
                if not links:
                    continue
                base = repo if group in ("code", "spec", "verify") else root
                block += group + ": " + " · ".join(link(root, topic_file, safe(base, p), Path(p).name) for p in links) + "\n\n"
            for dep in row["upstream"]:
                block += ("Upstream: " + link(root, topic_file, safe(root, dep['path']), dep['path'])
                          + f"; fixed seal `{dep.get('fixed_seal_sha256')}`; {dep['seal_result']}; basis {dep['basis']}.\n\n")
                if dep.get("kind") == "artifact_reference":
                    block += f"Artifact SHA-256 `{dep.get('fixed_artifact_sha256')}`; {dep['artifact_result']}; not a stage seal.\n\n"
                if dep.get("seal_result") == "UNSEALED_INCOMPLETE":
                    block += f"No seal for failed attempt; recorded individual-file check: {dep.get('recorded_files_result')}.\n\n"
            for v in row["independent_verification"]:
                block += f"Independent verification: {v['path']}; scope: {v['scope']}; basis: {v['basis']}.\n\n"
            for s in row["successors"]:
                block += f"Continued/replaced by {s['path']}: {s['scope']}.\n\n"
            for unknown in row["unknowns"]:
                block += f"Unresolved: {unknown['question']} (basis: {unknown['basis']}).\n\n"
            for m in row["manifests"]:
                block += f"Integrity: {m['result']} · {m['format']} · {m['checked_at']} · {m['scope']}.\n\n"
            text += block
            if topic in row["current_for"]:
                current_text += f"- {row['role']}: " + link(root, current, root / row["path"], row["path"]) + "\n"
                for group in ("report", "tables", "checks", "code", "spec", "verify"):
                    base = repo if group in ("code", "spec", "verify") else root
                    if row["entries"].get(group):
                        current_text += "  " + group + ": " + " · ".join(link(root, current, safe(base, p), Path(p).name) for p in row["entries"][group]) + "\n"
        current_text += "\n" + "\n\n".join(info.get("limits", [])) + "\n\n"
        supporting = [r for r in catalog["stages"] if topic in r["supporting_for"] and "/" not in r["path"]]
        if supporting:
            current_text += "Supporting evidence (scope-specific; not current angle results):\n\n"
            for row in supporting:
                current_text += "- " + link(root, current, root / row["path"], row["path"]) + f" · {row['role']}\n"
            current_text += "\n"
        outputs[topic_file.relative_to(root).as_posix()] = text
    outputs["navigation/CURRENT.md"] = current_text
    outputs["README.md"] = ("# Research archive navigation\n\n"
        "Start with [CURRENT](navigation/CURRENT.md), then the relevant [topic](navigation/topics/), "
        "then [CATALOG](navigation/CATALOG.json) for exact dependency seals and status dimensions.\n\n"
        "M–R is the current finger-angle definition: u = R.M.Finger2 − R.M.Finger1; "
        "v = R.R.Finger2 − R.R.Finger1. I–M angle results remain historical. "
        "Old source-pairing, score-cell and EMG storage evidence may still support M–R.\n\n"
        "Do not move, rename, delete, append to or re-seal any research stage. Successful and INCOMPLETE "
        "attempts remain in place. A parent's failure does not determine its child's status. "
        "Execution, data completeness, independent computation checks and method approval are separate.\n\n"
        "Navigation is mutable, versioned separately in [snapshots](navigation/snapshots/). "
        "No whole-root scientific seal is created. Existing navigation bytes are preserved before publication. "
        "Manifest existence is not a pass: inspect recorded format, time, checked files and scope. "
        "Unknown formats remain UNKNOWN; original scientific verifiers are not rerun.\n\n"
        + link(root, root / "README.md", repo / "LabProject/non2run/ARCHIVE_NAVIGATION.md", "Build, query, read-only check and agent startup instructions") + "\n")
    return outputs


def check_markdown(root, relative_paths):
    issues = []
    for relative in relative_paths:
        p = safe(root, relative)
        if p.suffix != ".md":
            continue
        for target in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf-8")):
            target = unquote(target.split("#")[0])
            if not target or "://" in target:
                continue
            if not (p.parent / target).exists():
                issues.append({"code": "BROKEN_RENDERED_LINK", "path": relative, "target": target})
    return issues


def navigation_files(root):
    result = []
    if (root / "README.md").exists():
        result.append(root / "README.md")
    nav = root / "navigation"
    if nav.exists():
        for base, dirs, files in os.walk(nav, followlinks=False):
            for name in dirs:
                safe(root, (Path(base) / name).relative_to(root).as_posix())
            if Path(base) == nav:
                dirs[:] = [d for d in dirs if d != "snapshots"]
            for name in files:
                p = Path(base) / name
                safe(root, p.relative_to(root).as_posix())
                result.append(p)
    return sorted(result)


def build(root, repo, policy, snapshot_name=None, verify_sources=False):
    # Path validation precedes any mutation; snapshots are exclusive allocations.
    root = root.resolve(strict=True)
    repo = repo.resolve(strict=True)
    if not isinstance(policy, dict) or not isinstance(policy.get("stages"), dict) or not isinstance(policy.get("topics"), dict):
        raise ValueError("policy must contain stages and topics objects")
    for path in policy["stages"]:
        safe(root, path)
    for topic in policy["topics"]:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", topic):
            raise ValueError("unsafe topic name")
    for rel in ("navigation", "navigation/snapshots", "README.md"):
        safe(root, rel)
    name = snapshot_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    snapshot = safe(root, "navigation/snapshots/" + name)
    if snapshot.exists():
        raise FileExistsError("snapshot already exists")
    snapshot.mkdir(parents=True, exist_ok=False)
    try:
        previous = navigation_files(root)
        for p in previous:
            target = snapshot / "previous" / p.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(p.read_bytes())
        save_json(snapshot / "previous_navigation.json", {p.relative_to(root).as_posix(): digest(p) for p in previous})
        before = inventory(root)
        save_json(snapshot / "archive_before.json", before)
        save_json(snapshot / "POLICY.json", policy)
        catalog = make_catalog(root, policy, repo, before, verify_sources)
        issues = validate(catalog, root, repo)
        outputs = render(catalog, root, repo)
        outputs["navigation/CATALOG.json"] = json.dumps(catalog, ensure_ascii=False, indent=2) + "\n"
        outputs["navigation/POLICY.json"] = json.dumps(policy, ensure_ascii=False, indent=2) + "\n"
        for relative, content in outputs.items():
            # Preserve the exact published generation, including README.
            target = snapshot / "generated" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        after = inventory(root)
        invariant = difference(before, after)
        save_json(snapshot / "archive_after.json", after)
        save_json(snapshot / "archive_invariance.json", invariant)
        if not invariant["unchanged"]:
            raise RuntimeError("archive changed during inspection")
        # Publish only navigation files. Existing bytes already retained above.
        for relative, content in outputs.items():
            target = safe(root, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        issues.extend(check_markdown(root, outputs))
        final = inventory(root)
        invariant = difference(before, final)
        save_json(snapshot / "archive_after.json", final)
        save_json(snapshot / "archive_invariance.json", invariant)
        if not invariant["unchanged"]:
            issues.append({"code": "ARCHIVE_CHANGED", "path": "."})
        save_json(snapshot / "CHECKS.json", {"checked_at": now(), "issues": issues,
            "archive_unchanged": invariant["unchanged"], "stage_count": len(catalog["stages"]),
            "directory_count": len(catalog["directories"]), "scientific_recalculation": "NOT_RUN"})
        save_json(snapshot / "navigation_hashes.json", {p: digest(root / p) for p in outputs})
        (snapshot / "COMPLETE").write_text("Navigation generation complete; consult CHECKS.json for findings.\n", encoding="utf-8")
        return catalog, issues
    except Exception:
        import traceback
        (snapshot / "INCOMPLETE").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def readonly_check(root, repo):
    """Return detail to caller; CLI emits counts only and never writes."""
    root, repo = root.resolve(), repo.resolve()
    catalog = load_json(root / "navigation/CATALOG.json")
    policy = load_json(root / "navigation/POLICY.json")
    files = inventory(root)
    fresh = make_catalog(root, policy, repo, files, True)
    issues = validate(fresh, root, repo)
    if [(r["id"], r["path"]) for r in fresh["stages"]] != [(r["id"], r["path"]) for r in catalog["stages"]]:
        issues.append({"code": "STALE_CATALOG", "path": "navigation/CATALOG.json"})
    expected_outputs = render(catalog, root, repo)
    for rel, text in expected_outputs.items():
        if not (root / rel).exists() or (root / rel).read_text(encoding="utf-8") != text:
            issues.append({"code": "RENDER_DRIFT", "path": rel})
    issues.extend(check_markdown(root, expected_outputs))
    # Compare against newest complete snapshots by their contained catalog bytes,
    # not by directory date or mtime. All matching snapshots must agree.
    matching = []
    for s in (root / "navigation/snapshots").iterdir():
        c = s / "generated/navigation/CATALOG.json"
        if (s / "COMPLETE").exists() and c.exists() and digest(c) == digest(root / "navigation/CATALOG.json"):
            matching.append(s)
            delta = difference(load_json(s / "archive_before.json"), files)
            if not delta["unchanged"]:
                issues.append({"code": "ARCHIVE_CHANGED_SINCE_SNAPSHOT", "path": s.name, "details": delta})
            for rel, expected in load_json(s / "navigation_hashes.json").items():
                if not safe(root, rel).exists() or digest(root / rel) != expected:
                    issues.append({"code": "NAVIGATION_BYTES_CHANGED", "path": rel})
    if not matching:
        issues.append({"code": "NO_MATCHING_SNAPSHOT", "path": "navigation/snapshots"})
    return fresh, issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "query", "check"))
    parser.add_argument("--root", type=Path, required=True, help="archive directory, not study parent")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--policy-stdin", action="store_true", help="reviewed JSON via stdin, build only")
    parser.add_argument("--snapshot-name")
    parser.add_argument("--verify-sources", action="store_true")
    parser.add_argument("--topic")
    parser.add_argument("--scope", choices=("all", "current", "historical", "supporting"), default="current")
    parser.add_argument("--details", action="store_true", help="query only; explicitly display catalog metadata")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve(strict=True)
        repo = args.repo.resolve(strict=True)
        if args.action == "build":
            policy = json.load(sys.stdin) if args.policy_stdin else load_json(root / "navigation/POLICY.json")
            catalog, issues = build(root, repo, policy, args.snapshot_name, args.verify_sources)
            print(f"Navigation built; stages={len(catalog['stages'])}; findings={len(issues)}. Details retained in research snapshot.")
            return 0 if not issues else 1
        if args.action == "check":
            _, issues = readonly_check(root, repo)
            print(f"Read-only check complete; findings={len(issues)}. No files written.")
            return 0 if not issues else 1
        catalog = load_json(root / "navigation/CATALOG.json")
        if args.topic and args.topic not in catalog["topics"]:
            print("Unknown topic; consult navigation/CURRENT.md.")
            return 2
        rows = [r for r in catalog["stages"] if (not args.topic or args.topic in r["topic"]) and
                (args.scope == "all" or (args.topic in r[args.scope + "_for"] if args.topic else r[args.scope + "_for"]))]
        if args.details:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        else:
            for r in rows:
                print(f"{r['id']}  {r['path']}  [{r['role']}; {r['definition']}]")
        return 0
    except Exception:
        # build() retains real exceptions inside its exclusively created snapshot.
        print("Navigation operation failed. Consult research snapshot diagnostics or inspect inputs read-only.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
