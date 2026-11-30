"""Synthetic fixtures only; no study identities, recordings or derived values."""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from openpyxl import Workbook

MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "repro_audit.py"
spec = importlib.util.spec_from_file_location("repro_audit", MODULE_PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class InventoryTests(unittest.TestCase):
    def test_destination_rejects_repo_and_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, repo = root / "data", root / "repo"
            data.mkdir()
            repo.mkdir()
            audit.validate_destination(data, data / "reports", repo)
            for output in (repo / "report", data, data / ".." / "escaped"):
                with self.assertRaises(ValueError):
                    audit.validate_destination(data, output, repo)
            with self.assertRaises(ValueError):
                audit.validate_destination(repo, repo / "report", repo)

    def test_symlink_escape_is_rejected_when_supported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, outside, repo = root / "data", root / "outside", root / "repo"
            for path in (data, outside, repo):
                path.mkdir()
            try:
                (data / "link").symlink_to(outside, target_is_directory=True)
            except OSError:
                self.skipTest("This Windows account cannot create symbolic links.")
            with self.assertRaises(ValueError):
                audit.validate_destination(data, data / "link" / "reports", repo)

    def test_duplicate_alias_does_not_merge_acquisition_identities(self):
        records = [dict(canonical_id="camera:fixture_a", path="1.Motion\\camera\\fixture_a\\same.c3d",
                        stem="same", primary_export=True),
                   dict(canonical_id="optical:fixture_b", path="1.Motion\\optical\\fixture_b\\same.c3d",
                        stem="same", primary_export=True)]
        resolver = audit.Resolver(records)
        self.assertEqual(resolver.resolve("same.c3d")[1], "ambiguous_basename")
        full = r"Z:\old-machine\1.Motion\optical\fixture_b\same.c3d"
        self.assertEqual(resolver.resolve(full)[0], "optical:fixture_b")
        self.assertEqual(resolver.resolve("unknown.c3d")[1], "source_not_found")

    def test_duplicate_exports_are_not_silent_complete_trials(self):
        identities = [{"canonical_id": "fixture", "system": "Vicon"}]
        records = [dict(canonical_id="fixture", system="Vicon", primary_export=True,
                        task="GridShot", mouse="B", trial=1)] * 2
        matrix, _ = audit.trial_matrix(identities, records, [])
        target = next(r for r in matrix if r["task"] == "GridShot" and r["mouse"] == "B")
        self.assertEqual(target["status"], "multiple")
        alternate = [dict(records[0], primary_export=False)]
        matrix, _ = audit.trial_matrix(identities, [records[0], *alternate], [])
        self.assertEqual(next(r for r in matrix if r["task"] == "GridShot" and r["mouse"] == "B")["status"], "present")

    def test_fingerprints_ignore_identity_but_preserve_named_metrics(self):
        first = {"subject": "synthetic_a", "mouse": "B", "angle": 12.5}
        other = {"subject": "synthetic_b", "mouse": "I", "angle": 12.5}
        self.assertEqual(audit.numeric_fingerprint(first), audit.numeric_fingerprint(other))
        self.assertNotEqual(audit.numeric_fingerprint(first), audit.numeric_fingerprint({"different_metric": 12.5}))
        self.assertNotEqual(audit.numeric_fingerprint(first), audit.numeric_fingerprint({"angle": 13.5}))

    def test_csv_escapes_formula_text(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.csv"
            audit.write_csv(path, [{"source": "=SYNTHETIC()", "metric": -3.0}])
            with path.open(encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["source"], "'=SYNTHETIC()")
            self.assertEqual(row["metric"], "-3.0")

    def test_supplemental_emg_is_not_assigned_by_alias(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ("fixture_directory", "unassigned_fixture"):
                path = root / "3.EMG" / folder
                path.mkdir(parents=True)
                (path / "same_alias_MVC.csv").write_text("synthetic", encoding="utf-8")
            identities = [{"directory_id": "fixture_directory", "canonical_id": "Cortex:fixture_directory", "system": "Cortex"}]
            rows, problems = audit.inspect_emg_inventory(root, identities)
            self.assertEqual(len(rows), 2)
            self.assertEqual(sum(r["canonical_id"] is None for r in rows), 1)
            self.assertEqual(len(identities), 1)
            self.assertEqual(problems[0]["code"], "emg_supplemental_directory_unassigned")

    def test_replacement_capture_preserves_both_labels_without_false_count_gap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            motion = root / "1.Motion" / "2.Cortex" / "fixture_directory"
            motion.mkdir(parents=True)
            (motion / "alias_GridShot_B_02_ok.c3d").write_bytes(b"synthetic")
            for name in ("CalFrame.c3d", "alias_Tpose_elbow.c3d", "alias_Tpose_hand.c3d"):
                (motion / name).write_bytes(b"synthetic")
            emg = root / "3.EMG" / "fixture_directory"
            emg.mkdir(parents=True)
            (emg / "synthetic_emg.csv").write_text("synthetic", encoding="utf-8")
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "fixture_directory"
            sheet.append(["Mouse", "Task", "Trial", "Motion_File_C3D", "EMG_File", "start"])
            sheet.append(["B", "GridShot", 1, "alias_GridShot_B_02_ok.c3d", "synthetic_emg.csv", 10])
            workbook.save(motion.parent / "staging.xlsx")
            workbook.close()
            identities, inventory, _, _ = audit.discover(root, False)
            self.assertEqual(identities[0]["file_aliases"], ["alias"])
            links, _, problems = audit.inspect_staging(root, identities, "staging.xlsx")
            self.assertEqual(problems[0]["code"], "staging_capture_trial_label_disagreement")
            self.assertEqual(links[0]["capture_trial"], 2)
            self.assertEqual(links[0]["staging_trial"], 1)
            self.assertEqual(links[0]["trial"], 2)
            matrix, problems = audit.condition_matrix(identities, inventory, links)
            trial = next(r for r in matrix if r["task"] == "GridShot" and r["mouse"] == "B")
            self.assertEqual(trial["status"], "complete_count")
            self.assertEqual(trial["label_status"], "needs_review")

    def test_repeated_selection_of_same_recording_does_not_fill_missing_trials(self):
        ids = [{"canonical_id": "fixture", "system": "Cortex"}]
        row = dict(canonical_id="fixture", task="SmallFlick", mouse="B", trial=1,
                   is_task=True, motion_exists=True, motion_filename="synthetic.c3d")
        matrix, _ = audit.condition_matrix(ids, [], [row, row, row])
        target = next(r for r in matrix if r["task"] == "SmallFlick" and r["mouse"] == "B")
        self.assertEqual(target["distinct_source_files"], 1)
        self.assertEqual(target["status"], "duplicate_selection")

    def test_full_export_and_dry_run_keep_sources_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "data"
            raw = data / "1.Motion" / "1.Vicon" / "fixture_directory" / "session"
            raw.mkdir(parents=True)
            for filename in ("alias_GridShot_B_1.c3d", "alias_Tpose_elbow.c3d", "alias_Tpose_hand.c3d"):
                (raw / filename).write_bytes(b"synthetic fixture; not a recording")
            stats = data / "4. Statistics" / "fixture_task"
            stats.mkdir(parents=True)
            for name in ("All_GridShot.xlsx", "All_GridShot_fixture.xlsx"):
                workbook = Workbook()
                sheet = workbook.active
                sheet.title = "arm_motion"
                sheet.append(["filename", "subject", "task", "mouse", "trial", "metric"])
                sheet.append(["alias_GridShot_B_1", "alias", "GridShot", "B", 1, 1e20])
                sheet.append([None, 0, None, 0, 0, 0])
                workbook.save(stats / name)
                workbook.close()
            before = {p.relative_to(data): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in data.rglob("*") if p.is_file()}
            report = data / "reports" / "run"
            args = ["--data-root", str(data), "--output", str(report), "--expected-participants", "1"]
            with patch.object(audit, "provenance", return_value={"candidate_commit": "synthetic"}):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(audit.main([*args, "--dry-run"]), 0)
                    self.assertFalse(report.exists())
                    self.assertEqual(audit.main(args), 0)
            self.assertTrue((report / "REPORT.md").exists())
            self.assertFalse((report / "INCOMPLETE").exists())
            summary = json.loads((report / "audit_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["observed_directory_identities"], 1)
            with (report / "issues.csv").open(encoding="utf-8-sig", newline="") as stream:
                codes = {r["code"] for r in csv.DictReader(stream)}
            self.assertIn("extreme_numeric_screen", codes)
            self.assertIn("invalid_identity_or_condition", codes)
            with (report / "merge_candidates.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertTrue(list(csv.DictReader(stream)))
            for relative, digest in before.items():
                self.assertEqual(hashlib.sha256((data / relative).read_bytes()).hexdigest(), digest)
            with self.assertRaises(ValueError):
                audit.main(args)


if __name__ == "__main__":
    unittest.main()
