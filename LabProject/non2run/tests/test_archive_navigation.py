"""Synthetic archives only: no study names, signals, subjects or values."""
import copy
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import archive_navigation as nav


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.root = self.base / "archive"
        self.root.mkdir()
        self.repo = self.base / "repo"
        self.repo.mkdir()
        doc = self.repo / "LabProject/non2run/ARCHIVE_NAVIGATION.md"
        doc.parent.mkdir(parents=True)
        doc.write_text("# Synthetic instructions\n", encoding="utf-8")
        self.stage("old", legacy=True)
        self.stage("parent/child")
        (self.root / "parent/INCOMPLETE").write_text("synthetic failure", encoding="utf-8")
        self.stage("mr", {"definition": "M-R", "status": "COMPUTED",
                          "upstream": {"path": "archive/old", "seal_sha256": nav.digest(self.root / "old/output_hashes.json")}})
        self.policy = {"topics": {"finger_mr_score": {"title": "Synthetic question",
            "definition": "M-R", "required_roles": ["analysis"], "limits": ["Synthetic only."]}},
            "stages": {"mr": {"topic": ["finger_mr_score"], "definition": "M-R", "role": "analysis",
                "current_for": ["finger_mr_score"], "execution_status": "COMPLETED_AS_RECORDED",
                "method_status": "PROVISIONAL", "evidence": ["mr/run.json"]},
                "parent/child": {"execution_status": "COMPLETED_AS_RECORDED"}}}

    def stage(self, relative, run=None, legacy=False):
        d = self.root / relative
        d.mkdir(parents=True, exist_ok=True)
        nav.save_json(d / "run.json", run or {"status": "SYNTHETIC"})
        (d / "REPORT.md").write_text("# Synthetic\n", encoding="utf-8")
        rows = {p.name: nav.digest(p) for p in d.iterdir() if p.is_file()}
        nav.save_json(d / ("output_hashes.json" if legacy else "FINAL_HASHES.json"),
                      [{"path": p, "sha256": h} for p, h in rows.items()] if legacy else rows)

    def catalog(self):
        return nav.make_catalog(self.root, self.policy, self.repo, nav.inventory(self.root))

    def codes(self, catalog=None):
        return {x["code"] for x in nav.validate(catalog or self.catalog(), self.root, self.repo)}

    def test_roundtrip_preserves_every_archive_byte_and_prior_navigation(self):
        (self.root / "README.md").write_bytes(b"original navigation\r\n")
        before = nav.inventory(self.root)
        cat, issues = nav.build(self.root, self.repo, self.policy, "first")
        self.assertEqual(issues, [])
        self.assertEqual(nav.inventory(self.root), before)
        s = self.root / "navigation/snapshots/first"
        self.assertEqual((s / "previous/README.md").read_bytes(), b"original navigation\r\n")
        first_files = {p.relative_to(s).as_posix(): p.read_bytes() for p in s.rglob("*") if p.is_file()}
        nav.build(self.root, self.repo, self.policy, "second")
        self.assertEqual(first_files, {p.relative_to(s).as_posix(): p.read_bytes() for p in s.rglob("*") if p.is_file()})
        with self.assertRaises(FileExistsError):
            nav.build(self.root, self.repo, self.policy, "first")
        all_before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        _, findings = nav.readonly_check(self.root, self.repo)
        self.assertEqual(findings, [])
        self.assertEqual(all_before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        self.assertFalse(any("navigation" in p for p in cat["directories"]))

    def test_complete_discovery_and_parent_independence(self):
        (self.root / "parent/evidence/nested").mkdir(parents=True)
        cat = self.catalog()
        rows = {r["path"]: r for r in cat["stages"]}
        self.assertEqual(set(rows), {"old", "mr", "parent", "parent/child"})
        self.assertEqual(rows["parent"]["execution_status"], "INCOMPLETE")
        self.assertEqual(rows["parent/child"]["execution_status"], "COMPLETED_AS_RECORDED")
        self.assertIn("parent/evidence/nested", cat["directories"])
        self.assertEqual(len({r["id"] for r in rows.values()}), len(rows))
        self.assertEqual(rows["old"]["manifests"][0]["format"], "path_sha256_records")
        self.assertEqual(rows["old"]["manifests"][0]["result"], "PASS_LISTED_FILES")
        self.assertEqual(rows["mr"]["upstream"][0]["seal_result"], "PASS")

    def test_paths_reject_cross_platform_escape_and_ads(self):
        for value in ("../escape", "a/../b", "C:/outside", "C:outside", "/absolute", "//host/share",
                      "a\\..\\b", "name:stream", "a//b", "a/./b", "", "a\x00b"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                nav.safe(self.root, value)

    def test_link_rejected_without_following(self):
        with patch.object(Path, "is_symlink", return_value=True):
            with self.assertRaises(ValueError):
                nav.safe(self.root, "mr")
        with patch.object(Path, "is_junction", return_value=True, create=True):
            with self.assertRaises(ValueError):
                nav.safe(self.root, "mr")

    def test_unknown_legacy_format_not_promoted(self):
        nav.save_json(self.root / "old/output_hashes.json", {"schema": "mystery", "files": []})
        row = next(r for r in self.catalog()["stages"] if r["path"] == "old")
        self.assertEqual(row["manifests"][0]["format"], "UNKNOWN")
        self.assertEqual(row["manifests"][0]["result"], "UNKNOWN")

    def test_missing_hash_mismatch_duplicates_and_unsafe_manifest(self):
        p = self.root / "old/output_hashes.json"
        nav.save_json(p, [{"path": "REPORT.md", "sha256": "0" * 64},
                          {"path": "REPORT.md", "sha256": "0" * 64},
                          {"path": "missing", "sha256": "0" * 64}])
        m = nav.inspect_manifest(self.root, p, nav.inventory(self.root))
        self.assertEqual(m["result"], "FAIL")
        self.assertEqual({i["code"] for i in m["issues"]},
                         {"HASH_MISMATCH", "DUPLICATE_MANIFEST_ENTRY", "MISSING_MANIFEST_TARGET"})
        nav.save_json(p, {"../outside": "0" * 64})
        self.assertEqual(nav.inspect_manifest(self.root, p, nav.inventory(self.root))["result"], "FAIL")
        p.write_text('{"a": "x", "a": "y"}', encoding="utf-8")
        self.assertEqual(nav.inspect_manifest(self.root, p, nav.inventory(self.root))["result"], "FAIL")

    def test_current_requires_basis_definition_and_seal(self):
        c = self.catalog()
        r = next(r for r in c["stages"] if r["path"] == "mr")
        r.update(definition="I-M", evidence=[], manifests=[])
        self.assertTrue({"CURRENT_WITHOUT_BASIS", "MR_IM_CONFUSION", "CURRENT_INTEGRITY_UNCONFIRMED"} <= self.codes(c))

    def test_duplicate_catalog_and_directory_omission_detected(self):
        c = self.catalog()
        c["stages"].append(copy.deepcopy(c["stages"][0]))
        c["directories"] = []
        self.assertTrue({"DUPLICATE_ID", "DUPLICATE_PATH", "INCOMPLETE_DIRECTORY_COVERAGE"} <= self.codes(c))

    def test_missing_links_and_unreadable_metadata(self):
        self.policy["stages"]["mr"]["entries"] = {"tables": ["mr/missing.json"], "code": ["missing.py"]}
        (self.root / "mr/run.json").write_bytes(b"\xffnot utf8")
        self.assertTrue({"MISSING_LINK", "UNREADABLE_METADATA"} <= self.codes())

    def test_original_source_bytes_checked_without_decoding(self):
        source = self.base / "opaque.bin"
        source.write_bytes(b"\xff\x00\x80")
        run = {"source_snapshots": {"opaque.bin": {"sha256": nav.digest(source)}}}
        checks = nav.source_checks(run, self.root)
        self.assertEqual(checks[0]["result"], "PASS")
        source.write_bytes(b"changed")
        self.assertEqual(nav.source_checks(run, self.root)[0]["result"], "FAIL")

    def test_readonly_detects_archive_changes_and_render_drift(self):
        nav.build(self.root, self.repo, self.policy, "first")
        (self.root / "old/REPORT.md").write_text("changed", encoding="utf-8")
        (self.root / "navigation/CURRENT.md").write_text("[missing](missing.md)", encoding="utf-8")
        _, issues = nav.readonly_check(self.root, self.repo)
        self.assertTrue({"ARCHIVE_CHANGED_SINCE_SNAPSHOT", "RENDER_DRIFT", "NAVIGATION_BYTES_CHANGED",
                         "BROKEN_RENDERED_LINK"} <= {i["code"] for i in issues})

    def test_build_failure_retained_only_in_snapshot(self):
        with patch.object(nav, "make_catalog", side_effect=ValueError("synthetic detail")):
            with self.assertRaises(ValueError):
                nav.build(self.root, self.repo, self.policy, "failure")
        p = self.root / "navigation/snapshots/failure/INCOMPLETE"
        self.assertIn("synthetic detail", p.read_text(encoding="utf-8"))
        self.assertFalse((p.parent / "COMPLETE").exists())

    def test_artifact_snapshot_is_not_a_stage_seal(self):
        artifact = self.root / "old/REPORT.md"
        run = {"input_manifest": {"path": "archive/old/REPORT.md", "snapshot": {"sha256": nav.digest(artifact)}}}
        self.stage("artifact_consumer", run)
        row = next(r for r in self.catalog()["stages"] if r["path"] == "artifact_consumer")
        self.assertEqual(row["upstream"][0]["seal_result"], "ARTIFACT_NOT_STAGE_SEAL")
        self.assertEqual(row["upstream"][0]["artifact_result"], "PASS")
        self.assertNotIn("MISSING_UPSTREAM_STAGE", self.codes())

    def test_list_checks_are_readable_and_case_not_duplicated(self):
        nav.save_json(self.root / "mr/CHECKS.json", [{"synthetic_check": True}])
        row = next(r for r in self.catalog()["stages"] if r["path"] == "mr")
        checks = [m for m in row["metadata_checks"] if m["path"].lower().endswith("/checks.json")]
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0]["document_type"], "list")
        self.assertEqual(checks[0]["result"], "READABLE")

    def test_batch_pin_and_unsealed_failed_attempt_are_scoped(self):
        self.stage("parent/batch")
        failure = self.root / "parent/INCOMPLETE"
        self.stage("consumer", {"prior": {"path": "archive/parent", "batch_seal_sha256": nav.digest(self.root / "parent/batch/FINAL_HASHES.json")},
            "failed": {"path": "archive/parent", "files": {"INCOMPLETE": nav.digest(failure)}}})
        row = next(r for r in self.catalog()["stages"] if r["path"] == "consumer")
        self.assertEqual(row["upstream"][0]["path"], "parent/batch")
        self.assertEqual(row["upstream"][0]["seal_result"], "PASS")
        self.assertEqual(row["upstream"][1]["seal_result"], "UNSEALED_INCOMPLETE")
        self.assertEqual(row["upstream"][1]["recorded_files_result"], "PASS")
        self.assertFalse(any(c.startswith("UPSTREAM_") for c in self.codes()))

    def test_supporting_evidence_crosses_topic_without_relabeling_angle(self):
        self.policy["stages"]["old"] = {"definition": "I-M", "topic": ["historical_im"],
            "supporting_for": ["finger_mr_score"], "role": "source_cells"}
        text = nav.render(self.catalog(), self.root, self.repo)["navigation/topics/finger_mr_score.md"]
        self.assertIn("old", text)
        self.assertIn("I-M", text)
        self.assertNotIn("MR_IM_CONFUSION", self.codes())

    def test_definition_conflict_and_unsafe_policy_prevent_false_current(self):
        nav.save_json(self.root / "mr/mr_scope.json", {"definition": "I-M"})
        self.assertIn("DEFINITION_EVIDENCE_CONFLICT", self.codes())
        self.policy["topics"]["../escape"] = {"title": "invalid", "definition": "invalid"}
        with self.assertRaises(ValueError):
            nav.build(self.root, self.repo, self.policy, "unsafe")
        self.assertFalse((self.root / "navigation/snapshots/unsafe").exists())

    def test_build_does_not_mutate_reviewed_policy_or_duplicate_figures(self):
        (self.root / "mr/figure.png").write_bytes(b"synthetic opaque asset")
        self.policy["stages"]["mr"]["entries"] = {"figures": ["mr/figure.png"]}
        original = copy.deepcopy(self.policy)
        cat = self.catalog()
        self.assertEqual(self.policy, original)
        row = next(r for r in cat["stages"] if r["path"] == "mr")
        self.assertEqual(row["entries"]["figures"], ["mr/figure.png"])

    def test_cli_build_query_and_readonly_check(self):
        tool = Path(nav.__file__).resolve()
        arguments = ["--root", str(self.root), "--repo", str(self.repo)]
        built = subprocess.run([sys.executable, "-B", str(tool), "build", *arguments,
                                "--policy-stdin", "--snapshot-name", "cli"],
                               input=json.dumps(self.policy, ensure_ascii=True).encode("ascii"), capture_output=True)
        self.assertEqual(built.returncode, 0, built.stdout)
        queried = subprocess.run([sys.executable, "-B", str(tool), "query", *arguments,
                                  "--topic", "finger_mr_score"], capture_output=True)
        self.assertEqual(queried.returncode, 0)
        self.assertIn(b"[analysis; M-R]", queried.stdout)
        checked = subprocess.run([sys.executable, "-B", str(tool), "check", *arguments], capture_output=True)
        self.assertEqual(checked.returncode, 0, checked.stdout)


if __name__ == "__main__":
    unittest.main()
