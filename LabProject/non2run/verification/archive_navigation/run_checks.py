"""Regenerate only navigation's synthetic engineering acceptance evidence."""
import ast
import json
from pathlib import Path
import sys
import unittest


def main():
    base = Path(__file__).resolve().parents[2]
    suite = unittest.defaultTestLoader.discover(str(base / "tests"), pattern="test_archive_navigation.py")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    paths = [base / "tools/archive_navigation.py", base / "tests/test_archive_navigation.py",
             base / "CATALOG.schema.json", base / "ARCHIVE_NAVIGATION.md", base / "NAVIGATION_HANDOFF.md"]
    utf8 = all("\ufffd" not in p.read_text(encoding="utf-8") for p in paths)
    source = (base / "tools/archive_navigation.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    modules = {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    modules.update(alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
    standard_library_only = modules <= sys.stdlib_module_names | {"__future__"}
    # Actual study paths/identifiers must never be embedded in the new generator or fixtures.
    isolated = all(token not in (source + (base / "tests/test_archive_navigation.py").read_text(encoding="utf-8"))
                   for token in ("01_UR_Lab", "2025_02 Asymmetry", "S01_", "S02_"))
    schema = json.loads((base / "CATALOG.schema.json").read_text(encoding="utf-8"))
    schema_ok = schema["properties"]["schema_version"]["const"] == 1
    passed = result.wasSuccessful() and utf8 and standard_library_only and isolated and schema_ok
    record = {"scope": "synthetic navigation tests and generic engineering files only; real-study observations excluded",
              "tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
              "skipped": len(result.skipped), "utf8": utf8, "stdlib_imports_only": standard_library_only,
              "no_real_paths_or_subject_filenames_in_generator_fixtures": isolated,
              "schema_parsed": schema_ok, "passed": passed}
    (Path(__file__).parent / "ACCEPTANCE.json").write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
