"""Synthetic verification entry; no study inputs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "computation_inventory"))
from checks_catalog import SpectralMetrics as KnownAnswers, run_checks

if __name__ == "__main__":
    raise SystemExit(run_checks(KnownAnswers))
