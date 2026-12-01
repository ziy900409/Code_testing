"""Synthetic verification entry; no study inputs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "computation_inventory"))
from inputs_catalog import build as _build

def build():
    return _build("spectral_metrics")
