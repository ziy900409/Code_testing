"""Synthetic verification entry; no study inputs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "computation_inventory"))
import json
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from impact_catalog import impact

def build():
    return impact("kinematic_angles")

if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
