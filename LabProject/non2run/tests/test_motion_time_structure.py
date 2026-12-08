"""Expose the new synthetic acceptance suite to the repository test runner."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verification/motion_time_structure'))
from checks import KnownAnswers, SignalChecks, ModelChecks
