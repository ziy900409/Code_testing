"""Repository wrapper uses the same root IO acceptance cases."""
import importlib.util
from pathlib import Path
import unittest
p=Path(__file__).resolve().parents[1]/'verification/motion_time_robustness/io_engineering/checks.py'
s=importlib.util.spec_from_file_location('robustness_root_io_checks',p)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
RootIOChecks=m.RootIOChecks

if __name__=='__main__':unittest.main(verbosity=2)
