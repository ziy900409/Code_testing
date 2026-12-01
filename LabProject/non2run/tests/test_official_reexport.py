import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from official_reexport import check_manifest, launch_verdict


class EvidenceTests(unittest.TestCase):
    def test_symlink_is_rejected_without_windows_link_privilege(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d).resolve()/'a'; path.write_bytes(b'abc')
            with patch.object(Path,'is_symlink',lambda p: p==path):
                self.assertEqual(check_manifest(d,{'a':hashlib.sha256(b'abc').hexdigest()})['failures'],
                                 [dict(name='a',reason='unsafe_path')])

    def test_hash_and_missing_are_distinct(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'a'; path.write_bytes(b'abc')
            self.assertTrue(check_manifest(d,{'a':hashlib.sha256(b'abc').hexdigest()})['passed'])
            self.assertFalse(check_manifest(d,{'a':hashlib.sha256(b'abd').hexdigest()})['passed'])
            self.assertEqual(check_manifest(d,{'missing':'0'*64})['failures'],[dict(name='missing',reason='missing')])

    def test_manifest_rejects_escape_and_absolute(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ['../a','sub/../../a','C:/a','C:a','//server/share/a']:
                result=check_manifest(d,{name:'0'*64})
                self.assertEqual(result['failures'],[dict(name=name,reason='unsafe_path')])

    def test_exit_observation_is_not_export_success(self):
        self.assertEqual(launch_verdict(dict(launched=True,has_exited=True,exit_code=5)),'observed_nonzero_exit')
        self.assertEqual(launch_verdict(dict(launched=True,has_exited=True,exit_code=0)),'observed_zero_exit_not_export_success')
        self.assertEqual(launch_verdict(dict(launched=True,has_exited=False,exit_code=5)),'still_running_or_exit_unknown')
        self.assertEqual(launch_verdict(dict(launched=True,has_exited=True,exit_code=None)),'exit_code_unknown')
        self.assertEqual(launch_verdict(dict(launched=False,has_exited=True,exit_code=5)),'not_launched')


if __name__=='__main__': unittest.main()
