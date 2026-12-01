"""Independent literal SHA-256 answers and hand-listed process states."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from official_reexport import check_manifest, launch_verdict


class KnownAnswers(unittest.TestCase):
    def test_empty_and_abc(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'empty').write_bytes(b'')
            (Path(d)/'abc').write_bytes(b'abc')
            self.assertEqual(check_manifest(d,{
                'empty':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
                'abc':'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'})['failures'],[])
            (Path(d)/'abc').write_bytes(b'abd')
            self.assertEqual(check_manifest(d,{'abc':'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'})['failures'],[dict(name='abc',reason='hash_mismatch')])

    def test_missing_and_escape(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(check_manifest(d,{'missing':'0'*64})['passed'])
            self.assertEqual(check_manifest(d,{'../outside':'0'*64})['failures'][0]['reason'],'unsafe_path')

    def test_states(self):
        for exited,code,answer in [(True,0,'observed_zero_exit_not_export_success'),
                (True,-1,'observed_nonzero_exit'),(True,None,'exit_code_unknown'),
                (False,0,'still_running_or_exit_unknown'),(False,1,'still_running_or_exit_unknown')]:
            self.assertEqual(launch_verdict(dict(launched=True,has_exited=exited,exit_code=code)),answer)
        self.assertEqual(launch_verdict({}),'not_launched')


if __name__=='__main__': unittest.main()
