"""Synthetic image-resource forks must not abort a physical-reference inventory."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

UNIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from motion_time_validation_run import contact_sheets
from motion_time_validation import raw_speed, compare
import importlib.util
spec = importlib.util.spec_from_file_location('fs200_validation_checks', UNIT/'verification/motion_time_validation/checks.py')
c = importlib.util.module_from_spec(spec);spec.loader.exec_module(c)


class ReferenceInventory(unittest.TestCase):
    def test_skip_nonimage_resource_fork_keep_good_image(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_image_inventory_') as tmp:
            root = Path(tmp);(root/'photo').mkdir();out = root/'out';out.mkdir()
            (root/'photo/._bad.jpg').write_bytes(b'AppleDouble synthetic non-image')
            Image.new('RGB', (32, 32), 'blue').save(root/'photo/good.jpg')
            contact_sheets(root, out, [dict(path='photo/._bad.jpg', error='UnidentifiedImageError'), dict(path='photo/good.jpg')])
            self.assertTrue((out/'visual_contact_sheet.png').exists())
            import json
            self.assertEqual(len(json.loads((out/'visual_samples.json').read_text())), 1)

    def test_all_unreadable_no_fake_image(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_image_empty_') as tmp:
            root = Path(tmp);out = root/'out';out.mkdir()
            contact_sheets(root, out, [dict(path='photo/._bad.jpg', error='UnidentifiedImageError')])
            self.assertEqual(list(out.iterdir()), [])

    def test_native_200_hz(self):
        p,r,lo,hi = c.fixture(fs=200)
        result = raw_speed(p,r,200,lo,hi,1,c.CONFIG)
        np.testing.assert_allclose(result['speed'][200:-200],10,atol=1e-3)
        self.assertEqual(len(result['speed']),799)
        self.assertEqual(result['raw_indices'],[13,813])
        self.assertAlmostEqual(result['exposure_s'],799/200)
        comparison = compare(result,c.reference(fs=200,lo=lo,hi=hi),c.metadata(fs=200,lo=lo,hi=hi),5,c.CONFIG)
        self.assertEqual(comparison['raw_classification']['false_negative_intervals'],0)
        self.assertEqual(comparison['summary']['moving_intervals'],799)


if __name__ == '__main__':unittest.main()
