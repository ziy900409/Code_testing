"""Synthetic channel labels: documentary mismatch never silently accepted."""
from pathlib import Path
import sys
import tempfile
import unittest

import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from emg_cohort import MUSCLES, CSV_NAMES, PREFIXES
from emg_condition_run import sensor_mapping


class TestDocumentMapping(unittest.TestCase):
    def test_numeric_variant_requires_explicit_confirmation(self):
        with tempfile.TemporaryDirectory(prefix='synthetic_sensor_') as tmp:
            folder = Path(tmp)
            w = openpyxl.Workbook()
            s = w.active
            s.title = 'Sensor Name'
            s.append(['黏貼肌肉位置', 'Vicon', 'Cortex'])
            rows = []
            for i, (muscle, prefix, cortex) in enumerate(zip(MUSCLES, PREFIXES, CSV_NAMES), 10):
                name = prefix+'.IM EMG'+str(i)
                s.append(['合成位置', name, cortex])
                for system, header in [('Vicon', name), ('Cortex', cortex)]:
                    rows.append(dict(subject='synthetic-'+system, system=system, muscle=muscle,
                                     raw_channel=header, status='VALID_RAW_AMPLITUDE'))
            p = folder/'synthetic.xlsx'
            w.save(p)
            w.close()
            frame = pd.DataFrame(rows)
            frame.loc[0, 'raw_channel'] = PREFIXES[0]+'.IM EMG9'
            with self.assertRaisesRegex(ValueError, 'DIFFERS'):
                sensor_mapping(p, frame, folder)
            result = sensor_mapping(p, frame, folder, True)
            self.assertEqual(len(result), 16)
            self.assertEqual(result.mapping_status.str.startswith('RESEARCHER_CONFIRMED').sum(), 1)
            frame.loc[0, 'raw_channel'] = 'Different.IM EMG9'
            with self.assertRaisesRegex(ValueError, 'DIFFERS'):
                sensor_mapping(p, frame, folder, True)


if __name__ == '__main__':
    unittest.main()
