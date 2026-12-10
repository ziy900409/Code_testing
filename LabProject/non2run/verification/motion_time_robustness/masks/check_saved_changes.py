"""Purely synthetic integration checks for preserved rule-change masks and graph oracle."""
import importlib.util
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np

UNIT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(UNIT/'tools'))
from motion_time_robustness_io import configuration, sources
from motion_time_robustness_run import primary
from motion_time_robustness_masks import segment_overlap_graph
from motion_time_robustness_validate import graph_oracle, primary_check, same

spec = importlib.util.spec_from_file_location('saved_changes_synthetic_fixture', Path(__file__).resolve().parents[1]/'io_fixture.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


class SavedChanges(unittest.TestCase):
    def test_primary_saves_all_change_masks_and_independent_check_rejects_corruption(self):
        with tempfile.TemporaryDirectory(prefix='robustness_saved_changes_') as tmp:
            root = Path(tmp)
            config, rows = fixture.build(root, configuration())
            upstream = sources(root, config)['speed_report']
            out = root/'synthetic_primary'
            out.mkdir()
            with redirect_stdout(io.StringIO()):primary(root, out, None, config, rows, upstream)
            primary_check(out, rows, config, upstream)
            path = out/'trials'/rows[0]['job_id']/'masks.npz'
            with np.load(path, allow_pickle=False) as z:
                arrays = {key:z[key].copy() for key in z.files}
            names = arrays['names'].tolist()
            self.assertEqual(len(names), 132)
            for threshold in config['baseline']['thresholds_mm_s']:
                for kind in ('added_by_gap', 'removed_after_minimum', 'added_then_removed'):
                    self.assertIn(f'T{threshold:g}_{kind}', names)
            arrays['packed'][names.index('T1_added_by_gap'), 0] ^= np.uint8(1)
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(AssertionError, 'CHANGE_PACKED'):
                primary_check(out, rows, config, upstream)

    def test_overlap_oracle_matches_complete_components_after_edge_indexing(self):
        for n in (1000, 10000):
            a = (np.arange(n) % 2 == 0)
            b = (np.arange(n) % 3 == 0)
            started = perf_counter()
            result = graph_oracle(a.tolist(), b.tolist(), 100., 13)
            elapsed = perf_counter()-started
            same(result, segment_overlap_graph(a, b, 100., 13), 'INDEXED_GRAPH_ORACLE')
            print('SYNTHETIC_GRAPH_ORACLE', n, len(result['components']), elapsed)


if __name__ == '__main__':unittest.main(verbosity=2)
