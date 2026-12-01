"""Explicit AST allowlist: pinned pure functions only, no historical module IO."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from history import read, CANDIDATE

HERE = Path(__file__).resolve().parent
ALLOWLIST = {'LabProject/function/Kinematic_function.py': {
    'DefCoordArm', 'DefCoordForearm', 'DefCoordHand', 'transformation_matrix',
    'joint_angle_rot', 'included_angle', 'Rot2EulerAngle'},
    'LabProject/function/EMG_function.py': {'EMG_processing.calculate_moving_stats'}}


def load():
    namespace = {'np': np, 'pd': pd}
    sources = []
    for path, names in ALLOWLIST.items():
        raw, oid = read(path)
        tree = ast.parse(raw.decode('utf-8-sig'))
        nodes = []
        locations = []
        for qualified in sorted(names):
            found = tree.body
            node = None
            for name in qualified.split('.'):
                node = next(n for n in found if isinstance(n, ast.FunctionDef) and n.name == name)
                found = node.body
            # Only these pure numeric functions; imports/top-level statements are excluded.
            assert not any(isinstance(n, (ast.Import, ast.ImportFrom, ast.With, ast.Global)) for n in ast.walk(node))
            calls = sorted({ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)})
            assert not any(any(s in c for s in ['read_', 'write', 'open', 'print', 'exec', 'eval', 'save', 'show']) for c in calls)
            nodes.append(node)
            locations.append(dict(symbol=qualified, line=node.lineno, end_line=node.end_lineno, calls=calls))
        code = compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), '<allowlisted-pinned-pure-functions>', 'exec')
        exec(code, namespace)
        sources.append(dict(path=path, commit=CANDIDATE, blob_hash=oid,
                            sha256=hashlib.sha256(raw).hexdigest(), functions=locations))
    return namespace, sources


def main():
    f, sources = load()
    rows = []
    shoulder, lateral, medial = np.array([[0., 2, 0], [1, 0, 0], [-1, 0, 0]])
    arm = f['DefCoordArm'](shoulder, lateral, medial)
    determinants = []
    for angle in [0, 30, 75]:
        q = Rotation.from_euler('z', angle, degrees=True).as_matrix()
        a = f['DefCoordArm'](*(q @ p + [5, 6, 7] for p in [shoulder, lateral, medial]))
        determinants.append(float(np.linalg.det(a)))
    assert max(abs(v) for v in determinants) < 1e-12
    assert np.linalg.norm(arm @ arm.T - np.eye(3)) > 1
    rows.append(dict(check='arm_rank_defect', passed=True, determinants=determinants,
                     gram_error=float(np.linalg.norm(arm @ arm.T - np.eye(3)))))
    x0, x1, x2, x3 = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 2, 0]])
    old = f['included_angle'](*(p[None] for p in [x0, x1, x2, x3]))
    changed = f['included_angle'](*(p[None] for p in [x0, x1, x2, x3 + [20, 0, 0]]))
    np.testing.assert_allclose(old, [45])
    np.testing.assert_array_equal(old, changed)
    rows.append(dict(check='fourth_point_ignored', passed=True, output_degrees=old.tolist(),
                     fourth_point_changed_output=False, independent_segment_angle_degrees=90))
    p, d = Rotation.from_euler('xy', [[30, 0], [0, 40]], degrees=True).as_matrix()
    zero = f['joint_angle_rot'](p[:, :, None], d[:, :, None], OffsetRotP=p)
    np.testing.assert_array_equal(zero, np.zeros((3, 3, 1)))
    neutral = f['joint_angle_rot'](p[:, :, None], d[:, :, None], OffsetRotP=p, OffsetRotD=d)
    np.testing.assert_allclose(neutral[:, :, 0], np.eye(3), atol=1e-10)
    rows.append(dict(check='proximal_only_offset_returns_zero', passed=True,
                     output_norm=float(np.linalg.norm(zero)), neutral_error=float(np.linalg.norm(neutral[:, :, 0] - np.eye(3)))))
    basis_inputs = np.array([[1., 2, 3], [2, 2, 3], [1, 3, 3]])
    local = f['transformation_matrix'](*basis_inputs, np.array([2., 4, 6]), np.zeros(3), rotation='GCStoLCS')
    restored = f['transformation_matrix'](*basis_inputs, local, np.zeros(3), rotation='LCStoGCS')
    np.testing.assert_array_equal(local, [1, 3, -2])
    np.testing.assert_array_equal(restored, [2, 4, 6])
    rows.append(dict(check='candidate_transform_known_answer', passed=True, local=local.tolist()))
    moving, rms = f['calculate_moving_stats'](np.array([[3.], [4], [0], [12]]), .2, 10, .5)
    np.testing.assert_allclose(moving.to_numpy()[:, 0], [3.5, 2, 6])
    np.testing.assert_allclose(rms.to_numpy()[:, 0], np.sqrt([12.5, 8, 72]))
    rows.append(dict(check='nested_moving_window_definition', passed=True, mean=moving.to_numpy().tolist(), rms=rms.to_numpy().tolist()))
    z30 = Rotation.from_euler('z', 30, degrees=True).as_matrix()
    old_euler = f['Rot2EulerAngle'](z30[:, :, None], 'zyx', Unit='degree')
    np.testing.assert_allclose(old_euler, [[0, 0, 30]], atol=1e-10)
    rows.append(dict(check='candidate_zyx_output_order', passed=True, candidate=old_euler.tolist(),
                     scipy_intrinsic_zyx=Rotation.from_matrix(z30).as_euler('ZYX', degrees=True).tolist(),
                     historical_convention_approved=False))
    result = dict(scope='Candidate behavior only, not corrected implementation or method approval.',
                  historical_module_executed=False, allowlist=sorted(n for v in ALLOWLIST.values() for n in v),
                  sources=sources, checks=rows, all_passed=True,
                  diagnose='Reproduce with deterministic synthetic seams; vary rigid pose / fourth point / offset branch. Nondegenerate geometry and float rounding do not remove arm rank loss; fourth-point overwrite and unset offset branch are directly distinguished. Historical files not patched.')
    (HERE / 'CANDIDATE_CHECKS.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8', newline='\n')
    print('PASS', len(rows), 'pinned pure candidate behavior checks; no historical driver executed.')


if __name__ == '__main__':
    main()
