"""Read-only inventory before the four-task specification; private output only in study tree."""
import argparse
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import load, source, sha, snapshot, verify_archive, new_archive, seal, dump
from performance_motion_sources import verify_reference, point_data
from asymmetry_exploration_run import sheet_rows, fields, resources
from asymmetry_exploration import canonical_task
from heading_duration import locate_heading, heading_window
from finger_mr_angle import locate_four


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--previous-report', required=True)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    root = a.data_root.absolute()
    if not a.output.absolute().is_relative_to(root/'6.Reproducibility'):
        raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    out = new_archive(root, a.output)
    try:
        old = source(root, a.previous_report)
        verify_archive(old)
        assert load(old/'run.json')['status'] == 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE'
        refs = load(old/'source_manifest.json')['references']
        paths = {r['role']:r['path'] for r in refs}
        report, angles, pairing, references = verify_reference(root, paths['reference'], paths['validation'])
        cells = sheet_rows(source(root, 'All_Score.xlsx'))
        assert cells == load(angles/'score_cells.json') == load(report/'score_cells.json')
        jobs = load(angles/'jobs.json')
        tasks = ('LargeFlick', 'SmallFlick', 'SmallTrack', 'GridShot')
        selected = [j for j in jobs if j['task'] in tasks]
        before = {j['path']:snapshot(source(root,j['path'])) for j in selected}
        assert all(before[j['path']]['sha256'] == j['sha256'] for j in selected)
        rows = []
        for j in selected:
            if j['task'] != 'SmallFlick': continue
            points, residual, meta = point_data(source(root,j['path']))
            entry = dict(job_id=j['job_id'], system=j['system'], condition=j['condition'])
            for name, locator in (('heading', locate_heading), ('angle', locate_four)):
                try:
                    ix = locator(meta['labels'],j['system'])
                    heading_window(points[:,ix], residual[:,ix],meta['fs'],j['start_1based'],20)
                    entry[name] = 'READY'
                except ValueError as exc: entry[name] = str(exc)
            rows.append(entry)
        dump(out/'inventory.json',dict(motion_counts=dict(Counter(j['task'] for j in selected)),
            score_counts=dict(Counter(canonical_task(r['sheet']) for r in cells)),
            smallflick_columns=sorted({k for r in cells if canonical_task(r['sheet']) == 'SmallFlick' for k in r['cells']}),
            smallflick_coverage=rows, new_associations_estimated=False))
        dump(out/'references.json',references)
        dump(out/'previous_delivery.json',dict(path=a.previous_report,seal_sha256=sha(old/'FINAL_HASHES.json')))
        dump(out/'inputs_before.json',before)
        dump(out/'resources.json',resources(root))
        dump(out/'initial_repo_hashes.json',{p.relative_to(UNIT).as_posix():sha(p)
            for d in ('tools','tests','verification') for p in (UNIT/d).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts})
        assert before == {name:snapshot(source(root,name)) for name in before}
        verify_archive(old); verify_archive(angles); verify_archive(pairing)
        dump(out/'run.json',dict(status='PASS_FOUR_TASK_SOURCE_INVENTORY',new_associations_estimated=False))
        seal(out)
        print('FOUR_TASK_SOURCE_INVENTORY_SEALED')
    except Exception:
        import traceback
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('INCOMPLETE_SEE_STUDY_INVENTORY')
        return 2
    return 0


if __name__ == '__main__': raise SystemExit(main())
