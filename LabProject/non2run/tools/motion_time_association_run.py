"""Root entry for the user-authorized exploratory association stage.

Every mode writes one new sealed archive. Method stays PROVISIONAL; researcher
judgement and the final retention decision are never filled here.
"""
import argparse
from pathlib import Path
import shutil
import traceback

from reproduction_io import load, dump, sha, source, verify_archive
from motion_time_robustness_io import archive_dir, save_table, write
from motion_time_association_io import CONFIG, configuration, check_engineering, finish, jsonable
import motion_time_association_sources as sources
import motion_time_association_models as models
import motion_time_association_report as report

PREFLIGHT_STATUS = 'PASS_MOTION_TIME_ASSOCIATION_PREFLIGHT'
ANALYSIS_STATUS = 'MOTION_TIME_ASSOCIATION_ANALYSIS_COMPLETE'
BOUNDARY = dict(method_status='PROVISIONAL', researcher_status_judge=None, retention_final_judgement=None,
    independent_measurement_validated=False, independent_reference_status='NOT_ESTABLISHED',
    score_gate='USER_AUTHORIZED_EXPLORATORY_ONLY')
# Large per-row payloads live in their own files; the manifest keeps the rest.
MANIFEST_OMIT = ('rows', 'recordings')


def preflight(root, out, a, c):
    engineering = Path(a.engineering).absolute()
    verify_archive(engineering)  # explicit INCOMPLETE_ARCHIVE before any hashing
    check_engineering(engineering)
    shutil.copytree(engineering, out/'engineering')
    verify_archive(out/'engineering', sha(engineering/'FINAL_HASHES.json'))
    manifest = sources.source_preflight(root, c, progress=lambda step: print(step, flush=True))
    dump(out/'source_manifest.json', jsonable({k: v for k, v in manifest.items() if k not in MANIFEST_OMIT}))
    save_table(out, 'recordings', jsonable(manifest['recordings']))
    save_table(out, 'rows', jsonable(manifest['rows']))
    dump(out/'references.json', jsonable(manifest['references']))
    return dict(status=PREFLIGHT_STATUS, config_sha256=sha(a.config),
        engineering=dict(original_path=str(engineering), frozen_path='engineering',
            run_sha256=sha(engineering/'run.json'), seal_sha256=sha(engineering/'FINAL_HASHES.json')),
        coverage=manifest['coverage'], pairing_audit=manifest['pairing_audit'],
        source_revisions=len(manifest['source_revisions']), references=len(manifest['references']),
        estimated_new_score_associations=False, **BOUNDARY)


def preflight_input(root, a, c):
    pre = source(root, a.preflight)
    verify_archive(pre, a.preflight_seal)
    run = load(pre/'run.json')
    if run.get('status') != PREFLIGHT_STATUS or load(pre/'analysis_config.json') != c:
        raise ValueError('PREFLIGHT_CONFIG_OR_STATUS_CONFLICT')
    # Code must still equal the engineering-tested sources frozen by preflight.
    check_engineering(pre/'engineering')
    manifest = load(pre/'source_manifest.json')
    sources.verify_unchanged(root, manifest)
    return pre, manifest, load(pre/'rows.json')


def archived_cells(prepared):
    """Cohort membership without duplicating rows; rows.json rebuilds them exactly."""
    cells = []
    for cell in prepared['cells']:
        cells.append(dict({k: v for k, v in cell.items() if k != 'rows'}, n_rows=len(cell['rows'])))
    return cells


def analyze(root, out, a, c):
    pre, manifest, rows = preflight_input(root, a, c)
    prepared = models.prepare_cohorts(rows, c)
    fitted = models.fit_models(prepared, c)
    sensitivity = models.summarize_sensitivity(fitted['models'], c)
    dump(out/'rows.json', rows)
    dump(out/'cohorts.json', jsonable(dict(cells=archived_cells(prepared),
        rows_source='rows.json keyed by job_id, scenario_axis, scenario_id, threshold_mm_s')))
    dump(out/'cohort_audit.json', jsonable(prepared['audit']))
    save_table(out, 'models', jsonable(fitted['models']))
    dump(out/'diagnostics.json', jsonable(fitted['diagnostics']))
    save_table(out, 'sensitivity', jsonable(sensitivity))
    refs = [dict(role='preflight', path=a.preflight, seal_sha256=a.preflight_seal), *manifest['references']]
    if sum(r['role'] == 'preflight' for r in refs) != 1:
        raise ValueError('PREFLIGHT_REFERENCE_NOT_UNIQUE')
    dump(out/'references.json', jsonable(refs))
    facts = report.build_report(out, fitted['models'], fitted['diagnostics'], prepared, sensitivity, manifest, c)
    sources.verify_unchanged(root, manifest)
    verify_archive(pre, a.preflight_seal)
    baseline = [m for m in fitted['models'] if m['scenario_axis'] == 'baseline']
    return dict(status=ANALYSIS_STATUS, preflight=dict(path=a.preflight, seal_sha256=a.preflight_seal),
        counts=dict(rows=len(rows), cohort_cells=len(prepared['cells']), models=len(fitted['models']),
            baseline_models=len(baseline), stress_models=len(fitted['models'])-len(baseline),
            estimated=sum(m['status'] == 'ESTIMATED' for m in fitted['models']),
            estimated_baseline=sum(m['status'] == 'ESTIMATED' for m in baseline),
            diagnostics=len(fitted['diagnostics']), sensitivity=len(sensitivity)),
        families=dict(Score=96, auxiliary=144), facts=facts,
        estimated_new_score_associations=True, association_role='EXPLORATORY_ONLY', **BOUNDARY)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['engineering', 'preflight', 'analyze', 'validate'])
    ap.add_argument('--data-root', type=Path)
    ap.add_argument('--config', type=Path, default=CONFIG)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--engineering', type=Path)
    ap.add_argument('--preflight'); ap.add_argument('--preflight-seal')
    ap.add_argument('--report'); ap.add_argument('--report-seal')
    a = ap.parse_args(argv)
    c = configuration(a.config)
    if a.mode == 'engineering':
        from motion_time_association_engineering import engineering
        return engineering(a.output)
    if a.data_root is None: ap.error('--data-root required')
    if a.mode == 'preflight' and a.engineering is None: ap.error('--engineering required')
    if a.mode == 'analyze' and not (a.preflight and a.preflight_seal): ap.error('--preflight/--preflight-seal required')
    if a.mode == 'validate' and not (a.report and a.report_seal): ap.error('--report/--report-seal required')
    # Resolve both sides: Windows 8.3 short names must not look like escapes.
    root = a.data_root.resolve()
    out = archive_dir(root, a.output.resolve())
    try:
        if a.mode == 'preflight':
            run = preflight(root, out, a, c); options = dict(engineering=out/'engineering')
        elif a.mode == 'analyze':
            run = analyze(root, out, a, c); options = dict(preflight=a.preflight, preflight_seal=a.preflight_seal)
        else:
            from motion_time_association_validate import validate
            run = validate(root, out, a, c); options = dict(report=a.report, report_seal=a.report_seal)
        digest = finish(out, c, run, a.mode, root, **options)
        print(run['status'], digest, flush=True)
    except Exception:
        write(out/'failure.txt', traceback.format_exc())
        print('INCOMPLETE_SEE_NEW_STAGE', flush=True)
        return 2
    # A sealed failing postseal validation is evidence, never a success.
    return 1 if a.mode == 'validate' and run['status'] != 'PASS_MOTION_TIME_ASSOCIATION_POSTSEAL' else 0


if __name__ == '__main__':
    raise SystemExit(main())
