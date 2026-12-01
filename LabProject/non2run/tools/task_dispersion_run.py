"""Read-only C3D inputs; new research stages only. No historical driver imports."""
import argparse
from collections import Counter
import csv
import gc
import hashlib
import inspect
from pathlib import Path
import traceback
import warnings

import ezc3d
import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

from dispersion_plotting import trial_figure, condition_figure, participant_overview
from dispersion_statistics import subject_condition_table, condition_anova, paired_comparisons
from reproduction_io import (REPO, dump, load, new_archive, provenance, seal, sha,
                             snapshot, source, verify_archive, ReproductionError)
from reproduction_synthetic import jsonable
from task_dispersion import marker_window, analyse_window
from timing import SampleAxis, interval, integer

TASKS, CONDITIONS = ('LargeFlick', 'SmallFlick'), ('I', 'B', 'HS', 'DA')
VICON_ROLE_NAMES = {'M2': 'MOS2', 'R.M.Finger1': 'RMD1'}


def historical_config():
    return dict(method='historical_definition_20s', seconds=20,
        filter=dict(order=2, cutoff_hz=10 / .802, padtype='odd', padlen=9),
        ellipse=dict(area_factor=5.99, radius_factor=2.45),
        correction='auto', confidence=.95, adjustment='bonferroni', family_size=6,
        identity_basis='Researcher confirmed each source directory is a different subject.',
        start_basis=dict(Vicon='First data sample, researcher confirmed.', Cortex='Unique staging start - 1.'),
        inclusion='All Vicon primary target task files and all Cortex target files uniquely referenced by staging. Other recorded candidates remain listed; never quality-selected.',
        limits=['Recovered software versions; original runtime unknown.',
                'Historical coefficients and current Pingouin defaults retained; not global method judge approval.',
                'No automatic deletion/imputation or subject exclusion.',
                'Two separate six-comparison families; omnibus p values not corrected across tasks.'])


def read_markers(path, indices):
    c = ezc3d.c3d(str(path))
    points = c['data']['points'][:3, indices, :].transpose(2, 1, 0).copy()
    residuals = c['data']['meta_points']['residuals'][0, indices, :].T.copy()
    return points, residuals


def prepare_manifest(root, cohort, out):
    old = load(cohort)
    cases, inputs = [], {}
    for original in old['jobs']:
        if original['task'] not in TASKS:
            continue
        case = dict(job_id=original['job_id'], subject=original['source_identity'],
                    system=original['system'], task=original['task'], condition=original['condition'],
                    capture_trial=original['capture_trial'], staging_trial=original['staging_trial'],
                    trial=original['job_id'],
                    selected=original['system']=='Vicon' or bool(original['staging_links']), original=original)
        motion = [s for s in original['sources'] if s['role'] == 'motion']
        try:
            if len(motion) != 1:
                raise ReproductionError('MOTION_SOURCE_AMBIGUOUS')
            name = motion[0]['path']
            case['path'] = name
            p = source(root, name)
            inputs[name] = snapshot(p)
            case['sha256'] = inputs[name]['sha256']
            if case['sha256'] != motion[0]['sha256']:
                raise ReproductionError('BASELINE_INPUT_HASH_CHANGED')
            if original['system'] == 'Vicon':
                start = 1
            else:
                links = original['staging_links']
                if not links:
                    case.update(status='NOT_SELECTED_HISTORICAL_STAGING_SET', reason='No staging reference; candidate retained, no new trial inferred.')
                    cases.append(case)
                    continue
                if len(links) != 1 or links[0]['start_valid'] != 'True':
                    raise ReproductionError('STAGING_START_AMBIGUOUS_OR_INVALID')
                start = integer(float(links[0]['start_frame']))
            case['selected'] = True
            if case['condition'] not in CONDITIONS:
                raise ReproductionError('CONDITION_UNRESOLVED')
            c = ezc3d.c3d(str(p))
            labels = list(c['parameters']['POINT']['LABELS']['value'])
            units = list(c['parameters']['POINT']['UNITS']['value'])
            fs = float(c['header']['points']['frame_rate'])
            parameter_fs = float(c['parameters']['POINT']['RATE']['value'][0])
            count = c['data']['points'].shape[2]
            if fs != parameter_fs or len(units) != 1 or not units[0].strip():
                raise ReproductionError('UNIT_OR_RATE_UNRESOLVED')
            roles = {}
            for role in ('M2', 'R.M.Finger1'):
                allowed = {role, VICON_ROLE_NAMES[role]} if case['system']=='Vicon' else {role}
                found = [i for i, label in enumerate(labels) if label.split(':')[-1] in allowed]
                if len(found) != 1:
                    raise ReproductionError('MARKER_LABEL_ABSENT_OR_AMBIGUOUS')
                roles[role] = found[0]
            bounds = interval(SampleAxis(fs, count), (start - 1) / fs, (start - 1) / fs + 20)
            residual_shape = list(c['data']['meta_points']['residuals'].shape)
            case.update(start_1based=start, fs=fs, unit=units[0], count=count,
                header_first_frame=c['header']['points']['first_frame'], raw_indices=list(bounds),
                marker_indices=list(roles.values()), marker_labels=[labels[i] for i in roles.values()],
                residual_shape=residual_shape, status='READY',
                mapping_rule='Unique exact nominal name; Vicon additionally uses fixed candidate MOS2/RMD1 mapping. No substring replacement.')
            del c
        except Exception as exc:
            case.update(status='PREFLIGHT_FAILED', reason=getattr(exc, 'code', 'SOURCE_HEADER_WINDOW_FAILURE'),
                        detail=traceback.format_exc())
        cases.append(case)
        gc.collect()
    # Never average two recordings with the same retained capture identity silently.
    groups = Counter((c['subject'], c['task'], c['condition'], c['capture_trial']) for c in cases if c['selected'])
    for c in cases:
        if c['selected'] and groups[(c['subject'], c['task'], c['condition'], c['capture_trial'])] > 1:
            c.update(status='PREFLIGHT_FAILED', reason='DUPLICATE_CAPTURE_IDENTITY')
    audit = root / '6.Reproducibility/audit_20261130_02/staging_links.csv'
    with audit.open(encoding='utf-8-sig', newline='') as stream:
        stage_rows = list(csv.DictReader(stream))
    represented = {(c['subject'], row['staging_row']) for c in cases for row in c['original']['staging_links']}
    for row in stage_rows:
        if row['task'] in TASKS and row['is_task']=='True' and (row['canonical_id'], row['staging_row']) not in represented:
            key = row['canonical_id'] + ':' + row['staging_row']
            cases.append(dict(job_id='absent_' + hashlib.sha256(key.encode()).hexdigest()[:20],
                subject=row['canonical_id'], system='Cortex', task=row['task'], condition=row['mouse'],
                capture_trial=row['capture_trial'], staging_trial=row['staging_trial'], trial=key,
                selected=True, status='PREFLIGHT_FAILED', reason='STAGING_SOURCE_NOT_IN_RAW_MANIFEST', original_staging=row))
    result = dict(schema_version=1, config=historical_config(), source_identities=old['source_identities'],
        subjects=sorted(i['canonical_id'] for i in old['source_identities']), cases=jsonable(cases),
        prior_cohort=dict(path=cohort.relative_to(root).as_posix(), sha256=sha(cohort)),
        identity_confirmation='Researcher confirmed all twelve directory identities are distinct subjects.')
    dump(out / 'manifest.json', result)
    dump(out / 'inputs_before.json', inputs)
    return result, inputs


def save_table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def calculate(root, manifest, out):
    config = manifest['config']
    if config != historical_config():
        raise ReproductionError('METHOD_CONFIG_DIFFERS_FROM_FIXED_PROTOCOL')
    outcomes, metrics, overviews = [], [], {}
    for number, case in enumerate(manifest['cases'], 1):
        record = dict(case)
        if case['status'] != 'READY':
            outcomes.append(record)
            continue
        try:
            p = source(root, case['path'])
            if sha(p) != case['sha256']:
                raise ReproductionError('INPUT_HASH_CHANGED')
            points, residuals = read_markers(p, case['marker_indices'])
            window = marker_window(points, residuals, case['fs'], case['start_1based'], config['seconds'])
            result = analyse_window(window, case['fs'], config['filter'], config['ellipse'])
            folder = out / 'trials' / case['job_id']
            folder.mkdir(parents=True, exist_ok=False)
            np.savez_compressed(folder / 'intermediates.npz', raw=result['raw'], filtered=result['filtered'],
                relative_xyz=result['relative_xyz'], xy=result['xy'], times=window['times'], residuals=window['residuals'],
                filter_sos=result['filter_sos'], vertices=result['geometry']['vertices'])
            metric = dict(subject=case['subject'], system=case['system'], task=case['task'], condition=case['condition'],
                trial=case['trial'], capture_trial=case['capture_trial'], staging_trial=case['staging_trial'],
                metric='historical_ellipse_area', unit=case['unit'] + '^2', method=config['method'],
                value=result['reported_area'], geometric_area=result['geometric_area'],
                axis_ratio_diagnostic=result['axis_ratio_diagnostic'], status='SUCCESS',
                n_samples=len(result['xy']), raw_indices=window['raw_indices'],
                lineage=dict(path=case['path'], sha256=case['sha256'], labels=case['marker_labels'],
                             indices=case['marker_indices'], fs=case['fs'], start_1based=case['start_1based']))
            dump(folder / 'metric.json', jsonable(metric))
            fig = trial_figure(result, f'{case["task"]} / {case["condition"]} / {case["trial"]}', case['unit'])
            fig.savefig(folder / 'ellipse.png', dpi=150)
            fig.savefig(folder / 'ellipse.pdf')
            fig.clear()
            metrics.append(metric)
            # Only geometry retained for shared-scale overviews, not every intermediate array.
            overviews.setdefault((case['subject'], case['task'], case['unit']), []).append(
                dict(condition=case['condition'], result=dict(geometry=result['geometry'])))
            record.update(status='SUCCESS', metric_path=(folder / 'metric.json').relative_to(out).as_posix())
        except Exception as exc:
            record.update(status='CALCULATION_FAILED', reason=getattr(exc, 'code', 'CALCULATION_EXCEPTION'),
                          detail=traceback.format_exc())
        outcomes.append(record)
        if number % 24 == 0:
            print('TRIAL_STATUS_CHECKPOINT', flush=True)
    dump(out / 'jobs.json', jsonable(outcomes))
    dump(out / 'trial_metrics.json', jsonable(metrics))
    save_table(out / 'trial_metrics.csv', [dict(r, lineage=str(r['lineage']), raw_indices=str(r['raw_indices'])) for r in metrics])
    overview_folder = out / 'overviews'
    overview_folder.mkdir()
    for (subject, task, unit), items in overviews.items():
        name = hashlib.sha256((subject + task).encode('utf-8')).hexdigest()[:20]
        fig = participant_overview(items, task, unit)
        fig.savefig(overview_folder / (name + '.pdf'))
        fig.clear()
    analyses = []
    for task in TASKS:
        expected_cases = [c for c in manifest['cases'] if c['task'] == task and c['selected']]
        actual = [r for r in metrics if r['task'] == task]
        analysis = dict(task=task, included_subjects=[], included_trials=[], status='NOT_EXECUTED')
        try:
            if {c['subject'] for c in expected_cases} != set(manifest['subjects']):
                raise ReproductionError('MISSING_EXPECTED_SUBJECT_SOURCES')
            table = subject_condition_table(actual, expected_cases)
            if set(table['subjects']) != set(manifest['subjects']):
                raise ReproductionError('INCOMPLETE_TWELVE_SUBJECT_SET')
            folder = out / task
            folder.mkdir()
            dump(folder / 'subject_condition.json', jsonable(table))
            save_table(folder / 'subject_condition.csv', table['lineage'])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                aov = condition_anova(table['matrix'], table['conditions'], config['correction'])
                contrasts = paired_comparisons(table['matrix'], table['conditions'], config['confidence'],
                                              config['adjustment'], config['family_size'])
                frame = pd.DataFrame(table['matrix'], columns=table['conditions']).assign(subject=table['subjects'])
                long = frame.melt(id_vars='subject', var_name='condition', value_name='value')
                historical_pairs = pg.pairwise_tests(data=long, dv='value', within='condition', subject='subject', padjust='bonf')
            dump(folder / 'anova.json', aov)
            dump(folder / 'contrasts.json', contrasts)
            historical_pairs.to_csv(folder / 'historical_pairwise.csv', index=False, encoding='utf-8-sig')
            dump(folder / 'warnings.json', [str(w.message) for w in caught])
            residual = table['matrix'] - table['matrix'].mean(axis=1, keepdims=True) - table['matrix'].mean(axis=0) + table['matrix'].mean()
            np.save(folder / 'additive_residuals.npy', residual)
            from itertools import combinations
            diagnostics = []
            for a, b in combinations(range(4), 2):
                shapiro = stats.shapiro(table['matrix'][:, a] - table['matrix'][:, b])
                diagnostics.append(dict(A=table['conditions'][a], B=table['conditions'][b],
                                        W=float(shapiro.statistic), p=float(shapiro.pvalue)))
            dump(folder / 'assumption_checks.json', dict(paired_difference_shapiro=diagnostics,
                interpretation='Diagnostic tests on paired subject differences, not pooled time samples. No outcome-driven model substitution. Sphericity and epsilon retained in ANOVA table.'))
            unit = actual[0]['unit'].removesuffix('^2')
            fig = condition_figure(table, task, unit)
            fig.savefig(folder / 'paired_conditions.pdf')
            fig.savefig(folder / 'paired_conditions.png', dpi=180)
            fig.clear()
            analysis.update(status='SUCCESS_HISTORICAL_DEFINITION', included_subjects=table['subjects'],
                            included_trials=[r['trial'] for r in actual], anova=aov, contrasts=contrasts)
        except Exception as exc:
            analysis.update(status='STATISTICS_BLOCKED', reason=getattr(exc, 'code', 'STATISTICS_EXCEPTION'),
                            detail=traceback.format_exc())
        analyses.append(analysis)
    dump(out / 'statistics.json', analyses)
    return outcomes, analyses


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('preflight', 'run'))
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--prior-stage', type=Path)
    p.add_argument('--prior-seal-sha256')
    a = p.parse_args(argv)
    root = a.data_root.absolute()
    try:
        if root.resolve().is_relative_to(REPO) or REPO.is_relative_to(root.resolve()):
            raise ReproductionError('SEPARATE_RESEARCH_ROOT_REQUIRED')
        mp = source(root, str(a.manifest.absolute().relative_to(root)))
        out = new_archive(root, a.output)
    except Exception:
        print('REJECTED_BEFORE_START')
        return 2
    try:
        before = provenance()
        prior = None
        if a.prior_stage:
            prior_path = source(root, str(a.prior_stage.absolute().relative_to(root)))
            if not a.prior_seal_sha256:
                raise ReproductionError('PINNED_PRIOR_SEAL_REQUIRED')
            verify_archive(prior_path, a.prior_seal_sha256)
            prior = dict(path=prior_path.relative_to(root).as_posix(), seal_sha256=a.prior_seal_sha256)
        input_manifest = snapshot(mp)
        dump(out / 'software.json', dict(provenance=before, runner_sha256=sha(Path(__file__)),
             rm_signature=str(inspect.signature(pg.rm_anova)), pairwise_signature=str(inspect.signature(pg.pairwise_tests))))
        if a.action == 'preflight':
            manifest, inputs = prepare_manifest(root, mp, out)
            statuses = Counter(c['status'] for c in manifest['cases'])
            results = []
        else:
            verify_archive(mp.parent)
            manifest = load(mp)
            inputs = {c['path']: snapshot(source(root, c['path'])) for c in manifest['cases'] if 'path' in c}
            jobs, results = calculate(root, manifest, out)
            statuses = Counter(c['status'] for c in jobs)
        after = {name: snapshot(source(root, name)) for name in inputs}
        if after != inputs or snapshot(mp) != input_manifest or provenance()['tools'] != before['tools']:
            raise ReproductionError('SOURCE_OR_TOOL_CHANGED_DURING_RUN')
        dump(out / 'inputs_after.json', after)
        dump(out / 'run.json', dict(action=a.action, config=manifest['config'],
            input_manifest=dict(path=mp.relative_to(root).as_posix(), snapshot=input_manifest),
            provenance=before, input_snapshots=inputs, job_counts=dict(statuses),
            status='PREFLIGHT_COMPLETE' if a.action == 'preflight' else 'RESULTS_COMPLETE' if all(r['status']=='SUCCESS_HISTORICAL_DEFINITION' for r in results) else 'PARTIAL_STATISTICS_BLOCKED',
            science_executed=a.action=='run', original_sources_unchanged=True, prior_stage=prior,
            method_judge='PROVISIONAL_HISTORICAL_REPRODUCTION'))
        seal(out)
        print('STAGE_SEALED_' + ('PREFLIGHT_COMPLETE' if a.action == 'preflight' else 'RESULTS_RECORDED'))
        return 0
    except Exception:
        (out / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_STAGE')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
