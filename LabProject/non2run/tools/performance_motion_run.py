"""Append-only P0 source audit and P3 performance/motion analysis in the study tree."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from angle_emg_score import condition_aggregate
from angle_emg_score_run import save, csv
from heading_duration import heading_window, analyse_heading_window
from performance_motion import (TASKS, METRICS, ENDPOINTS, FAMILIES, condition_cells,
    paired_contrast, fit_association, association_set)
from performance_motion_sources import source_preflight, verify_unchanged, point_data
from performance_repeatability import repeatability, sd_contrast
from repro_audit import validate_destination
from reproduction_io import UNIT, load, source, sha, verify_archive, new_archive, seal, provenance

SPEC_ROOT = UNIT/'verification/performance_four_tasks'


def progress(message):
    print(message, flush=True)


def snapshot_code(out):
    (out/'code').mkdir()
    for p in (UNIT/'tools').glob('*.py'):
        shutil.copyfile(p, out/'code'/p.name)
    for unit in ('performance_motion', 'heading_duration', 'performance_contrasts', 'performance_repeatability', 'performance_four_tasks', 'heading_analysis'):
        destination = out/'specifications'/unit
        destination.mkdir(parents=True)
        for p in (UNIT/'verification'/unit).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                target = destination/p.relative_to(UNIT/'verification'/unit)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
    save(out/'code_version.json', provenance())


def preflight(root, out, reference, validation, config, previous_report=None, inventory=None):
    manifest = source_preflight(root, reference, validation, config, progress)
    for role, name, status in (('previous_three_task_delivery', previous_report, 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE'),
                               ('four_task_source_inventory', inventory, 'PASS_FOUR_TASK_SOURCE_INVENTORY')):
        if not name: raise ValueError('FOUR_TASK_PREFLIGHT_REQUIRES_PRIOR_DELIVERY_AND_INVENTORY')
        path = source(root,name); verify_archive(path)
        if load(path/'run.json')['status'] != status: raise ValueError('UNACCEPTED_INCREMENT_REFERENCE')
        manifest['references'].append(dict(role=role,path=name,seal_sha256=sha(path/'FINAL_HASHES.json')))
    save(out/'source_manifest.json', manifest)
    save(out/'analysis_config.json', config)
    for key in ('references', 'source_revisions', 'inputs_before', 'expected_trial_audit',
                'score_cells', 'staging_cells', 'identity_mapping', 'pair_failures', 'unmatched_motion', 'reconstruction_coverage'):
        save(out/(key+'.json'), manifest[key])
    for key in ('coverage', 'endpoint_audit', 'score_key_audit', 'motion_key_audit'):
        csv(out, key+'.csv', pd.DataFrame(manifest[key]))
    csv(out, 'scores.csv', pd.DataFrame(manifest['scores']))
    save(out/'inputs_after.json', verify_unchanged(root, manifest))
    save(out/'run.json', dict(status='PASS_PERFORMANCE_MOTION_PREFLIGHT',
        completed_at=datetime.now(ZoneInfo('Europe/Amsterdam')).isoformat(),
        source_invariance=True, old_archives_invariance=True, estimated_new_associations=False,
        method_judge='PROVISIONAL', expected_trials_confirmed=True,
        independent_validation='PENDING_P4'))
    seal(out)
    progress('P0_SOURCE_AUDIT_SEALED')


def calculate_motion(root, out, manifest):
    results = []
    for number, job in enumerate(manifest['jobs'], 1):
        row = {k:job[k] for k in ('subject', 'system', 'task', 'condition', 'capture_trial',
            'staging_trial', 'job_id', 'trial', 'path', 'sha256', 'fs', 'source_unit',
            'length_to_mm', 'raw_indices', 'start_1based', 'analysis_seconds')}
        evidence = job['score_evidence']
        row['score_source'] = evidence['score_source'] if evidence else None
        row['score_trial'] = evidence['score_trial'] if evidence else None
        row['score_grain'] = 'recording_trial'
        for endpoint in ENDPOINTS:
            row[endpoint] = evidence[endpoint] if evidence else None
        prior = job.get('prior_angle')
        valid_angle = prior is not None and 'mr_angle_sd_indices' in job
        row.update(mr_angle_mean=prior['mean_angle'] if valid_angle else None,
            mr_angle_sd=prior['sd_angle'] if valid_angle else None,
            mr_angle_sd_status='REUSED_VERIFIED_SUMMARY' if valid_angle else 'NOT_AVAILABLE',
            mr_angle_sd_reason=job.get('mr_angle_sd_reason', 'PRIOR_ANGLE_UNAVAILABLE') if not valid_angle else None)
        row['heading_area'] = None
        row['heading_area_status'] = 'NOT_AVAILABLE'
        row['heading_area_reason'] = job.get('heading_area_reason')
        if 'heading_area_indices' in job:
            points, residual, meta = point_data(source(root, job['path']))
            indices = job['heading_area_indices']
            w = heading_window(points[:, indices], residual[:, indices], job['fs'],
                               job['start_1based'], job['analysis_seconds'])
            try:
                r = analyse_heading_window(w, job['length_to_mm'])
            except ValueError as exc:
                row['heading_area_reason'] = str(exc)
            else:
                folder = out/'trials'/job['job_id']; folder.mkdir(parents=True)
                np.savez_compressed(folder/'heading.npz', raw=w['raw'], residuals=w['residuals'],
                    filtered=r['filtered'], heading_xy=r['heading_xy'], heading_theta=r['heading_theta'],
                    raw_indices=w['raw_indices'], filter_sos=r['filter_sos'])
                row.update(heading_area=r['heading_area'], heading_area_status='VALID', heading_area_reason=None)
        results.append(row)
        if number % 25 == 0: progress('MOTION_CALCULATION_CHECKPOINT '+str(number))
    frame = pd.DataFrame(results)
    save(out/'recordings.json', results)
    csv(out, 'recordings.csv', frame)
    return frame


def model_runs(out, frame, config, tasks=TASKS):
    rows, models, sensitivities, exclusions, between = [], [], [], [], []
    for task in tasks:
        task_frame = frame[frame.task == task].copy()
        for endpoint in config['endpoints'][task]:
            for metric in METRICS:
                key = f'{task}_{endpoint}_{metric}'
                model, diagnostic, subset = fit_association(task_frame, endpoint, metric)
                model.update(key=key, task=task)
                folder = out/'models'/key; folder.mkdir(parents=True)
                csv(folder, 'subset.csv', subset)
                csv(folder, 'diagnostics.csv', diagnostic)
                diagnostic_summary = dict(key=key, input_rows=len(task_frame), valid_pairs=len(subset),
                    conditions=subset.condition.value_counts().to_dict(),
                    outcome_min=float(subset[endpoint].min()) if len(subset) else None,
                    outcome_max=float(subset[endpoint].max()) if len(subset) else None,
                    accuracy_at_zero=int((subset[endpoint] == 0).sum()) if endpoint == 'accuracy' else None,
                    accuracy_at_100=int((subset[endpoint] == 100).sum()) if endpoint == 'accuracy' else None)
                model['data_diagnostics'] = diagnostic_summary
                models.append(model)
                for _, r in task_frame[~task_frame.trial.isin(subset.trial)].iterrows():
                    reason = ('MISSING_'+metric.upper() if pd.isna(r[metric]) else
                              'MISSING_'+endpoint.upper() if pd.isna(r[endpoint]) else
                              'PERSON_REQUIRES_TWO_PAIRS_B_AND_NON_B')
                    exclusions.append(dict(key=key, subject=r.subject, trial=r.trial, reason=reason))
                summary = {k:model.get(k) for k in ('key', 'task', 'outcome', 'metric', 'status', 'reason',
                    'family', 'n_observations', 'n_subjects', 'residual_df', 'clusters_df')}
                if model['status'] == 'ESTIMATED':
                    coefficient = model['coefficients'][metric+'_W']
                    summary.update(coefficient)
                    if metric == 'heading_area':
                        summary.update({k+'_per_10_mm2':coefficient[k]*10 for k in
                            ('estimate', 'ci_low', 'ci_high', 'simultaneous_ci_low', 'simultaneous_ci_high')})
                rows.append(summary)
                means = subset.groupby(['subject', 'system'], as_index=False)[[endpoint, metric]].mean()
                means['key'] = key
                between.extend(means.to_dict('records'))
                if len(subset):
                    condition_mean = condition_aggregate(subset, [endpoint, metric])
                    condition_mean['capture_trial'] = 1
                else:
                    condition_mean = subset
                variants = [('unadjusted', subset, False),
                            ('condition_mean_same_set', condition_mean, True)]
                variants += [(system, subset[subset.system == system], True) for system in ('Vicon', 'Cortex')]
                variants += [('leave_out_'+str(s), subset[subset.subject != s], True) for s in sorted(subset.subject.unique())]
                for label, sf, adjusted in variants:
                    sm, sd, ss = fit_association(sf, endpoint, metric, adjusted)
                    sm.update(key=key, task=task, sensitivity=label)
                    sensitivities.append(sm)
    save(out/'models.json', models); save(out/'sensitivities.json', sensitivities)
    csv(out, 'model_summary.csv', pd.DataFrame(rows))
    csv(out, 'exclusions.csv', pd.DataFrame(exclusions))
    csv(out, 'person_means.csv', pd.DataFrame(between))
    return models


def comparisons_and_repeats(out, frame, manifest, config, tasks=TASKS):
    score = pd.DataFrame(manifest['scores'])
    contrasts, repeat_results, repeat_summaries = [], [], []
    for task in tasks:
        for metric in (*config['endpoints'][task], *METRICS):
            data = score if metric in ENDPOINTS else frame
            data = data[data.task == task]
            family = FAMILIES['B1' if metric == 'Score' else 'B2' if metric in ENDPOINTS else 'B3']
            cells = condition_cells(data, metric)
            folder = out/'contrasts'/f'{task}_{metric}'; folder.mkdir(parents=True)
            csv(folder, 'cells.csv', cells)
            for comparator in ('I', 'DA', 'HS'):
                for label, cc in [('all_valid', cells),
                    ('complete_expected_trials', cells[cells.n_trials == manifest['expected_trials'][task]])]:
                    result, pairs = paired_contrast(cc, comparator, family)
                    result.update(task=task, metric=metric, set=label)
                    contrasts.append(result)
                    csv(folder, f'{comparator}_{label}_pairs.csv', pairs)
        for endpoint in ENDPOINTS:
            summary = repeatability(score[score.task == task], endpoint, manifest['expected_trials'])
            repeat_summaries.extend(summary.to_dict('records'))
            folder = out/'repeatability'/f'{task}_{endpoint}'; folder.mkdir(parents=True)
            csv(folder, 'individuals.csv', summary)
            for comparator in ('I', 'DA', 'HS'):
                for complete in (True, False):
                    result, pairs = sd_contrast(summary, comparator, complete)
                    result.update(task=task, endpoint=endpoint)
                    repeat_results.append(result)
                    csv(folder, f'{comparator}_{"complete" if complete else "all_two_or_more"}_pairs.csv', pairs)
    save(out/'contrasts.json', contrasts)
    save(out/'repeatability.json', repeat_summaries)
    save(out/'repeatability_contrasts.json', repeat_results)
    csv(out, 'contrasts.csv', pd.DataFrame(contrasts))
    csv(out, 'repeatability.csv', pd.DataFrame(repeat_summaries))
    csv(out, 'repeatability_contrasts.csv', pd.DataFrame(repeat_results))


def reconstruction_runs(root, out, frame, manifest, config):
    """One fixed SmallFlick sensitivity; identical scores/angles, independent heading sets."""
    from performance_occlusion import reconstruction_window
    folder = out/'m2_reconstruction'; folder.mkdir()
    jobs = [j for j in manifest['jobs'] if j['task'] == 'SmallFlick']
    private_manifest = dict(manifest, jobs=jobs,
        scores=[s for s in manifest['scores'] if s['task'] == 'SmallFlick'])
    changed = frame[frame.task == 'SmallFlick'].copy()
    audits = []
    for job in jobs:
        audit = dict(job_id=job['job_id'], subject=job['subject'], condition=job['condition'])
        p,r,meta = point_data(source(root,job['path']))
        try:
            w, quality, originals = reconstruction_window(p,r,meta['labels'],job['system'],job['fs'],
                job['start_1based'],20,job['length_to_mm'])
            audit.update(quality)
            result = analyse_heading_window(w,job['length_to_mm'])
            trial = folder/'trials'/job['job_id']; trial.mkdir(parents=True)
            np.savez_compressed(trial/'heading.npz',raw=w['raw'],residuals=w['residuals'],
                heading_xy=result['heading_xy'],heading_theta=result['heading_theta'],
                filtered=result['filtered'],filter_sos=result['filter_sos'],**originals)
            ix = changed.index[changed.job_id == job['job_id']]
            changed.loc[ix,'heading_area'] = result['heading_area']
            changed.loc[ix,'heading_area_status'] = quality['status']
            changed.loc[ix,'heading_area_reason'] = None
        except ValueError as exc:
            audit.update(status='NOT_AVAILABLE',reason=str(exc))
            # A failed sensitivity never carries forward an unverified primary heading value.
            ix = changed.index[changed.job_id == job['job_id']]
            changed.loc[ix,'heading_area'] = np.nan
            changed.loc[ix,'heading_area_status'] = 'NOT_AVAILABLE'
            changed.loc[ix,'heading_area_reason'] = str(exc)
        audits.append(audit)
    save(folder/'reconstruction_audit.json',audits)
    csv(folder,'reconstruction_audit.csv',pd.DataFrame(audits))
    save(folder/'source_manifest.json',private_manifest)
    save(folder/'analysis_config.json',config)
    save(folder/'recordings.json',changed.to_dict('records'))
    csv(folder,'recordings.csv',changed)
    model_runs(folder,changed,config,tasks=('SmallFlick',))
    comparisons_and_repeats(folder,changed,private_manifest,config,tasks=('SmallFlick',))
    main = pd.read_csv(out/'model_summary.csv')
    main = main[main.task == 'SmallFlick'].assign(version='primary_no_fill')
    rebuilt = pd.read_csv(folder/'model_summary.csv').assign(version='M2_reconstruction_sensitivity')
    csv(out,'smallflick_version_models.csv',pd.concat([main,rebuilt],ignore_index=True))
    a = pd.read_csv(out/'contrasts.csv'); a = a[a.task == 'SmallFlick'].assign(version='primary_no_fill')
    b = pd.read_csv(folder/'contrasts.csv').assign(version='M2_reconstruction_sensitivity')
    csv(out,'smallflick_version_contrasts.csv',pd.concat([a,b],ignore_index=True))


def analyse(root, out, preflight_name, config, prior_attempt=None):
    upstream = source(root, preflight_name); verify_archive(upstream)
    if load(upstream/'run.json')['status'] != 'PASS_PERFORMANCE_MOTION_PREFLIGHT':
        raise ValueError('P0_NOT_ACCEPTED')
    if load(upstream/'analysis_config.json') != config:
        raise ValueError('FROZEN_CONFIG_CHANGED')
    manifest = load(upstream/'source_manifest.json')
    verify_unchanged(root, manifest)
    save(out/'source_manifest.json', manifest)
    save(out/'analysis_config.json', config)
    save(out/'preflight_reference.json', dict(path=preflight_name, seal_sha256=sha(upstream/'FINAL_HASHES.json')))
    frame = calculate_motion(root, out, manifest)
    model_runs(out, frame, config)
    comparisons_and_repeats(out, frame, manifest, config)
    reconstruction_runs(root,out,frame,manifest,config)
    from performance_motion_validate import validate_results
    checks = validate_results(root, out)
    save(out/'independent_checks.json', checks)
    if not all(c['passed'] for c in checks): raise ValueError('P4_INDEPENDENT_CHECK_FAILURE')
    from performance_motion_report import report
    report(out)
    save(out/'inputs_after.json', verify_unchanged(root, manifest))
    verify_archive(upstream)
    if prior_attempt:
        prior_path = source(root, prior_attempt['path'])
        now = {p.relative_to(prior_path).as_posix():sha(p) for p in prior_path.rglob('*') if p.is_file()}
        if now != prior_attempt['files']: raise ValueError('PRIOR_INCOMPLETE_ATTEMPT_CHANGED')
    save(out/'run.json', dict(status='PERFORMANCE_MOTION_EXPLORATORY_COMPLETE',
        completed_at=datetime.now(ZoneInfo('Europe/Amsterdam')).isoformat(),
        source_invariance=True, old_archives_invariance=True, independent_checks_passed=True,
        method_judge='PROVISIONAL', noninferiority_status='NOT_ASSESSED_NO_MARGIN',
        GridShot_repeatability='NOT_ESTIMABLE_NO_REPEATS'))
    seal(out)
    progress('PERFORMANCE_MOTION_ANALYSIS_SEALED')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preflight', 'analyse'])
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference')
    parser.add_argument('--validation')
    parser.add_argument('--preflight')
    parser.add_argument('--previous-report')
    parser.add_argument('--inventory')
    parser.add_argument('--prior-attempt', help='Preserved INCOMPLETE attempt, provenance only; no numeric reuse')
    args = parser.parse_args(argv)
    if args.mode == 'preflight' and (not args.reference or not args.validation):
        parser.error('preflight requires --reference and --validation')
    if args.mode == 'analyse' and not args.preflight:
        parser.error('analyse requires --preflight')
    root = args.data_root.absolute()
    validate_destination(root, args.output)
    if not args.output.absolute().is_relative_to(root/'6.Reproducibility'):
        parser.error('output must be under study 6.Reproducibility')
    out = new_archive(root, args.output)
    try:
        snapshot_code(out)
        previous = None
        if args.prior_attempt:
            path = source(root, args.prior_attempt)
            if not (path/'INCOMPLETE').is_file(): raise ValueError('PRIOR_ATTEMPT_MUST_REMAIN_INCOMPLETE')
            previous = dict(path=args.prior_attempt, status='INCOMPLETE_NOT_USED_AS_VERIFIED_INPUT',
                files={p.relative_to(path).as_posix():sha(p) for p in path.rglob('*') if p.is_file()})
            save(out/'prior_attempt.json', previous)
        # The skill detector requires psutil, absent in the locked environment. Use the existing
        # Windows resource probe without installing dependencies; process one recording at a time.
        from asymmetry_exploration_run import resources
        resource_record = resources(root)
        resource_record.update(strategy='Sequential point-only copies from memory-mapped C3D; no analog/EMG arrays',
                               gpu='NOT_USED', skill_detector='PSUTIL_UNAVAILABLE_NO_INSTALL')
        save(out/'resources.json', resource_record)
        def quote(value): return "'"+str(value).replace("'", "''")+"'"
        command = '& '+quote(sys.executable)+' -B '+quote(Path(__file__).resolve())+' '+args.mode
        command += ' --data-root '+quote(root)
        command += ' --output (Join-Path '+quote(root)+" '6.Reproducibility/performance_motion_"+args.mode+"_REPLAY_NEW_NAME')"
        for flag in ('reference', 'validation', 'preflight', 'prior_attempt', 'previous_report', 'inventory'):
            if getattr(args, flag): command += ' --'+flag.replace('_','-')+' '+quote(getattr(args, flag))
        (out/'RUN.ps1').write_text('# Choose a new unused output name before running.\n'+command+'\n', encoding='utf-8')
        config = load(SPEC_ROOT/'analysis_config.json')
        if tuple(config['tasks']) != TASKS or config['families'] != FAMILIES:
            raise ValueError('FOUR_TASK_CONFIG_CODE_MISMATCH')
        if args.mode == 'preflight': preflight(root, out, args.reference, args.validation, config, args.previous_report, args.inventory)
        else: analyse(root, out, args.preflight, config, previous)
        return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        progress('INCOMPLETE_SEE_STUDY_STAGE_FAILURE')
        return 2


if __name__ == '__main__': raise SystemExit(main())
