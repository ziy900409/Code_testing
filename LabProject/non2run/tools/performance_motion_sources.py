"""Read-only source gates and motion coverage. No EMG inclusion requirement."""
from collections import Counter
import gc
import math

import numpy as np
import pandas as pd

from asymmetry_exploration import canonical_task, numeric_cell, positive_trial
from asymmetry_exploration_run import sheet_rows, fields
from cortex_staging_exploration import pair_staging_scores
from emg_cohort import FloatC3D
from finger_mr_angle import locate_four
from heading_duration import locate_heading, heading_window
from performance_motion import TASKS, ENDPOINTS, validate_recordings
from reproduction_io import load, source, sha, snapshot, verify_archive
from timing import SampleAxis, interval

LENGTH_SCALES = {'mm': 1., 'cm': 10., 'm': 1000.}


def point_data(path):
    """Existing float C3D reader; packed fourth coordinate is used only for validity."""
    try:
        c = FloatC3D(path)
    except (ValueError, KeyError) as exc:
        # Analog metadata is immaterial here. The established mmap reader also validates
        # EMG channels, so use ezc3d if only that unrelated metadata is unavailable.
        analog_key = isinstance(exc, KeyError) and str(exc.args[0]).startswith('ANALOG:')
        if not analog_key and str(exc) not in ('C3D_CHANNEL_COUNT_DISAGREEMENT', 'C3D_CLOCK_DISAGREEMENT'):
            raise
        import ezc3d
        data = ezc3d.c3d(str(path))
        labels = list(data['parameters']['POINT']['LABELS']['value'])
        units = data['parameters']['POINT']['UNITS']['value']
        fs = float(data['parameters']['POINT']['RATE']['value'][0])
        points = data['data']['points'][:3].transpose(2, 1, 0).copy()
        residual = data['data']['meta_points']['residuals'][0].T.copy()
        if (len(labels) != points.shape[1] or len(units) != 1
                or units[0].strip().lower() not in LENGTH_SCALES
                or fs != float(data['header']['points']['frame_rate'])):
            raise ValueError('POINT_METADATA_UNRESOLVED')
        return points, residual, dict(labels=labels, fs=fs, frames=len(points),
            first_frame=data['header']['points']['first_frame'], source_unit=units[0],
            length_to_mm=LENGTH_SCALES[units[0].strip().lower()],
            residual_policy='ezc3d residual finite and nonnegative; analog metadata not required')
    try:
        labels = sum((c.p.get('POINT:LABELS'+s, []) for s in ('', '2', '3')), [])
        units = c.p['POINT:UNITS']
        if (len(labels) != c.np or len(units) != 1 or units[0].strip().lower() not in LENGTH_SCALES
                or float(c.p['POINT:RATE'][0]) != c.fm):
            raise ValueError('POINT_METADATA_UNRESOLVED')
        points = c.data[:, :4*c.np].reshape(c.frames, c.np, 4).astype(float)
        return points[:, :, :3], points[:, :, 3], dict(labels=labels, fs=float(c.fm),
            frames=c.frames, first_frame=c.first, source_unit=units[0],
            length_to_mm=LENGTH_SCALES[units[0].strip().lower()],
            residual_policy='Raw packed fourth coordinate: finite and nonnegative; not residual magnitude')
    finally:
        c.close()


def verify_reference(root, reference, validation):
    report, independent = source(root, reference), source(root, validation)
    verify_archive(report); verify_archive(independent)
    rr, vr = load(report/'run.json'), load(independent/'run.json')
    if (rr['status'] != 'PASS_SECONDARY_EXPLORATORY_REPORT' or vr['status'] != 'PASS'
            or vr['report'] != reference or vr['report_seal_sha256'] != sha(report/'FINAL_HASHES.json')
            or not all(c['passed'] for c in load(independent/'checks.json'))):
        raise ValueError('REFERENCE_OR_VALIDATION_NOT_ACCEPTED')
    refs = [dict(role='reference', path=reference, seal_sha256=sha(report/'FINAL_HASHES.json')),
            dict(role='validation', path=validation, seal_sha256=sha(independent/'FINAL_HASHES.json'))]
    chain = load(report/'source_chain.json')
    selected = {}
    for role in ('upstream_angles', 'upstream_pairing'):
        hits = [r for r in chain if r['role'] == role]
        if len(hits) != 1: raise ValueError('NONUNIQUE_UPSTREAM_ROLE')
        ref = hits[0]
        path = source(root, ref['path']); verify_archive(path, ref['seal_sha256'])
        selected[role] = path
        refs.append({k:ref[k] for k in ('role', 'path', 'seal_sha256')})
    angle_run = load(selected['upstream_angles']/'run.json')
    pairing_run = load(selected['upstream_pairing']/'run.json')
    if angle_run['definition'] != 'M-R' or pairing_run['trial_policy'] != 'capture':
        raise ValueError('UNACCEPTED_ANGLE_OR_CAPTURE_POLICY')
    return report, selected['upstream_angles'], selected['upstream_pairing'], refs


def source_preflight(root, reference, validation, config, progress=lambda _: None):
    report, angles, pairing, refs = verify_reference(root, reference, validation)
    progress('REFERENCE_SEALS_VERIFIED')
    jobs = [j for j in load(angles/'jobs.json') if j['task'] in TASKS]
    mapping = load(angles/'identity_mapping.json')
    if len(set(mapping.values())) != len(mapping): raise ValueError('IDENTITY_NOT_BIJECTIVE')
    systems = {}
    for j in jobs:
        if j['subject'] in systems and systems[j['subject']] != j['system']:
            raise ValueError('SUBJECT_CROSSES_INSTRUMENTS')
        systems[j['subject']] = j['system']
    fresh = sheet_rows(source(root, 'All_Score.xlsx'))
    if fresh != load(angles/'score_cells.json') or fresh != load(report/'score_cells.json'):
        raise ValueError('SCORE_CELLS_CHANGED_REQUIRES_NEW_PAIRING')
    stage_name = load(angles/'run.json')['staging_workbook']
    staging = sheet_rows(source(root, stage_name))
    if staging != load(angles/'staging_cells.json'):
        raise ValueError('STAGING_CELLS_CHANGED')
    # Only motion, score and staging sources are required in this extension.
    expected = load(angles/'inputs_before.json')
    names = {j['path'] for j in jobs} | {'All_Score.xlsx', stage_name}
    before, revisions = {}, []
    for name in sorted(names):
        now = snapshot(source(root, name))
        old = expected[name]
        if now['sha256'] != old['sha256']:
            allowed = name == 'All_Score.xlsx' and fresh == load(angles/'score_cells.json')
            revisions.append(dict(path=name, old=old, current=now, allowed=allowed))
            if not allowed: raise ValueError('SOURCE_HASH_GATE_FAILURE')
        before[name] = now
    for j in jobs:
        if before[j['path']]['sha256'] != j['sha256']:
            raise ValueError('JOB_MOTION_HASH_CONFLICT')
    scores, endpoint_audit = [], []
    for row in fresh:
        task = canonical_task(row['sheet'])
        if task not in TASKS: continue
        f = fields(row)
        if canonical_task(f['task']) != task or f['subject'] not in mapping:
            raise ValueError('SCORE_IDENTITY_OR_TASK_CONFLICT')
        subject = mapping[f['subject']]
        item = dict(subject=subject, system=systems[subject], task=task, condition=f['mouse'],
                    capture_trial=positive_trial(f['trial']), score_trial=f['trial'],
                    score_grain='recording_trial', score_source=dict(workbook='All_Score.xlsx',
                    sha256=before['All_Score.xlsx']['sha256'], **row))
        for endpoint in ENDPOINTS:
            value = numeric_cell(row['cells'].get(endpoint))
            why = 'VALID'
            if value is None: why = 'MISSING_OR_NONNUMERIC' if endpoint in row['cells'] else 'NOT_AVAILABLE_COLUMN'
            elif endpoint == 'accuracy' and not 0 <= value <= 100: why = 'INVALID_PERCENT_RANGE'
            elif endpoint == 'hittcount' and (value < 0 or value != int(value)): why = 'INVALID_NONNEGATIVE_INTEGER'
            item[endpoint] = value if why == 'VALID' else None
            endpoint_audit.append(dict(subject=subject, task=task, condition=item['condition'],
                capture_trial=item['capture_trial'], endpoint=endpoint, status=why))
        scores.append(item)
    score_frame, score_keys = validate_recordings(pd.DataFrame(scores))
    job_frame, job_keys = validate_recordings(pd.DataFrame(jobs))
    kept_jobs = set(job_frame.job_id)
    # Preserve the source's int/None contract; pandas would turn staging 1/None into 1.0/NaN.
    unique_jobs = [j for j in jobs if j['job_id'] in kept_jobs]
    pairs, failed, unmatched = pair_staging_scores(score_frame.to_dict('records'), unique_jobs, 'capture')
    prior = [p for p in load(pairing/'pairs.json') if p['motion']['task'] in TASKS]
    def fingerprint(pair):
        return (pair['motion']['job_id'], pair['score']['subject'], positive_trial(pair['score']['score_trial']),
                pair['score']['score_source']['sheet'], pair['score']['score_source']['excel_row'])
    if sorted(map(fingerprint, pairs)) != sorted(map(fingerprint, prior)):
        raise ValueError('PAIRING_DIFFERS_FROM_VERIFIED_CAPTURE_POLICY')
    matched = {p['motion']['job_id']:p['score'] for p in pairs}
    if len(matched) != len(pairs): raise ValueError('RECORDING_HAS_MULTIPLE_SCORES')
    angle_rows = load(angles/'trial_angles.json')
    angle_by = {a['trial']:a for a in angle_rows}
    if len(angle_by) != len(angle_rows): raise ValueError('DUPLICATE_PRIOR_ANGLE_TRIAL')
    coverage, recordings = [], []
    for number, j in enumerate(unique_jobs, 1):
        p, r, meta = point_data(source(root, j['path']))
        start, fs, seconds = j['start_1based'], meta['fs'], config['tasks'][j['task']]
        base = dict(j, trial=j['job_id'], analysis_seconds=seconds, **meta)
        lo = int(start)-1
        hi = lo + math.ceil(fs*seconds-1e-8)
        if j['system'] == 'Vicon' and start != 1: raise ValueError('VICON_ORIGIN_CONFLICT')
        base['raw_indices'] = [lo, hi]
        for metric, locator in (('heading_area', locate_heading), ('mr_angle_sd', locate_four)):
            qc = dict(job_id=j['job_id'], subject=j['subject'], task=j['task'], system=j['system'],
                      condition=j['condition'], metric=metric)
            try:
                indices = locator(meta['labels'], j['system'])
                # heading_window is also the four-marker finite/residual/full-window gate.
                w = heading_window(p[:, indices], r[:, indices], fs, start, seconds)
                if metric == 'mr_angle_sd':
                    for a, b in ((0, 1), (2, 3)):
                        if np.any(np.linalg.norm(w['raw'][:, b]-w['raw'][:, a], axis=1) <= 0):
                            raise ValueError('ZERO_RAW_FINGER_VECTOR')
                qc.update(status='READY', marker_indices=indices,
                    marker_labels=[meta['labels'][i] for i in indices], raw_indices=[lo, hi])
                base[metric+'_indices'] = indices
            except ValueError as exc:
                qc.update(status='NOT_AVAILABLE', reason=str(exc))
                base[metric+'_reason'] = str(exc)
            coverage.append(qc)
        prior_angle = angle_by.get(j['job_id'])
        if prior_angle:
            src = prior_angle['motion_source']
            if (src['path'] != j['path'] or src['sha256'] != j['sha256'] or src['fs'] != fs
                    or src['raw_indices'] != [lo, hi] or prior_angle['seconds'] != seconds
                    or any(prior_angle[k] != j[k] for k in ('subject', 'task', 'condition'))
                    or positive_trial(prior_angle['capture_trial']) != positive_trial(j['capture_trial'])
                    or ('mr_angle_sd_indices' in base and src['indices'] != base['mr_angle_sd_indices'])):
                raise ValueError('PRIOR_ANGLE_SOURCE_WINDOW_CONFLICT')
            if (not np.isfinite([prior_angle['mean_angle'], prior_angle['sd_angle']]).all()
                    or not 0 <= prior_angle['mean_angle'] <= 180 or prior_angle['sd_angle'] < 0):
                raise ValueError('PRIOR_ANGLE_SUMMARY_OUTSIDE_DOMAIN')
            base['prior_angle'] = prior_angle
            base['prior_angle_capture_trial_normalization'] = dict(original=prior_angle['capture_trial'],
                canonical=positive_trial(prior_angle['capture_trial']),contract='existing positive_trial')
        s = matched.get(j['job_id'])
        base['score_evidence'] = s
        recordings.append(base)
        del p, r
        gc.collect()
        if number % 25 == 0: progress('MOTION_COVERAGE_CHECKPOINT '+str(number))
    expected_trials, expected_status = {}, []
    for task in TASKS:
        expected_count = 1 if task == 'GridShot' else 3
        ss = score_frame[score_frame.task == task]
        jj = job_frame[job_frame.task == task]
        score_sets = ss.groupby(['subject', 'condition']).capture_trial.agg(set)
        job_counts = jj.groupby(['subject', 'condition']).size()
        confirmed = (set(score_sets.index) == set(job_counts.index)
            and all(x == set(range(1, expected_count+1)) for x in score_sets)
            and all(job_counts == expected_count))
        expected_status.append(dict(task=task, expected_trials=expected_count,
                                    confirmed=confirmed, basis='Original score labels and verified selected motion universe'))
        if not confirmed: raise ValueError('EXPECTED_TRIAL_COUNTS_UNRESOLVED')
        expected_trials[task] = expected_count
    reconstruction_coverage = []
    from performance_occlusion import reconstruction_window
    for j in recordings:
        if j['task'] != 'SmallFlick': continue
        p, r, meta = point_data(source(root,j['path']))
        audit = dict(job_id=j['job_id'], subject=j['subject'], task=j['task'])
        try:
            _, quality, _ = reconstruction_window(p,r,meta['labels'],j['system'],meta['fs'],
                j['start_1based'],20,meta['length_to_mm'])
            audit.update(quality)
        except ValueError as exc:
            audit.update(status='NOT_AVAILABLE',reason=str(exc))
        reconstruction_coverage.append(audit)
    return dict(references=refs, inputs_before=before, source_revisions=revisions,
        score_cells=fresh, staging_cells=staging, identity_mapping=mapping,
        scores=score_frame.to_dict('records'), jobs=recordings, coverage=coverage,
        endpoint_audit=endpoint_audit, score_key_audit=score_keys.to_dict('records'),
        motion_key_audit=job_keys.to_dict('records'), pair_failures=failed, unmatched_motion=unmatched,
        expected_trials=expected_trials, expected_trial_audit=expected_status,
        reconstruction_coverage=reconstruction_coverage)


def verify_unchanged(root, manifest):
    after = {name:snapshot(source(root, name)) for name in manifest['inputs_before']}
    if after != manifest['inputs_before']: raise ValueError('SOURCE_CHANGED_DURING_RUN')
    for ref in manifest['references']:
        verify_archive(source(root, ref['path']), ref['seal_sha256'])
    return after
