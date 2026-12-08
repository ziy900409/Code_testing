"""Append-only, motion-only feasibility run. Real Score associations stay gated."""
import argparse
from collections import Counter
import ctypes
from datetime import datetime
import html
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd
from scipy import signal

from reproduction_io import (UNIT, load, dump, source, sha, verify_archive,
                             new_archive, seal, provenance, snapshot)
from performance_motion_sources import point_data, verify_unchanged
from motion_time_structure import locate_mouse, marker_speed, summarize, score_model

SPEC = UNIT/'verification/motion_time_structure'


def write_csv(out, name, rows):
    pd.DataFrame(rows).to_csv(out/name, index=False, encoding='utf-8-sig')


def resources():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
            *[(name, ctypes.c_ulonglong) for name in ('total', 'available', 'page', 'availpage', 'virtual', 'availvirtual', 'extended')]]
    memory = Memory(); memory.length = ctypes.sizeof(memory)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) if sys.platform == 'win32' else False
    return dict(cpu_logical=os.cpu_count(), memory_available_bytes=memory.available if ok else None,
        disk_free_bytes=shutil.disk_usage(UNIT).free, strategy='Sequential recording-wise CPU; no dependency changes',
        detector_fallback='Skill detector psutil unavailable; stdlib Windows memory API')


def verify_chain(root, delivery_name, delivery_seal):
    delivery = source(root, delivery_name)
    verify_archive(delivery, delivery_seal)
    dr = load(delivery/'run.json')
    assert dr['status'] == 'PASS_FOUR_TASK_DELIVERY'
    refs = load(delivery/'references.json')
    by = {r['role']:r for r in refs}
    assert len(by) == len(refs)
    for r in refs:
        verify_archive(source(root, r['path']), r['seal_sha256'])
    assert dr['report'] == by['report']['path'] and dr['validation'] == by['validation']['path']
    report, valid = source(root, by['report']['path']), source(root, by['validation']['path'])
    vr = load(valid/'run.json')
    assert vr['status'] == 'PASS' and vr['report_seal_sha256'] == sha(report/'FINAL_HASHES.json')
    assert all(c['passed'] and not c.get('error', False) for c in load(valid/'checks.json'))
    numeric = source(root, by['previous_four_task']['path'])
    nv = source(root, by['previous_validation']['path'])
    assert load(numeric/'run.json')['status'] == 'PERFORMANCE_MOTION_EXPLORATORY_COMPLETE'
    assert load(nv/'run.json')['status'] == 'PASS'
    assert load(nv/'run.json')['report_seal_sha256'] == sha(numeric/'FINAL_HASHES.json')
    assert all(c['passed'] and not c.get('error', False) for c in load(nv/'checks.json'))
    reuse = load(report/'numeric_reuse.json')
    assert any(r['path'] == by['previous_four_task']['path'] and r['seal_sha256'] == sha(numeric/'FINAL_HASHES.json') for r in reuse['references'])
    manifest = load(numeric/'source_manifest.json')
    # Every old source and linked archive is checked byte-for-byte before processing.
    verify_unchanged(root, manifest)
    pr = load(numeric/'preflight_reference.json')
    preflight = source(root, pr['path'])
    verify_archive(preflight, pr['seal_sha256'])
    assert load(preflight/'run.json')['status'] == 'PASS_PERFORMANCE_MOTION_PREFLIGHT'
    refs += [dict(role='delivery', path=delivery_name, seal_sha256=delivery_seal),
             dict(role='preflight', path=pr['path'], seal_sha256=pr['seal_sha256'])]
    return numeric, manifest, refs


def static_inventory(root, out):
    candidates = sorted(p for p in (root/'1.Motion').rglob('*.c3d')
                        if any(s in p.stem.lower() for s in ('static', 'tpose', 'calib')))
    rows = []
    for path in candidates:
        item = dict(path=path.relative_to(root).as_posix(), **snapshot(path),
            stationary_ground_truth=False, threshold_basis='NOT_INDEPENDENTLY_VALIDATED')
        try:
            p, r, meta = point_data(path)
            item.update({k:meta[k] for k in ('fs', 'frames', 'source_unit')})
            # Inspect labels only; a pose filename cannot establish stationary mouse truth.
            system = 'Vicon' if '1.Vicon' in path.parts else 'Cortex'
            ix = locate_mouse(meta['labels'], system)
            good = np.isfinite(p[:, ix]).all(axis=(1, 2)) & np.isfinite(r[:, ix]).all(axis=1) & (r[:, ix] >= 0).all(axis=1)
            item.update(mouse_marker_indices=ix, valid_mouse_frames=int(good.sum()),
                        status='POSE_FILE_MOUSE_STATIONARITY_UNCONFIRMED')
            del p, r
        except Exception as exc:
            item.update(status='UNUSABLE_OR_UNCONFIRMED', reason=type(exc).__name__+':'+str(exc))
        rows.append(item)
    dump(out/'static_reference_inventory.json', rows)
    return rows


def independent_mask(s, fs, threshold, config):
    values = [v > threshold for v in s]
    for pass_number in (0, 1):
        old = values[:]; i = 0
        while i < len(old):
            j = i+1
            while j < len(old) and old[j] == old[i]:
                j += 1
            duration = (j-i)/fs
            if pass_number == 0 and not old[i] and i > 0 and j < len(old) and duration < config['merge_low_gap_s']-1e-12:
                values[i:j] = [True]*(j-i)
            if pass_number == 1 and old[i] and duration < config['minimum_move_s']-1e-12:
                values[i:j] = [False]*(j-i)
            i = j
    return np.array(values, bool)


def oracle_record(raw, fs, scale, result, summaries, config):
    # Independent BA coefficients and filter-centroid-before-difference order.
    b, a = signal.butter(2, config['filter']['cutoff_hz'], fs=fs)
    center = raw[:, :, :2].mean(axis=1)*scale
    filtered = signal.filtfilt(b, a, center, axis=0, padtype='odd', padlen=9)
    velocity = np.sqrt(np.square(filtered[1:]-filtered[:-1]).sum(axis=1))*fs
    np.testing.assert_allclose(velocity, result['speed'], rtol=1e-8, atol=1e-8)
    error = float(np.max(np.abs(velocity-result['speed'])))
    for row in summaries:
        mask = independent_mask(result['speed'], fs, row['threshold_mm_s'], config)
        assert abs(row['low_speed_fraction']-sum(not v for v in mask)/len(mask)) < 1e-12
        median = float(np.median(result['speed'][mask])) if mask.any() else None
        assert median == row['moving_speed_median']
        boundaries = [row['segments'][0]['raw_interval'][0]]
        for seg in row['segments']:
            lo, hi = seg['raw_interval']; assert lo == boundaries[-1] and hi > lo
            state = mask[lo-boundaries[0]:hi-boundaries[0]]
            assert state.all() if seg['state'] == 'moving' else not state.any()
            boundaries.append(hi)
        assert boundaries[-1]-boundaries[0] == len(velocity)
    return error


def calculate(root, out, manifest, numeric, config):
    old = {r['job_id']:r for r in load(numeric/'recordings.json')}
    rows, sensitivity, noise, controls, independent, examples = [], [], [], [], [], []
    rng = np.random.default_rng(config['noise_seed'])
    for number, job in enumerate(manifest['jobs'], 1):
        base = {k:job[k] for k in ('job_id', 'subject', 'system', 'task', 'condition', 'capture_trial',
            'path', 'sha256', 'fs', 'raw_indices', 'source_unit', 'length_to_mm', 'start_1based', 'analysis_seconds')}
        # Deliberately do not extract Score values. Existing dispersion has its own set.
        prior = old[job['job_id']]
        base['heading_area'] = prior['heading_area']
        base['heading_area_status'] = prior['heading_area_status']
        try:
            p, residual, meta = point_data(source(root, job['path']))
            assert meta['fs'] == job['fs'] and meta['length_to_mm'] == job['length_to_mm']
            assert meta['source_unit'] == job['source_unit']
            ix = locate_mouse(meta['labels'], job['system'])
            base['marker_indices'] = ix
            result = marker_speed(p[:, ix], residual[:, ix], job['fs'], job['start_1based'],
                                  job['analysis_seconds'], job['length_to_mm'], config)
            assert result['raw_indices'] == job['raw_indices']
        except ValueError as exc:
            base.update(status='NOT_AVAILABLE', reason=str(exc))
            rows.append(base)
            for threshold in config['thresholds_mm_s']:
                sensitivity.append(dict(base, threshold_mm_s=threshold, low_speed_fraction=None,
                    moving_speed_median=None, low_speed_fraction_status='NOT_AVAILABLE', moving_speed_median_status='NOT_AVAILABLE'))
            continue
        except Exception:
            raise
        lo, hi = result['raw_indices']; fs = job['fs']
        base.update(status='COMPUTED_PROVISIONAL', reason=None, interval_indices=result['interval_indices'],
                    exposure_s=result['exposure_s'], coverage_fraction=result['coverage_fraction'],
                    unsampled_tail_s=result['unsampled_tail_s'], minimum_move_samples=result['minimum_move_samples'])
        summaries = [summarize(result['speed'], fs, th, config, lo) for th in config['thresholds_mm_s']]
        oracle_error = oracle_record(p[lo:hi, ix], fs, job['length_to_mm'], result, summaries, config)
        independent.append(dict(job_id=job['job_id'], passed=True, max_speed_abs_error_mm_s=oracle_error,
                                masks_summaries_and_boundaries=True))
        trial_out = out/'trials'/job['job_id']; trial_out.mkdir(parents=True)
        np.savez_compressed(trial_out/'speed.npz', speed_mm_s=result['speed'],
            centroid_xy_mm=result['centroid_xy_mm'], raw_indices=result['raw_indices'],
            interval_indices=result['interval_indices'], fs=fs, filter_sos=result['filter_sos'])
        dump(trial_out/'segments.json', summaries)
        for summary in summaries:
            sensitivity.append(dict(base, **{k:v for k, v in summary.items() if k != 'segments'}))
        trim = math.ceil(config['boundary_trim_s']*fs-1e-10)
        perturbations = [('boundary_trim', None, result['speed'][trim:-trim])]
        raw_mm = p[lo:hi, ix]*job['length_to_mm']
        for sigma in config['noise_sigma_mm']:
            noisy = raw_mm+rng.normal(0, sigma, raw_mm.shape)
            nr = marker_speed(noisy, np.zeros(noisy.shape[:2]), fs, 1, job['analysis_seconds'], 1, config)
            perturbations.append(('independent_marker_noise', sigma, nr['speed']))
        common = raw_mm+rng.normal(0, .1, (len(raw_mm), 1, 3))
        cr = marker_speed(common, np.zeros(common.shape[:2]), fs, 1, job['analysis_seconds'], 1, config)
        perturbations.append(('common_translation_noise', .1, cr['speed']))
        del p, residual
        changes = {metric:[] for metric in config['candidate_metrics']}
        for label, sigma, speed in perturbations:
            for original in summaries:
                z = summarize(speed, fs, original['threshold_mm_s'], config)
                nf = z['low_speed_fraction']-original['low_speed_fraction']
                a, b = original['moving_speed_median'], z['moving_speed_median']
                relative = abs(b-a)/a if a is not None and b is not None and a > 0 else None
                noise.append(dict(job_id=job['job_id'], task=job['task'], fs=fs,
                    perturbation=label, sigma_mm=sigma, threshold_mm_s=original['threshold_mm_s'],
                    low_speed_fraction=z['low_speed_fraction'], moving_speed_median=b,
                    fraction_difference=nf, speed_relative_difference=relative,
                    status='ASSUMED_PERTURBATION_NOT_MEASURED_NOISE'))
                if label != 'boundary_trim':
                    changes['low_speed_fraction'].append(abs(nf))
                    changes['moving_speed_median'].append(relative)
        fractions = [s['low_speed_fraction'] for s in summaries]
        medians = [s['moving_speed_median'] for s in summaries]
        base['low_speed_fraction_span'] = max(fractions)-min(fractions)
        base['moving_speed_median_relative_span'] = ((max(medians)-min(medians))/np.median(medians)
            if all(x is not None for x in medians) and np.median(medians) > 0 else None)
        base['low_speed_fraction_noise_max_difference'] = max(changes['low_speed_fraction'])
        base['moving_speed_median_noise_max_relative_difference'] = (max(changes['moving_speed_median'])
            if all(x is not None for x in changes['moving_speed_median']) else None)
        base['low_speed_fraction_identifiability'] = ('STABLE_IN_ASSUMED_GRID' if
            base['low_speed_fraction_span'] <= config['threshold_identifiability']['fraction_span_max'] and
            base['low_speed_fraction_noise_max_difference'] <= config['noise_identifiability']['fraction_difference_max'] else 'NOT_IDENTIFIABLE_IN_ASSUMED_GRID')
        base['moving_speed_median_identifiability'] = ('STABLE_IN_ASSUMED_GRID' if
            base['moving_speed_median_relative_span'] is not None and
            base['moving_speed_median_relative_span'] <= config['threshold_identifiability']['speed_relative_span_max'] and
            base['moving_speed_median_noise_max_relative_difference'] is not None and
            base['moving_speed_median_noise_max_relative_difference'] <= config['noise_identifiability']['speed_relative_difference_max'] else 'NOT_IDENTIFIABLE_OR_NOT_ESTIMABLE_IN_ASSUMED_GRID')
        # Recording row holds vectors, not a secretly selected primary threshold.
        base['thresholds_mm_s'] = config['thresholds_mm_s']
        base['low_speed_fraction_by_threshold'] = fractions
        base['moving_speed_median_by_threshold'] = medians
        base['primary_threshold'] = None
        rows.append(base)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            distance = np.linalg.norm(raw_mm[:, a]-raw_mm[:, b], axis=1)
            derivative = np.abs(np.diff(distance))*fs
            controls.append(dict(job_id=job['job_id'], task=job['task'], fs=fs, markers=[a+1, b+1],
                distance_median_mm=float(np.median(distance)), distance_sd_mm=float(np.std(distance, ddof=1)),
                distance_rate_p95_mm_s=float(np.quantile(derivative, .95)),
                limitation='Not centroid translation noise; not complete finger skin error'))
        if not any(e['task'] == job['task'] for e in examples):
            examples.append(dict(job_id=job['job_id'], task=job['task'], fs=fs, offset=lo,
                                 selection='First valid job in fixed manifest order; no Score used'))
        if number % 25 == 0:
            print('MOTION_ONLY_CHECKPOINT '+str(number), flush=True)
    dump(out/'recordings.json', rows); write_csv(out, 'recordings.csv', rows)
    dump(out/'threshold_sensitivity.json', sensitivity); write_csv(out, 'threshold_sensitivity.csv', sensitivity)
    dump(out/'perturbation_sensitivity.json', noise); write_csv(out, 'perturbation_sensitivity.csv', noise)
    dump(out/'rigidity_controls.json', controls); write_csv(out, 'rigidity_controls.csv', controls)
    dump(out/'independent_checks.json', independent); dump(out/'examples.json', examples)
    return rows, sensitivity, noise, examples


def similar_dispersion(out, rows, sensitivity, config):
    valid = [r for r in rows if r['status'] == 'COMPUTED_PROVISIONAL' and r['heading_area'] is not None and r['heading_area'] > 0]
    groups = {}
    for r in valid:
        groups.setdefault((r['subject'], r['task'], r['condition']), []).append(r)
    by = {(r['job_id'], r['threshold_mm_s']):r for r in sensitivity}
    pairs = []
    for group in groups.values():
        for a, b in itertools.combinations(group, 2):
            ratio = max(a['heading_area'], b['heading_area'])/min(a['heading_area'], b['heading_area'])
            if ratio > config['similar_heading_area_max_ratio']:
                continue
            for threshold in config['thresholds_mm_s']:
                x, y = by[a['job_id'], threshold], by[b['job_id'], threshold]
                ms = [x['moving_speed_median'], y['moving_speed_median']]
                pairs.append(dict(subject=a['subject'], task=a['task'], condition=a['condition'],
                    job_a=a['job_id'], job_b=b['job_id'], heading_area_a=a['heading_area'], heading_area_b=b['heading_area'],
                    area_ratio=ratio, threshold_mm_s=threshold,
                    low_speed_fraction_abs_difference=abs(x['low_speed_fraction']-y['low_speed_fraction']),
                    moving_speed_median_abs_difference=abs(ms[0]-ms[1]) if all(v is not None for v in ms) else None,
                    inference='DESCRIPTIVE_DEPENDENT_PAIRS_NO_SCORE'))
    dump(out/'similar_dispersion_pairs.json', pairs); write_csv(out, 'similar_dispersion_pairs.csv', pairs)
    return pairs


def save_fig(out, fig, name):
    import matplotlib.pyplot as plt
    path = out/'figures'; path.mkdir(exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(path/f'{name}.{ext}', dpi=160, bbox_inches='tight')
    plt.close(fig)


def figures(out, rows, sensitivity, noise, examples, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none', 'font.family':'DejaVu Sans'})
    f = pd.DataFrame(sensitivity)
    for task in config['tasks']:
        sf = f[(f.task == task) & (f.status == 'COMPUTED_PROVISIONAL')]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for _, group in sf.groupby('job_id', sort=False):
            for axis, metric in zip(ax, config['candidate_metrics']):
                axis.plot(group.threshold_mm_s, group[metric], color='#0072B2', alpha=.08, lw=.5)
        for axis, metric in zip(ax, config['candidate_metrics']):
            axis.set(xlabel='Candidate threshold (mm/s)', ylabel=metric, xscale='log')
        fig.suptitle(task+' | PROVISIONAL | all recordings; no Score')
        save_fig(out, fig, task+'_thresholds')
        # Raw and subject/condition adjusted motion-only values at EVERY candidate.
        fig, axes = plt.subplots(2, 6, figsize=(18, 6))
        for j, th in enumerate(config['thresholds_mm_s']):
            both = sf[sf.threshold_mm_s == th].dropna(subset=config['candidate_metrics']).copy()
            if len(both):
                x, y = both.low_speed_fraction.to_numpy(), both.moving_speed_median.to_numpy()
                axes[0, j].scatter(x, y, s=5, alpha=.4)
                subjects = pd.get_dummies(both.subject, dtype=float)
                conditions = pd.get_dummies(both.condition, drop_first=True, dtype=float)
                design = np.column_stack([subjects, conditions])
                xr = x-design@np.linalg.lstsq(design, x, rcond=None)[0]
                yr = y-design@np.linalg.lstsq(design, y, rcond=None)[0]
                axes[1, j].scatter(xr, yr, s=5, alpha=.4)
            axes[0, j].set_title(f'{th} mm/s')
            axes[0, j].set_xlabel('Low-speed fraction'); axes[1, j].set_xlabel('Adjusted fraction')
        axes[0, 0].set_ylabel('Moving speed median (mm/s)'); axes[1, 0].set_ylabel('Adjusted speed (mm/s)')
        fig.suptitle(task+' | motion only: raw / subject+condition residuals; no Score')
        fig.tight_layout(); save_fig(out, fig, task+'_raw_adjusted_motion')
        fig, axes = plt.subplots(2, 2, figsize=(9, 7))
        task_noise = pd.DataFrame([n for n in noise if n['task'] == task])
        for i, label in enumerate(('boundary_trim', 'independent_marker_noise', 'common_translation_noise')):
            axis = axes.flat[i]
            z = task_noise[task_noise.perturbation == label] if len(task_noise) else task_noise
            if len(z):
                for th in config['thresholds_mm_s']:
                    v = z[z.threshold_mm_s == th].fraction_difference.dropna()
                    axis.scatter(np.full(len(v), th), v, s=4, alpha=.12)
            axis.set(xscale='log', xlabel='Threshold mm/s', ylabel='Fraction change', title=label)
            axis.axhline(.05, color='gray', ls=':'); axis.axhline(-.05, color='gray', ls=':')
        axes.flat[3].axis('off'); axes.flat[3].text(.1, .5, 'Assumed noise, not calibration\nScore gate CLOSED', transform=axes.flat[3].transAxes)
        fig.suptitle(task+' perturbation diagnostics'); fig.tight_layout(); save_fig(out, fig, task+'_diagnostics')
    for example in examples:
        trial = out/'trials'/example['job_id']
        values = np.load(trial/'speed.npz'); speed = values['speed_mm_s']; fs = float(values['fs'])
        summaries = load(trial/'segments.json')
        fig, axes = plt.subplots(7, 1, figsize=(13, 10), sharex=True)
        time = np.arange(len(speed))/fs
        axes[0].plot(time, speed, lw=.5); axes[0].set_ylabel('mm/s')
        for axis, z in zip(axes[1:], summaries):
            for seg in z['segments']:
                a, b = seg['raw_interval']
                axis.axvspan((a-example['offset'])/fs, (b-example['offset'])/fs,
                             color='#0072B2' if seg['state'] == 'moving' else '#E69F00', alpha=.65)
            axis.set_ylabel(str(z['threshold_mm_s'])); axis.set_yticks([])
        axes[-1].set_xlabel('Time from window start (s); blue=moving, orange=low speed')
        fig.suptitle(example['task']+' | marker-cluster centroid speed | PROVISIONAL')
        fig.tight_layout(); save_fig(out, fig, example['task']+'_time_series')


def report(out, rows, sensitivity, noise, pairs, config, static):
    sf = pd.DataFrame(sensitivity); frame = pd.DataFrame(rows)
    summaries = []
    for task in config['tasks']:
        tf = frame[frame.task == task]
        valid = tf[tf.status == 'COMPUTED_PROVISIONAL']
        summaries.append(dict(task=task, recordings=len(tf), mouse_valid=len(valid),
            heading_and_mouse_valid=int(valid.heading_area.notna().sum()),
            fraction_stable=sum(valid.get('low_speed_fraction_identifiability', pd.Series(dtype=str)) == 'STABLE_IN_ASSUMED_GRID'),
            speed_stable=sum(valid.get('moving_speed_median_identifiability', pd.Series(dtype=str)) == 'STABLE_IN_ASSUMED_GRID'),
            similar_dispersion_pairs=len({(r['job_a'], r['job_b']) for r in pairs if r['task'] == task})))
    dump(out/'task_summary.json', summaries); write_csv(out, 'task_summary.csv', summaries)
    distribution = []
    for task in config['tasks']:
        for th in config['thresholds_mm_s']:
            z = sf[(sf.task == task) & (sf.threshold_mm_s == th) & (sf.status == 'COMPUTED_PROVISIONAL')]
            pair = [r for r in pairs if r['task'] == task and r['threshold_mm_s'] == th]
            distribution.append(dict(task=task, threshold_mm_s=th, n=len(z),
                fraction_median=float(z.low_speed_fraction.median()) if len(z) else None,
                moving_speed_median=float(z.moving_speed_median.median()) if z.moving_speed_median.notna().any() else None,
                similar_pairs=len(pair), fraction_difference_median=float(np.median([r['low_speed_fraction_abs_difference'] for r in pair])) if pair else None,
                fraction_difference_max=max([r['low_speed_fraction_abs_difference'] for r in pair], default=None)))
    dump(out/'descriptive_summary.json', distribution)
    models = []
    for task in config['tasks']:
        for metric in config['candidate_metrics']:
            result, _, _ = score_model(pd.DataFrame(), metric, config)
            result.update(task=task, outcome='Score', effective_set_status='NOT_FORMED_BEFORE_SEGMENTATION_ACCEPTANCE')
            models.append(result)
    dump(out/'score_association_slots.json', models); write_csv(out, 'score_association_slots.csv', models)
    # Long-form model data contain no Score, and no frame/segment is assigned one.
    write_csv(out, 'valid_sets.csv', [dict(job_id=r['job_id'], task=r['task'], threshold_mm_s=r['threshold_mm_s'],
        metric=metric, valid=r.get(metric) is not None, reason=r.get(metric+'_status', r.get('reason')))
        for r in sensitivity for metric in config['candidate_metrics']])
    missing = Counter(r.get('reason') for r in rows if r['status'] != 'COMPUTED_PROVISIONAL')
    dump(out/'missing_reasons.json', dict(missing))
    text = ['# 動作時間結構探索：方法與可行性', '',
        '工程驗收與研究判定分開：本階段只使用動作資料；分段方法與全部研究解讀均為 PROVISIONAL。', '',
        '目前無法回答這些時間差異是否伴隨 Score 變化。缺少獨立的速度門檻依據，Score 閘門維持關閉，固定八項比較家族全部保留未評估。這不是沒有關聯，也不是不顯著。', '',
        '分析訊號為 M1/M2/M3 等權「標記群質心速度」（水平 XY，mm/s）；不可稱游標速度或滑鼠感測器輸出。濾波只有一次，未重採樣、未補值。', '',
        '低速比例的分母是相鄰樣本可觀察時間 (N−1)/fs；保留原20/150秒窗，末端1/fs無前向速度區間。原始索引、單位與曝光時間均逐筆保存。', '',
        '候選門檻1、2、5、10、20、50 mm/s全數呈現，沒有主門檻；先合併內部<0.05秒低速間隔，再刪除<0.10秒移動島，首尾標記截尾。', '',
        '## 四任務可用性與候選穩定性', '', pd.DataFrame(summaries).to_html(index=False), '',
        'stable 只指在預設假設網格內滿足工程容忍度，並非通過獨立分段驗證。不可辨識與無移動的不可估狀態保留，沒有按成績更換指標。', '',
        '## 分散量相近是否仍有時間分配差異', '',
        '本比較沿用既有 heading_area：手指相對滑鼠、heading座標下的分散面積，並非滑鼠質心軌跡面積。同人同任務同條件錄製兩兩面積比≤1.10；全數列出且不以差異大小挑例。', '',
        pd.DataFrame(distribution).to_html(index=False), '',
        '表中的差值是錄製配對的描述量；同一錄製可重用，不能把配對當獨立受試者。GridShot每人條件一次，沒有此類重複配對。候選差異只能支持操作性時間結構不同的暫定描述，無法辨識瞄準、修正、擊發或停穩。', '',
        '## 門檻依據與不確定性', '',
        f'檢查靜態／校正名稱候選檔案共 {len(static)} 筆；尚無確認滑鼠靜止的獨立標記或追蹤誤差真值，不能由檔名設定門檻。詳見 static_reference_inventory.json。', '',
        '剛性控制採三組滑鼠標記間距變動及導數；它對共同平移誤差不敏感，更不能代表手指皮膚標記全部誤差。共同平移與獨立標記雜訊分開擾動。σ=0.01/0.05/0.10 mm是預設假設，不是量測噪聲。', '',
        '原生fs效果以同一解析動作在50/100/180/250 Hz獨立生成檢查；真實資料沒有重採樣。邊界各裁0.25秒另列，沒有以敏感度結果更改主定義。', '',
        '## 圖表與重播', '',
        '原值圖與個人／條件調整後圖只顯示兩候選動作量；Score關聯圖未產生，避免跨過事前閘門。所有門檻、有效集合、缺失理由、擾動及逐錄製片段可追溯。', '',
        '不重做既有缺失與SmallFlick M2分析；主集合不要求手指或M4，不因非必要標記裁減滑鼠資料。未確認原始試次順序，不推論練習或疲勞。', '',
        '工程結果見 ENGINEERING.json、獨立數值核對見 independent_checks.json；封存後驗證在另一新階段。版本與依賴見 code_version.json，完整設定見 analysis_config.json，重播使用 RUN.ps1 並指定新目錄。', '']
    for p in sorted((out/'figures').glob('*.png')):
        text += [f'### {p.stem}', '', f'![{p.stem}](figures/{p.name})', '', f'[SVG](figures/{p.stem}.svg)', '']
    (out/'REPORT.md').write_text('\n'.join(text), encoding='utf-8')
    # Keep HTML self contained in structure; relative links retain portable evidence.
    blocks = ['<!doctype html><meta charset="utf-8"><title>動作時間結構</title>',
              '<style>body{font-family:Microsoft JhengHei,sans-serif;max-width:1300px;margin:2em auto}img{max-width:100%}table{border-collapse:collapse;font-size:13px}td,th{padding:.35em;border:1px solid #ccc}</style>']
    for line in text:
        if line.startswith('<table') or line.startswith(('  ', '</table>')):
            blocks.append(line)
        elif line.startswith('#'):
            level = len(line)-len(line.lstrip('#')); blocks.append(f'<h{level}>{html.escape(line[level:].strip())}</h{level}>')
        elif line.startswith('!['):
            url = line.split('](')[1][:-1]; blocks.append(f'<a href="{url[:-4]}.svg"><img src="{url}"></a>')
        elif line:
            blocks.append('<p>'+html.escape(line)+'</p>')
    (out/'REPORT.html').write_text('\n'.join(blocks), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--delivery', required=True); ap.add_argument('--delivery-seal', required=True)
    ap.add_argument('--output', type=Path, required=True); a = ap.parse_args()
    root = a.data_root.absolute()
    if not a.output.absolute().is_relative_to(root/'6.Reproducibility'):
        raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    out = new_archive(root, a.output)
    try:
        config = load(SPEC/'analysis_config.json')
        assert config['score_gate'] == 'CLOSED_NO_INDEPENDENT_THRESHOLD_VALIDATION'
        dump(out/'analysis_config.json', config)
        dump(out/'freeze.json', dict(config_sha256=sha(SPEC/'analysis_config.json'), spec_sha256=sha(SPEC/'SPEC.md'),
            frozen_before_any_new_score_association=True, frozen_at=datetime.now().isoformat()))
        (out/'code').mkdir()
        for p in (UNIT/'tools').glob('*.py'):
            shutil.copyfile(p, out/'code'/p.name)
        shutil.copytree(SPEC, out/'specifications', ignore=shutil.ignore_patterns('__pycache__'))
        dump(out/'code_version.json', provenance()); dump(out/'resources.json', resources())
        evidence = load(SPEC/'evidence_01/MUTATIONS.json')
        regression = load(SPEC/'evidence_01/REGRESSION.json')
        assert regression['exit'] == regression['failures'] == regression['errors'] == 0
        assert evidence['source_sha256'] == sha(UNIT/'tools/motion_time_structure.py')
        assert evidence['rows'][0]['checks']['exit'] == evidence['rows'][0]['repository']['exit'] == 0
        assert all(r['assertion_killed'] and r['repository']['failures'] > 0 and r['repository']['errors'] == 0 for r in evidence['rows'][1:])
        dump(out/'ENGINEERING.json', dict(passed=True, regression=regression, mutations=evidence))
        print('ENGINEERING_AND_CONFIG_FROZEN', flush=True)
        numeric, manifest, refs = verify_chain(root, a.delivery, a.delivery_seal)
        dump(out/'references.json', refs); dump(out/'source_manifest.json', manifest)
        print('FIXED_PASS_CHAIN_AND_SOURCE_HASHES_VERIFIED', flush=True)
        static = static_inventory(root, out)
        print('STATIC_REFERENCE_INVENTORY_COMPLETE_NO_VALIDATED_THRESHOLD', flush=True)
        rows, sensitivity, noise, examples = calculate(root, out, manifest, numeric, config)
        pairs = similar_dispersion(out, rows, sensitivity, config)
        figures(out, rows, sensitivity, noise, examples, config)
        report(out, rows, sensitivity, noise, pairs, config, static)
        # Analytic synthetic fs effects are measurements, not assumed real-data truth.
        fs_results = []
        for fs in config['fs_synthetic']:
            t = np.arange(fs*20)/fs
            p = np.zeros((len(t), 3, 3)); p[:, :, 0] = (10*np.minimum(t, 10))[:, None]
            v = marker_speed(p, np.zeros(p.shape[:2]), fs, 1, 20, 1, config)
            for threshold in config['thresholds_mm_s']:
                z = summarize(v['speed'], fs, threshold, config)
                fs_results.append(dict(fs=fs, threshold_mm_s=threshold,
                    **{k:z[k] for k in config['candidate_metrics']}, synthetic_truth='10 mm/s 10s then 10s stationary'))
        dump(out/'synthetic_fs_sensitivity.json', fs_results)
        for r in refs:
            verify_archive(source(root, r['path']), r['seal_sha256'])
        dump(out/'inputs_after.json', verify_unchanged(root, manifest))
        assert all(snapshot(source(root, r['path'])) == {k:r[k] for k in ('sha256', 'size', 'mtime_ns')} for r in static)
        def q(v): return "'"+str(v).replace("'", "''")+"'"
        command = '& '+q(sys.executable)+' -B '+q(Path(__file__).resolve())+' --data-root '+q(root)
        command += ' --delivery '+q(a.delivery)+' --delivery-seal '+q(a.delivery_seal)
        command += ' --output (Join-Path '+q(root)+" '6.Reproducibility/motion_time_structure_REPLAY_NEW_NAME')"
        (out/'RUN.ps1').write_text('# Use a new, nonexistent stage.\n'+command+'\n', encoding='utf-8')
        dump(out/'run.json', dict(status='MOTION_TIME_STRUCTURE_FEASIBILITY_COMPLETE', method_judge='PROVISIONAL',
            score_gate=config['score_gate'], estimated_new_score_associations=False, fixed_score_family=8,
            engineering_passed=True, source_invariance=True, old_archives_invariance=True,
            independent_speed_masks_summaries_checked=True, postseal_validation='REQUIRES_SEPARATE_STAGE'))
        seal(out); print('MOTION_ONLY_FEASIBILITY_SEALED', flush=True)
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_SEE_NEW_STUDY_STAGE', flush=True)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
