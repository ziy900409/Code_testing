"""Small, read-only real-data timing recon. All outputs stay in the data tree.

Probe chooses one provenance-complete source per system, without choosing on QC.
It never executes historical processing drivers, filters, MVC or statistics.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import gc
import json
from pathlib import Path
import traceback

import ezc3d
import numpy as np
import pandas as pd

from candidate import CANDIDATE, environment, inspect_candidate
from repro_audit import REPO, inside, sha256, validate_destination, write_csv
from timing import SampleAxis, clock_axis, interval, synchronize
from cortex_timing import (task_window, trigger_diagnostics, clock_diagnostics,
                           timestamp_window, observed_mapping, decimal_quantum)
from timing_evidence import verify_written_evidence


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def source_path(root, relative):
    path = (root / relative).resolve()
    if not inside(path, root) or not path.is_file():
        raise ValueError('Source is absent or outside the data root.')
    return path


def complete_sources(root, audit, requested=None):
    identities = csv_rows(audit/'identity_map.csv')
    recordings = csv_rows(audit/'raw_inventory.csv')
    stages = csv_rows(audit/'staging_links.csv')
    emgs = csv_rows(audit/'emg_inventory.csv')
    selected = []
    for system in ['Vicon','Cortex']:
        found = None
        for recording in sorted(recordings, key=lambda r:r['path']):
            if recording['system'] != system or recording['primary_export'] != 'True' or not recording['task']:
                continue
            if requested is not None and recording['path'] not in requested:
                continue
            identity = next(x for x in identities if x['canonical_id']==recording['canonical_id'])
            calibration = json.loads(identity['calibration'])
            if not all(len(calibration.get(k,[])) == 1 for k in ['tpose_elbow','tpose_hand']) or identity['mvc_exists'] != 'True':
                continue
            links = [x for x in stages if x['canonical_id']==identity['canonical_id']
                     and x['motion_filename']==recording['filename'] and x['is_task']=='True'
                     and x['motion_exists']=='True' and x['emg_exists']=='True' and x['start_valid']=='True']
            if system=='Cortex' and len(links)!=1:
                continue
            stage = links[0] if system=='Cortex' else None
            matches = [x for x in emgs if stage and x['canonical_id']==identity['canonical_id'] and x['filename']==stage['emg_filename']]
            if system=='Cortex' and len(matches)!=1:
                continue
            sources = {'motion': recording['path'], 'mvc':identity['mvc_path'],
                       **{k:v[0] for k,v in calibration.items()}}
            sources['emg'] = recording['path'] if system=='Vicon' else matches[0]['path']
            for relative in sources.values(): source_path(root,relative)
            found = {'system':system,'identity':identity['canonical_id'],'recording':recording,
                     'staging':stage,'sources':sources,'candidate_commit':CANDIDATE,
                     'emg_inventory_record':matches[0] if system=='Cortex' else None,
                     'selection':'Explicit motion selection re-resolved against audit.' if requested else
                                 'First lexicographic provenance-complete task; no signal quality selection.'}
            break
        if found is None:
            raise ValueError('No unambiguous provenance-complete source for an acquisition system.')
        selected.append(found)
    if requested is not None and {r['sources']['motion'] for r in selected} != set(requested):
        raise ValueError('Requested selection is not exactly one complete trial per system.')
    return selected


def snapshots(root, relatives):
    result = {}
    for relative in sorted(set(relatives)):
        path = source_path(root,relative)
        stat = path.stat()
        result[relative] = {'sha256':sha256(path),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    return result


def staging_workbooks(root):
    # Excel ~$ files are locks, not provenance workbooks; never try to open them.
    return sorted(p for p in (root/'1.Motion'/'2.Cortex').glob('*Staging*.xlsx')
                  if not p.name.startswith('~$'))


def binary_header(path):
    import struct
    with path.open('rb') as f: header = f.read(512)
    # Only decode Intel files here; never assume endianness for other processors.
    with path.open('rb') as f:
        f.seek((header[0]-1)*512+3); processor=f.read(1)[0]
    if processor != 84:
        return {'processor':processor,'status':'not_decoded'}
    return {'processor':processor,'first_label':struct.unpack('<H',header[6:8])[0],
            'last_label_16bit':struct.unpack('<H',header[8:10])[0],
            'point_rate_hz':struct.unpack('<f',header[20:24])[0]}


def csv_clocks(path, window_seconds):
    frame = pd.read_csv(path)
    clocks, axes = [], []
    columns = [i for i,col in enumerate(frame.columns) if 'EMG' in col]
    if not columns or any(i==0 for i in columns):
        raise ValueError('No explicit preceding EMG timestamp columns.')
    for i in columns:
        ts = pd.to_numeric(frame.iloc[:,i-1], errors='raise').to_numpy(dtype=float)
        values = pd.to_numeric(frame.iloc[:,i], errors='raise').to_numpy(dtype=float)
        valid = np.flatnonzero(np.isfinite(ts))
        if not len(valid): raise ValueError('No timestamps for EMG channel.')
        lo, last = int(valid[0]), int(valid[-1])
        missing = np.flatnonzero(~np.isfinite(ts[lo:last+1]))+lo
        prefix_stop = int(missing[0]) if len(missing) else last+1
        row = {'channel':str(frame.columns[i]), 'timestamp_column':str(frame.columns[i-1]),
               'total_rows':len(ts),'first_valid_row':lo,'last_valid_row':last,
               'internal_missing_timestamps':len(missing),'trailing_missing_timestamps':len(ts)-last-1,
               'nonfinite_signal_rows':int(np.count_nonzero(~np.isfinite(values))),
               'full_clock_status':'blocked_internal_missing' if len(missing) else 'inspect_prefix',
               'prefix_rows':[lo,prefix_stop], 'time_origin_preserved':True}
        prefix=ts[lo:prefix_stop]
        if len(prefix)>2 and prefix[-1]>prefix[0]:
            estimate=(len(prefix)-1)/(prefix[-1]-prefix[0])
            row['prefix_diagnostic_rate_hz']=float(estimate)
            row['prefix_max_step_residual_samples']=float(np.max(np.abs(np.diff(prefix)*estimate-1)))
            row['prefix_max_grid_residual_samples']=float(np.max(np.abs(prefix-(prefix[0]+np.arange(len(prefix))/estimate)))*estimate)
        try:
            # Retain row identities: inspect only the explicit contiguous prefix.
            # No dropna, zero trimming, interpolation, or cross-sensor truncation.
            axis,qc = clock_axis(ts[lo:prefix_stop],jitter_samples=.05)
            row.update({'prefix_clock':asdict(axis),'prefix_qc':qc,
                        'prefix_time_jitter_policy':'0.05 sample diagnostic tolerance; not a validated acquisition specification'})
            row['nonincreasing_adjacent_timestamps'] = int(np.count_nonzero(np.diff(ts)[np.isfinite(ts[1:]) & np.isfinite(ts[:-1])] <= 0))
            interval(axis,axis.t0,axis.t0+window_seconds)
            row['local_window_status']='covered'
            axes.append((row['channel'],axis,lo))
            if not len(missing): row['full_clock_status']='uniform_valid_extent_only; padding retained in report'
        except ValueError as exc:
            row['local_window_status']='blocked_clock_or_coverage'
            row['prefix_failure_reason']=str(exc)
            if not len(missing): row['full_clock_status']='blocked_nonuniform_clock_or_coverage'
        clocks.append(row)
    return clocks,axes


def mappings_for_window(motion, emg, motion_start, seconds, motion_event, emg_event, label, row_offset=0):
    result = synchronize(motion,emg,motion_event,emg_event,motion_start,motion_start+seconds)
    pairs = [{'scenario':label,'motion_index':mi,'emg_fractional_index':fractional+row_offset,
              'emg_nearest_index':nearest+row_offset,'nearest_error_s':error}
             for mi,fractional,nearest,error in zip(result.pop('motion_indices'),
                 result.pop('emg_fractional_indices'),result.pop('emg_nearest_indices'),result.pop('nearest_error_s'))]
    if row_offset: result['emg_slice']=[x+row_offset for x in result['emg_slice']]
    return result,pairs


def cortex_probe(root, trial, seconds, motion, analog, trigger, output=None):
    evidence = trigger_diagnostics(trigger, analog.rate)
    if output is not None:
        write_csv(output/'cortex_trigger_samples.csv', [
            {'analog_relative_index': j, 'c3d_time_s': j/analog.rate, 'trigger_value': float(v)}
            for j, v in enumerate(trigger)])
    window = None
    window_failure = None
    if evidence['selected_index'] is not None:
        try:
            window = task_window(motion, float(trial['staging']['start_frame']), seconds,
                                 evidence['selected_index'], analog)
        except ValueError as exc:
            window_failure = str(exc)
    # Strings preserve written timestamp precision, including scientific notation.
    raw = pd.read_csv(source_path(root, trial['sources']['emg']), dtype=str, keep_default_na=False)
    columns = [i for i, name in enumerate(raw.columns) if 'EMG' in name]
    if not columns or any(i == 0 for i in columns):
        raise ValueError('No explicit preceding EMG timestamp columns.')
    clocks, pairs, samples = [], [], []
    for i in columns:
        tokens = raw.iloc[:, i-1].tolist()
        ts = pd.to_numeric(raw.iloc[:, i-1], errors='coerce').to_numpy(dtype=float)
        values = pd.to_numeric(raw.iloc[:, i], errors='coerce').to_numpy(dtype=float)
        row = clock_diagnostics(ts, values, tokens)
        row.update(channel=str(raw.columns[i]), timestamp_column=str(raw.columns[i-1]),
                   timestamp_column_index=i-1, signal_column_index=i,
                   invalid_timestamp_token_rows=[j for j, token in enumerate(tokens)
                       if token.strip() and not np.isfinite(ts[j])],
                   local_window_status='blocked_trigger_or_motion_window')
        row['local_failure_reason'] = window_failure or evidence['status']
        if window is not None:
            candidate_rows = np.flatnonzero(np.isfinite(ts) &
                (ts >= window['emg_interval_s'][0]) & (ts < window['emg_interval_s'][1]))
            if len(candidate_rows):
                a, b = max(0, int(candidate_rows[0])-1), min(len(ts), int(candidate_rows[-1])+2)
                row['attempted_support_rows'] = [a, b]
                for j in range(a, b):
                    samples.append({'channel': row['channel'], 'emg_raw_row': j,
                        'emg_csv_line': j+2, 'timestamp_raw': tokens[j],
                        'timestamp_s': float(ts[j]), 'written_quantum_s': decimal_quantum(tokens[j]),
                        'signal_raw': raw.iloc[j, i], 'signal_value': float(values[j]),
                        'inside_half_open_window': bool(np.isfinite(ts[j]) and
                            window['emg_interval_s'][0] <= ts[j] < window['emg_interval_s'][1])})
            try:
                local = timestamp_window(ts, values, *window['emg_interval_s'])
                trace = observed_mapping(motion, window, ts, local, row['channel'])
                row.update(local_window=local, local_window_status=local['status'],
                    local_failure_reason=None,
                    max_nearest_error_s=max(abs(r['nearest_error_s']) for r in trace))
                pairs.extend(trace)
            except ValueError as exc:
                row.update(local_window_status='blocked_clock_or_coverage', local_failure_reason=str(exc))
        clocks.append(row)
    if output is not None:
        write_csv(output/'cortex_emg_window_samples.csv', samples)
    return {'trigger_candidates': evidence, 'confirmed_window': window,
        'motion_window_failure': window_failure, 'emg_clocks': clocks,
        'scenarios': [{'name': 'confirmed_trigger_origin', 'parameter_status': 'trigger_detection_provisional',
            'window': window, 'channels': [{'channel': r['channel'], 'status': r['local_window_status'],
                'reason': r['local_failure_reason'], 'window': r.get('local_window')} for r in clocks]}],
        'physical_synchronization_status': 'Confirmed event definition; conditional on provisional trigger detector. Device latency/drift not measured.'}, pairs


def probe_trial(root, trial, seconds, output=None):
    path = source_path(root,trial['sources']['motion'])
    c = ezc3d.c3d(str(path))
    h = c['header']
    motion = SampleAxis.from_header(h['points'],c['data']['points'].shape[2])
    analog = SampleAxis.from_header(h['analogs'],c['data']['analogs'].shape[2])
    if c['data']['analogs'].shape[0] != 1:
        raise ValueError('Unexpected ezc3d analog storage layout.')
    point_parameter = float(c['parameters']['POINT']['RATE']['value'][0])
    analog_parameter = float(c['parameters']['ANALOG']['RATE']['value'][0])
    if not np.isclose(point_parameter,motion.rate) or not np.isclose(analog_parameter,analog.rate):
        raise ValueError('Rate parameter/header mismatch.')
    report = {'source_chain':trial,'motion_axis':asdict(motion),'analog_axis':asdict(analog),
              'point_rate_parameter_hz':point_parameter,'analog_rate_parameter_hz':analog_parameter,
              'binary_header':binary_header(path),'motion_resampling':'none',
              'angular_derivative_rate_hz':motion.rate,'legacy_angular_rate_hz':180,
              'legacy_to_actual_velocity_scale':180/motion.rate,
              'legacy_to_actual_acceleration_scale':(180/motion.rate)**2,
              'relative_motion_last_s':(motion.count-1)/motion.rate,
              'legacy_motion_linspace_last_s':h['points']['last_frame']/motion.rate,
              'half_open_window_seconds':seconds,'scenarios':[],
              'real_signal_resampling':'none; this probe validates original clocks only',
              'legacy_emg_resampling_configuration':{'method':'scipy.signal.resample (FFT)','target_hz':2000,
                  'execution':'not executed; historical EMG function overrides input path'},
              'scope':'Timing and sampling only; physical synchronization and scientific metrics not validated.'}
    pairs=[]
    labels=c['parameters']['ANALOG']['LABELS']['value']
    if trial['system']=='Vicon':
        # Candidate uses the C3D analog itself, not an external CSV for Vicon.
        channels = [x for x in labels if any(token in x for token in ['ExtRad','FleRad','ExtUlnar','DorInter','AbdDigMin','ExtInd','Biceps','Triceps'])]
        if not channels: raise ValueError('Vicon EMG channels absent.')
        report['emg_channels']=channels
        report['analog_motion_duration_difference_s']=analog.count/analog.rate-motion.count/motion.rate
        report['analog_first_vs_point_first_samples']=analog.first-motion.first*analog.rate/motion.rate
        result,trace=mappings_for_window(motion,analog,0,seconds,0,0,'shared_c3d_origin_provisional')
        report['scenarios'].append({'name':'shared_c3d_origin_provisional',**result,
            'assumption':'Same recording origin; unknown acquisition/device latency.'})
        pairs.extend(trace)
    else:
        if 'trigger1' not in labels: raise ValueError('Cortex trigger channel absent.')
        trigger = c['data']['analogs'][0,labels.index('trigger1'),:]
        cortex, pairs = cortex_probe(root, trial, seconds, motion, analog, trigger, output)
        report.update(cortex)
    del c
    gc.collect()
    return report,pairs


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',required=True,type=Path)
    parser.add_argument('--audit',default='6.Reproducibility/audit_20261130_02')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--window-seconds',required=True,type=float)
    parser.add_argument('--selection',type=Path,help='Prior selection.json under data root; re-resolves exact source chains against formal audit.')
    args=parser.parse_args(argv)
    root=args.data_root.resolve(); output=args.output.resolve()
    # Fail before creating anything if storage rules or interval arguments fail.
    try:
        validate_destination(root,output)
        if not np.isfinite(args.window_seconds) or args.window_seconds<=0:
            raise ValueError('Window must be positive.')
        audit=(root/args.audit).resolve()
        if not inside(audit,root) or not audit.is_dir() or inside(audit,output):
            raise ValueError('Invalid audit location.')
        if output.exists(): raise ValueError('Refusing to overwrite an existing report.')
        output.mkdir(parents=True,exist_ok=False)
    except (ValueError,OSError):
        print('Probe not started: invalid destination, existing output, or invalid arguments.')
        return 2
    marker=output/'INCOMPLETE'; marker.write_text('Not a complete run.\n',encoding='utf-8')
    try:
        # Hash and verify inventory artifacts before selecting any source.
        audit_hashes=json.loads((audit/'output_hashes.json').read_text(encoding='utf-8'))
        if isinstance(audit_hashes,list):
            audit_hashes={x['path']:x['sha256'] for x in audit_hashes}
        for name in ['identity_map.csv','staging_links.csv','raw_inventory.csv','emg_inventory.csv']:
            entry=audit_hashes[name]
            expected=entry['sha256'] if isinstance(entry,dict) else entry
            if sha256(source_path(root,str((audit/name).relative_to(root)))) != expected:
                raise ValueError('Formal inventory artifact hash mismatch.')
        requested=None
        baseline = None
        baseline_relatives = []
        if args.selection:
            selection_path=source_path(root,str(args.selection))
            prior=json.loads(selection_path.read_text(encoding='utf-8'))
            if not isinstance(prior,list) or len(prior)!=2 or any(t['candidate_commit']!=CANDIDATE for t in prior):
                raise ValueError('Selection must contain two trials at the pinned candidate.')
            requested=[t['sources']['motion'] for t in prior]
            baseline = selection_path.parent
            baseline_hashes = json.loads((baseline/'output_hashes.json').read_text(encoding='utf-8'))
            for name, expected in baseline_hashes.items():
                p = source_path(root, str((baseline/name).relative_to(root)))
                if sha256(p) != expected:
                    raise ValueError('Prior timing evidence hash mismatch.')
                baseline_relatives.append(str(p.relative_to(root)))
            baseline_relatives.append(str((baseline/'output_hashes.json').relative_to(root)))
        selected=complete_sources(root,audit,requested)
        (output/'selection.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf-8')
        relatives=[p for t in selected for p in t['sources'].values()]
        relatives += baseline_relatives
        relatives += [str((audit/name).relative_to(root)) for name in
            ['identity_map.csv','staging_links.csv','raw_inventory.csv','emg_inventory.csv','output_hashes.json']]
        relatives += [str(p.relative_to(root)) for p in staging_workbooks(root)]
        before=snapshots(root,relatives)
        for trial in selected:
            record=trial['recording']; snap=before[record['path']]
            if int(record['bytes'])!=snap['bytes'] or int(record['mtime_ns'])!=snap['mtime_ns']:
                raise ValueError('Selected recording metadata changed since inventory.')
            if trial['emg_inventory_record']:
                record=trial['emg_inventory_record'];snap=before[record['path']]
                if int(record['bytes'])!=snap['bytes'] or int(record['mtime_ns'])!=snap['mtime_ns']:
                    raise ValueError('Selected EMG metadata changed since inventory.')
        (output/'inputs_before.json').write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf-8')
        reports=[]
        for trial in selected:
            report,pairs=probe_trial(root,trial,args.window_seconds,output)
            if trial['system'] == 'Vicon' and baseline is not None:
                old = json.loads((baseline/'vicon_timing.json').read_text(encoding='utf-8'))
                fields = ['motion_axis','analog_axis','scenarios','emg_channels']
                comparison = {k: old[k] == report[k] for k in fields}
                report['baseline_regression'] = {'fields_equal': comparison,
                    'baseline_relative': str(baseline.relative_to(root)),
                    'same_window': old['half_open_window_seconds'] == args.window_seconds}
                if report['baseline_regression']['same_window'] and not all(comparison.values()):
                    raise ValueError('Vicon timing regression mismatch.')
            reports.append(report)
            write_csv(output/(trial['system'].lower()+'_sample_mapping.csv'),pairs)
            if trial['system'] == 'Vicon' and baseline is not None:
                same = sha256(output/'vicon_sample_mapping.csv') == sha256(baseline/'vicon_sample_mapping.csv')
                report['baseline_regression']['sample_mapping_bytes_equal'] = same
                if report['baseline_regression']['same_window'] and not same:
                    raise ValueError('Vicon per-sample regression mismatch.')
            (output/(trial['system'].lower()+'_timing.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
            print('Completed one acquisition-system timing probe.')
        independent = verify_written_evidence(root, output)
        (output/'independent_checks.json').write_text(json.dumps(independent, ensure_ascii=False, indent=2), encoding='utf-8')
        after=snapshots(root,relatives)
        (output/'inputs_after.json').write_text(json.dumps(after,ensure_ascii=False,indent=2),encoding='utf-8')
        if before!=after: raise ValueError('Source changed during validation.')
        provenance={'environment':environment(),'candidate':inspect_candidate(),
                    'utc':datetime.now(timezone.utc).isoformat(),'window_seconds':args.window_seconds,
                    'selection_input_relative':str(selection_path.relative_to(root)) if args.selection else None,
                    'audit_relative':str(audit.relative_to(root)), 'audit_hashes':audit_hashes,
                    'timing_definition': 'Cortex recording_1based start; trigger=EMG zero; observed per-channel timestamps',
                    'verification_sources': {str(p.relative_to(REPO)): sha256(p)
                        for p in (REPO/'LabProject/non2run/verification/timing_cortex').glob('*') if p.is_file()},
                    'tools':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}}
        (output/'run.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
        lines=['# Sampling and synchronization recon','',
               'Executed source reads and timing checks only. No scientific metrics, filters, MVC or statistics.',
               'Source chain and per-sample mappings are in selection.json and the system-specific files.',
               'Before/after SHA-256, size and mtime match for all selected recordings and provenance sources.',
               'The formal audit artifacts were verified against their existing output_hashes.json.',
               'No trial renumbering, dropped rows, zero filling or workbook matching was performed.','']
        for report in reports:
            lines.extend(['## '+report['source_chain']['system'],
                          'Motion rate: '+str(report['motion_axis']['rate'])+' Hz.',
                          'Embedded analog rate: '+str(report['analog_axis']['rate'])+' Hz.',
                          'Header counts and array lengths agree; parameter rates agree with header.',
                          'See *_timing.json for original frames, legacy/current axes, event candidates and hypotheses.',''])
            for kind in ['motion','analog']:
                a=report[kind+'_axis']
                lines.append(f"{kind}: ezc3d first={a['first']}, last={a['first']+a['count']-1}, N={a['count']}; local time i/fs; C3D binary label is ezc3d frame + 1.")
            if report['source_chain']['system']=='Cortex':
                lines += ['', 'Trigger status: '+report['trigger_candidates']['status'],
                          'Trigger event meaning is researcher-confirmed; historical detector parameters remain provisional.',
                          'Confirmed window: '+json.dumps(report['confirmed_window']),
                          '| EMG channel | Full extent endpoint Hz | Full clock | Local window | Reason |',
                          '|---|---:|---|---|---|']
                for row in report['emg_clocks']:
                    lines.append(f"| {row['channel']} | {row.get('endpoint_row_rate_hz','unavailable')} | {row['full_clock_status']} | {row['local_window_status']} | {row['local_failure_reason']} |")
                lines += ['', 'Full extent and local estimates are separate; local pass never validates the whole clock.',
                          'Raw timestamp strings, local signals, original rows, support bounds and nearest observed samples are retained.',
                          'Written decimal precision and rounding envelope are diagnostic evidence, not a clock reconstruction.',
                          'Full trigger samples, all candidates, short rejected runs and sensitivity sweeps are retained.',
                          'No interpolation, resampling, zero trimming or cross-channel cropping was performed.','']
            elif 'baseline_regression' in report:
                lines += ['Vicon regression: '+json.dumps(report['baseline_regression']), '']
        lines += ['## Limits and required decisions',
                  'Cortex start is recording-relative 1-based; S=(start-1)/fm; T=analog relative index/fa; EMG time=C3D time-T.',
                  'Trigger threshold, sustained duration and multiple-event selection still require method evidence/decision.',
                  'Missing timestamps, nonuniform clocks and rounding compatibility are retained without repair or exclusion.',
                  'Vicon common-file origin is a provisional alignment; device delay and drift were not measured.',
                  'A mapping residual within half a sample is arithmetic consistency, not proof of physical synchronization.',
                  'The diagnostic window is not a decision about the eventual scientific analysis window.',
                  'MVC mapping, peak windows, filters, quaternion conventions/smoothing and statistics remain unverified.']
        lines += ['', '## Independent reread checks', json.dumps(independent, ensure_ascii=False, indent=2)]
        (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        hashes={p.name:sha256(p) for p in output.iterdir() if p.is_file() and p.name!='INCOMPLETE'}
        (output/'output_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
        marker.unlink()
        print('Timing recon complete. Physical synchronization remains provisional; see data-root report.')
        return 0
    except Exception:
        # Participant-bearing exceptions are never emitted to console or repository.
        (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('Timing recon incomplete; details retained only in the requested data-root output.')
        return 1


if __name__=='__main__': raise SystemExit(main())
