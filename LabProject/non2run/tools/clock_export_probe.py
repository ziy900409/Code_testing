"""Read one previously selected Cortex HPF/CSV pair; evidence only in data root."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback

import ezc3d
import numpy as np
import pandas as pd

from hpf_export import decode_hpf, compare_export
from repro_audit import REPO, inside, sha256, validate_destination, write_csv
from timing_probe import source_path, snapshots


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def selected_sidecars(root, trial):
    motion = source_path(root, trial['sources']['motion'])
    paths = [motion.with_suffix('.cap')]
    sources = []
    captures = []
    for path in paths:
        if not path.is_file():
            captures.append({'candidate': str(path.relative_to(root)), 'status': 'not_found'})
            continue
        text = path.read_text(encoding='utf-8-sig')
        sources.append(str(path.relative_to(root)))
        analog = [line.split('=', 1)[1].strip() for line in text.splitlines() if line.startswith('AnalogData=')]
        capture = {'path': str(path.relative_to(root)), 'text': text, 'analog_references': []}
        for value in analog:
            referenced = (path.parent/value).resolve()
            if not inside(referenced, root) or not referenced.is_file():
                raise ValueError('CAP analog reference absent or outside data root.')
            relative = str(referenced.relative_to(root))
            capture['analog_references'].append(relative); sources.append(relative)
        captures.append(capture)
    patterns = ['*.xml', '*.ini', '*.cfg', '*.emt', '*.ewp', '*.emtx', '*.log', '*trigger*']
    directories = {source_path(root, trial['sources']['emg']).parent, motion.parent}
    candidates = sorted({p for folder in directories for pattern in patterns for p in folder.glob(pattern)
                         if p.is_file() and not p.name.startswith('~$')})
    sources += [str(p.relative_to(root)) for p in candidates]
    return sources, {'captures': captures,
        'configuration_search': {'directories': sorted(str(p.relative_to(root)) for p in directories),
            'patterns': patterns, 'candidate_paths': [str(p.relative_to(root)) for p in candidates],
            'scope': 'Direct selected trial folders only; no claim that settings do not exist elsewhere.'}}


def run_probe(root, baseline, output):
    old_hashes = json.loads((baseline/'output_hashes.json').read_text(encoding='utf-8'))
    for name, digest in old_hashes.items():
        if sha256(source_path(root, str((baseline/name).relative_to(root)))) != digest:
            raise ValueError('Baseline output hash mismatch.')
    selection = json.loads((baseline/'selection.json').read_text(encoding='utf-8'))
    cortex = [t for t in selection if t['system'] == 'Cortex']
    if len(cortex) != 1:
        raise ValueError('Expected exactly one baseline Cortex selection.')
    trial = cortex[0]
    csv_path = source_path(root, trial['sources']['emg'])
    native_path = source_path(root, str(csv_path.with_suffix('.hpf').relative_to(root)))
    sidecar_paths, sidecar_info = selected_sidecars(root, trial)
    prior = json.loads((baseline/'inputs_after.json').read_text(encoding='utf-8'))
    relatives = list(prior)+[str(native_path.relative_to(root))]+sidecar_paths
    relatives += [str((baseline/name).relative_to(root)) for name in [*old_hashes, 'output_hashes.json']]
    before = snapshots(root, relatives)
    if any(before[name] != snapshot for name, snapshot in prior.items()):
        raise ValueError('Source changed since baseline.')
    dump(output/'inputs_before.json', before)
    dump(output/'selection.json', selection)
    blob = native_path.read_bytes()
    metadata, arrays = decode_hpf(blob)
    dump(output/'hpf_structure.json', metadata)
    for key in ['header_xml', 'channel_xml']:
        location = metadata[key]
        (output/(key+'.xml')).write_bytes(blob[location['offset']:location['offset']+location['length']])
    del blob
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    columns = [i for i, name in enumerate(raw.columns) if 'EMG' in name]
    if set(raw.columns[i] for i in columns) != set(arrays) or any(i == 0 for i in columns):
        raise ValueError('HPF/CSV channel names disagree; no positional fallback.')
    reports, evidence = [], []
    for channel in metadata['channels']:
        name = channel['Name']; i = list(raw.columns).index(name)
        time_tokens, signal_tokens = raw.iloc[:, i-1].tolist(), raw.iloc[:, i].tolist()
        native = arrays[name]
        report = compare_export(time_tokens, signal_tokens, native, float(channel['PerChannelSampleRate']))
        report.update(channel=name, hpf_fields=channel, timestamp_column=str(raw.columns[i-1]),
            timestamp_column_index=i-1, signal_column_index=i,
            native_float_bytes_sha256=hashlib.sha256(native.tobytes()).hexdigest())
        report['status'] = 'compatible_finite_exports_only' if (report['counts_equal'] and
            not report['nominal_grid_incompatible_rows'] and not report['signal_mismatch_rows'] and
            not report['native_nonfinite_csv_finite_rows'] and not report['native_finite_csv_nonfinite_rows']) else 'differences_retained'
        reports.append(report)
        chosen = set(range(min(3, len(time_tokens)))) | set(range(max(0, len(time_tokens)-3), len(time_tokens)))
        for run in report['missing_time_runs']:
            a, b = run['rows']
            if run['position'] == 'internal':
                chosen.update(range(max(0, a-2), min(len(time_tokens), b+2)))
            else:
                chosen.update(range(max(0, a-2), min(len(time_tokens), a+3)))
                chosen.update(range(max(0, b-3), min(len(time_tokens), b+2)))
        for key in ['nominal_grid_incompatible_rows','signal_mismatch_rows','native_nonfinite_csv_finite_rows']:
            chosen.update(report[key][:100])
        report['sample_evidence_policy'] = 'Every internal missing run plus two guard rows; padding endpoints; first 100 mismatches per type. All mismatch row identities retained in JSON.'
        for row in sorted(chosen):
            val = float(native[row]) if row < len(native) else None
            evidence.append({'channel': name, 'raw_row': row, 'csv_line': row+2,
                'time_raw': time_tokens[row], 'signal_raw': signal_tokens[row],
                'native_float': val, 'native_finite': bool(val is not None and np.isfinite(val)),
                'nominal_time_hypothesis_s': row/float(channel['PerChannelSampleRate'])})
    dump(output/'channel_comparison.json', reports)
    write_csv(output/'sample_evidence.csv', evidence)
    c = ezc3d.c3d(str(source_path(root, trial['sources']['motion'])))
    analog = c['parameters']['ANALOG']
    old_timing = json.loads((baseline/'cortex_timing.json').read_text(encoding='utf-8'))
    trigger = {'hpf_trigger_fields': [{k: ch.get(k) for k in ['Name','StartTrigger','StopTrigger','StartTime','AssignedTimeChannelIndex','TimeIncrement']} for ch in metadata['channels']],
        'c3d_analog': {key: value['value'].tolist() if isinstance(value['value'], np.ndarray) else value['value']
            for key, value in analog.items() if key in ['LABELS','UNITS','RATE','SCALE','OFFSET','GEN_SCALE','DESCRIPTIONS']},
        'previous_trigger_diagnostics': old_timing['trigger_candidates'], 'sidecars': sidecar_info,
        'researcher_response': 'Export software version and trigger equipment/wiring/settings uncertain.',
        'status': 'File fields recorded; electrical setup, polarity, detector parameters and latency not confirmed.'}
    dump(output/'trigger_evidence.json', trigger)
    del c
    after = snapshots(root, relatives)
    dump(output/'inputs_after.json', after)
    if before != after:
        raise ValueError('Source changed during probe.')
    dump(output/'run.json', {'utc': datetime.now(timezone.utc).isoformat(),
        'baseline_relative': str(baseline.relative_to(root)), 'selection': 'same pinned trial; native same-stem candidate independently compared',
        'source_hashes': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
        'scope': 'Export provenance and nominal-clock hypothesis only; no timestamp/signal replacements.'})
    lines = ['# HPF / CSV export and trigger evidence', '',
        'Same Cortex trial as the timing baseline. Source and prior-report hashes verified; no repair, scaling, filtering, resampling or scientific metrics.', '',
        '| Channel | Native Hz field | Native / CSV count equal | Finite time rows / nominal-compatible | Signal mismatches | Native nonfinite / CSV finite | Status |',
        '|---|---:|---|---|---:|---:|---|']
    for r in reports:
        lines.append(f"| {r['channel']} | {r['native_nominal_rate_hz']} | {r['counts_equal']} | {r['nominal_grid_checked_finite_rows']} / {r['nominal_grid_compatible_rows']} | {len(r['signal_mismatch_rows'])} | {len(r['native_nonfinite_csv_finite_rows'])} | {r['status']} |")
    lines += ['', '## Floating-point representation hypotheses',
        'Post-hoc same-data diagnostic, not independent confirmation of the exporter. Every candidate uses the unmodified HPF rate field.',
        '| Channel | Arithmetic hypothesis | Finite rows checked | Incompatible rows |', '|---|---|---:|---:|']
    for r in reports:
        for hypothesis in r['time_hypothesis_checks']:
            lines.append(f"| {r['channel']} | {hypothesis['name']} | {hypothesis['finite_rows_checked']} | {hypothesis['incompatible_count']} |")
    lines += ['', '## Interpretation limits',
        'Each nominal rate is a literal field from the paired HPF, not an estimate tuned to CSV.',
        'Nominal time=row/native rate is a tested diagnostic hypothesis. It is never written back or used as a repaired clock.',
        'Compatibility within half the last written decimal place does not identify the exporter/version or prove uniform physical sampling.',
        'Native nonfinite samples and CSV finite values are retained explicitly. A finite zero is never used as evidence that acquisition ended.',
        'Timestamp absence, stored nonfinite signal values and hardware packet loss are different claims; this report does not infer packet loss.',
        'All missing runs, literal tokens, mismatch rows and sample evidence scope are retained per channel in channel_comparison.json.',
        'HPF XML / trigger names and C3D analog units are file evidence, not validation of wiring or detector parameters.',
        'CAP analog references are hashed; ANB payload is not decoded. Config search is limited to explicitly recorded folders and patterns.',
        'Header calendar time has no verified timezone/latency relationship and is not used as a synchronization anchor.',
        'Formal windows, missingness policy, device delay/drift and all downstream scientific units remain undecided.', '',
        'See verification/clock_export/SOURCES.md in the code repository for public format/manufacturer references.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    dump(output/'output_hashes.json', {p.name: sha256(p) for p in output.iterdir()
        if p.is_file() and p.name not in ['INCOMPLETE','output_hashes.json']})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--baseline', default='6.Reproducibility/timing_20261130_04')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    root, output = args.data_root.resolve(), args.output.resolve()
    try:
        validate_destination(root, output)
        baseline = (root/args.baseline).resolve()
        if not inside(baseline, root) or not baseline.is_dir() or (baseline/'INCOMPLETE').exists():
            raise ValueError('Invalid/incomplete baseline.')
        if output.exists():
            raise ValueError('Existing output.')
        output.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError):
        print('Export probe not started: invalid baseline or output.')
        return 2
    marker = output/'INCOMPLETE'; marker.write_text('Not a complete run.\n', encoding='utf-8')
    try:
        run_probe(root, baseline, output)
        marker.unlink()
        print('Export evidence complete. Method decisions remain provisional; see data-root report.')
        return 0
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('Export evidence incomplete; details retained only under requested data-root output.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
