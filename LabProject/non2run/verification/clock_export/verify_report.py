"""Read-only independent scalar reread. Never writes study data or prints values."""
import argparse
import bisect
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools'))
from repro_audit import validate_destination, sha256
from timing_probe import snapshots, source_path


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def within_written_precision(token, value):
    d = Decimal(token)
    if not d.is_finite() or not math.isfinite(value):
        return False
    return abs(d-Decimal.from_float(value)) <= Decimal(10)**d.as_tuple().exponent/2


def verify(root, output):
    validate_destination(root, output)
    assert not (output/'INCOMPLETE').exists()
    load = lambda name: json.loads((output/name).read_text(encoding='utf-8'))
    assert all(sha256(output/name) == digest for name,digest in load('output_hashes.json').items())
    before, after = load('inputs_before.json'), load('inputs_after.json')
    assert before == after == snapshots(root, list(after))
    assert all(sha256(ROOT/'tools'/name) == digest for name,digest in load('run.json')['source_hashes'].items())
    trial = next(t for t in load('selection.json') if t['system'] == 'Cortex')
    path = source_path(root, trial['sources']['emg'])
    blob = path.with_suffix('.hpf').read_bytes()
    meta = load('hpf_structure.json')
    for key in ['channel_xml','header_xml']:
        location = meta[key]
        raw = blob[location['offset']:location['offset']+location['length']]
        assert raw == (output/(key+'.xml')).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == location['sha256']
    channels = [{item.tag: item.text or '' for item in ch} for ch in ET.fromstring((output/'channel_xml.xml').read_bytes())]
    payloads = {ch['Name']: [] for ch in channels}
    starts, offset = [], 0
    while offset < len(blob):
        kind = int.from_bytes(blob[offset:offset+4], 'little')
        size = int.from_bytes(blob[offset+8:offset+16], 'little', signed=True)
        assert size >= 16
        if kind == 0x3000:
            start = int.from_bytes(blob[offset+20:offset+28], 'little', signed=True)
            starts.append(start)
            for ch in channels:
                slot = offset+32+8*int(ch['DataIndex'])
                relative = int.from_bytes(blob[slot:slot+4], 'little', signed=True)
                length = int.from_bytes(blob[slot+4:slot+8], 'little', signed=True)
                payloads[ch['Name']].append(blob[offset+relative:offset+relative+length])
        offset += size
    assert offset == len(blob)
    report = {r['channel']: r for r in load('channel_comparison.json')}
    count = {ch['Name']: {'signal_mismatches': [], 'time_bad': [], 'finite_time': 0} for ch in channels}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f); header = next(reader)
        for row, fields in enumerate(reader):
            block = bisect.bisect_right(starts, row)-1
            assert block >= 0
            local = row-starts[block]
            for ch in channels:
                name = ch['Name']; position = header.index(name)
                native = struct.unpack_from('<f', payloads[name][block], 4*local)[0]
                signal = fields[position]
                if math.isfinite(native) and not within_written_precision(signal, native):
                    count[name]['signal_mismatches'].append(row)
                time = fields[position-1]
                if time.strip() and Decimal(time).is_finite():
                    count[name]['finite_time'] += 1
                    predicted = f32(f32(row)/f32(float(ch['PerChannelSampleRate'])))
                    if not within_written_precision(time, predicted):
                        count[name]['time_bad'].append(row)
    for ch in channels:
        name = ch['Name']; result = report[name]
        assert sum(len(p)//4 for p in payloads[name]) == result['native_samples'] == row+1
        assert count[name]['signal_mismatches'] == result['signal_mismatch_rows']
        hypothesis = next(h for h in result['time_hypothesis_checks'] if h['name'] == 'float32_division')
        assert count[name]['finite_time'] == hypothesis['finite_rows_checked']
        assert len(count[name]['time_bad']) == hypothesis['incompatible_count']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    try:
        verify(args.data_root.resolve(), args.report.resolve())
    except Exception:
        print('FAIL independent reread; no participant-bearing exception emitted.')
        return 1
    print('PASS independent scalar HPF/CSV reread, float32 hypothesis, XML bytes, source and output hashes.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
