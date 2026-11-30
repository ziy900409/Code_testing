"""Read-only scalar verification of persisted byte evidence; no study values on stdout."""
import argparse
import base64
import bisect
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from repro_audit import sha256, validate_destination
from timing_probe import snapshots


def verify(root,report):
    validate_destination(root,report)
    load = lambda name: json.loads((report/name).read_text(encoding='utf-8'))
    assert not (report/'INCOMPLETE').exists()
    assert all(sha256(report/name) == expected for name,expected in load('output_hashes.json').items())
    assert load('inputs_before.json') == load('inputs_after.json') == snapshots(root,list(load('inputs_before.json')))
    assert all(sha256(ROOT/'tools'/name) == expected for name,expected in load('run.json')['source_hashes'].items())
    settings = load('settings_search.json')['candidates']
    assert all(sha256(root/r['path']) == r['sha256'] == load('settings_after.json')[r['path']] for r in settings)
    selection = load('selection.json'); trial = next(t for t in selection if t['system'] == 'Cortex')
    source = root/trial['sources']['emg']; blob = source.with_suffix('.hpf').read_bytes()
    spans, cursor, names = {}, 0, None
    # Parse original offsets with struct, independent of scan_storage/int.from_bytes.
    while cursor < len(blob):
        kind, reserved, length = struct.unpack_from('<IIq',blob,cursor)
        assert reserved == 0 and length >= 16 and cursor+length <= len(blob)
        if kind == 0x2000:
            start = cursor+24; stop = blob.index(b'</ChannelInformationData>',start,cursor+length)+len(b'</ChannelInformationData>')
            channels = [{v.tag:v.text for v in ch} for ch in ET.fromstring(blob[start:stop])]
            names = {ch['Name']:int(ch['DataIndex']) for ch in channels}; spans = {n:[] for n in names}
        elif kind == 0x3000:
            group, first, count = struct.unpack_from('<iqi',blob,cursor+16)
            assert names and count == len(names)
            for name,index in names.items():
                relative,size = struct.unpack_from('<ii',blob,cursor+32+8*index)
                assert first == (spans[name][-1][1] if spans[name] else 0)
                spans[name].append((first,first+size//4,cursor+relative,cursor,cursor+32+8*index))
        cursor += length
    assert cursor == len(blob)
    with source.open('rb') as stream:
        header = next(csv.reader([stream.readline().decode('utf-8-sig')]))
        positions = {name:header.index(name) for name in names}
        raw_lines = {}
        with (report/'csv_raw_lines.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r = json.loads(line); stream.seek(r['byte_offset']); raw = stream.read(r['byte_length'])
                assert raw == base64.b64decode(r['base64']) and hashlib.sha256(raw).hexdigest() == r['sha256']
                assert r['csv_line'] == r['raw_row']+2
                raw_lines[r['raw_row']] = next(csv.reader([raw.decode('utf-8-sig' if r['raw_row']==-1 else 'utf-8')]))
    evidence = set()
    with (report/'sample_bytes.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line); name,row = r['channel'],r['raw_row']; column = positions[name]
            assert r['signal_raw'] == raw_lines[row][column] and r['time_raw'] == raw_lines[row][column-1]
            assert r['csv_line'] == row+2
            evidence.add((name,row))
            if row >= spans[name][-1][1]:
                assert r['native_status'] == 'outside_stored_range'; continue
            index = bisect.bisect_right([s[0] for s in spans[name]],row)-1
            first,last,base,chunk,descriptor = spans[name][index]
            offset = base+4*(row-first)
            assert first <= row < last
            assert r['byte_offset'] == offset and r['sample_index'] == row and r['local_index'] == row-first
            assert r['chunk_offset'] == chunk and r['descriptor_offset'] == descriptor
            assert r['native_hex'] == r['reader_hex'] == blob[offset:offset+4].hex()
            assert r['raw_value_repr'] == repr(struct.unpack_from('<f',blob,offset)[0])
    audit = load('storage_audit.json')
    payloads = {name:b''.join(blob[p[2]:p[2]+4*(p[1]-p[0])] for p in ranges) for name,ranges in spans.items()}
    counters = {name:Counter() for name in names}
    kinds = {name:Counter() for name in names}
    missing_runs = {name:[] for name in names}
    open_run = {name:None for name in names}
    rows = 0
    with source.open(encoding='utf-8-sig',newline='') as stream:
        reader = csv.reader(stream); next(reader)
        for row,fields in enumerate(reader):
            rows += 1
            for name,column in positions.items():
                token = fields[column-1]
                if not token.strip(): kind = 'blank'
                else:
                    try: kind = 'finite' if math.isfinite(float(token)) else 'nonfinite_literal'
                    except ValueError: kind = 'invalid_literal'
                kinds[name][kind] += 1
                if kind != 'finite' and open_run[name] is None: open_run[name] = row
                elif kind == 'finite' and open_run[name] is not None:
                    missing_runs[name].append([open_run[name],row]); open_run[name] = None
                raw = payloads[name]
                if 4*row >= len(raw): category = 'no_stored_sample'
                else:
                    value = struct.unpack_from('<f',raw,4*row)[0]
                    if value == 0: category = 'negative_zero' if math.copysign(1,value)<0 else 'positive_zero'
                    else: category = 'nonzero_finite' if math.isfinite(value) else 'nonfinite'
                counters[name][kind+'/'+category] += 1
    for name in names:
        if open_run[name] is not None: missing_runs[name].append([open_run[name],rows])
    for r in audit['channels']:
        name = r['channel']; raw = payloads[name]
        assert r['csv_rows'] == rows and r['zero_time_cross_table'] == counters[name] and r['time_kinds'] == kinds[name]
        assert [run['rows'] for run in r['missing_runs']] == missing_runs[name]
        assert r['full_payload_sha256'] == hashlib.sha256(raw).hexdigest()
        assert r['native_samples'] == len(raw)//4 and r['reader_bits_equal']
        for run in r['missing_runs']:
            a,b = run['rows']
            assert all((name,row) in evidence for row in range(max(0,a-2),min(r['csv_rows'],b+2)))
    assert len(evidence) == audit['sample_evidence_rows']
    for opaque in audit['opaque_chunks']:
        assert (report/opaque['file']).read_bytes() == blob[opaque['offset']:opaque['offset']+opaque['size']]
    if (report/'record_review/extracted.json').exists():
        for r in load('record_review/extracted.json')['documents']:
            assert sha256(root/r['path']) == r['before_sha256'] == r['after_sha256']
    return dict(persisted_sample_rows=len(evidence),raw_lines=len(raw_lines),
        sources_stable=True,raw_bytes_offsets_and_tokens_equal=True,missing_rows_and_guards_complete=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True); p.add_argument('--report',type=Path,required=True)
    a = p.parse_args()
    try: verify(a.data_root.resolve(),a.report.resolve())
    except Exception:
        print('FAIL independent byte-evidence verification; no participant details emitted.'); return 1
    print('PASS independent byte offsets, bits, CSV tokens, raw lines, source/settings/output hashes and missing-row coverage.'); return 0


if __name__ == '__main__': raise SystemExit(main())
