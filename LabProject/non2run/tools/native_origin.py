"""Independent storage-address audit. No timestamp reconstruction or zero trimming."""
import base64
from collections import Counter
import csv
import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET

import numpy as np


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def integer(blob, offset, size, signed=True):
    if offset < 0 or offset+size > len(blob):
        raise ValueError('Truncated integer.')
    return int.from_bytes(blob[offset:offset+size], 'little', signed=signed)


def scan_storage(blob):
    chunks, cursor = [], 0
    while cursor < len(blob):
        kind = integer(blob, cursor, 4, False)
        reserved = integer(blob, cursor+4, 4, False)
        size = integer(blob, cursor+8, 8)
        if reserved or size < 16 or cursor+size > len(blob) or kind not in range(0x1000, 0x6001, 0x1000):
            raise ValueError('Unsupported chunk framing.')
        chunks.append(dict(offset=cursor, kind=kind, size=size))
        cursor += size
    headers = [c for c in chunks if c['kind'] == 0x1000]
    infos = [c for c in chunks if c['kind'] == 0x2000]
    if len(headers) != 1 or headers[0]['offset'] != 0 or headers[0]['size'] < 36 or len(infos) != 1:
        raise ValueError('Unsupported HPF groups/header.')
    if blob[16:20] != b'datx' or integer(blob, 20, 8) != 0x10001:
        raise ValueError('Unsupported HPF version.')
    pointer = integer(blob, 28, 8)
    if pointer and not any(c['offset'] == pointer and c['kind'] == 0x6000 for c in chunks):
        raise ValueError('Invalid index pointer.')
    info = infos[0]; base = info['offset']
    if info['size'] < 24:
        raise ValueError('Truncated info.')
    group, count = integer(blob, base+16, 4), integer(blob, base+20, 4)
    start = base+24
    stop = blob.find(b'</ChannelInformationData>', start, base+info['size'])
    if stop < 0 or not blob.startswith(b'<ChannelInformationData>', start):
        raise ValueError('Missing channel XML.')
    raw_xml = blob[start:stop+len(b'</ChannelInformationData>')]
    if b'<!' in raw_xml:
        raise ValueError('Unsupported XML declaration.')
    channels = [{v.tag: v.text or '' for v in ch} for ch in ET.fromstring(raw_xml)]
    names = [ch.get('Name') for ch in channels]
    indices = [int(ch.get('DataIndex', '-1')) for ch in channels]
    if count <= 0 or len(channels) != count or len(set(names)) != count or not all(names) or sorted(indices) != list(range(count)):
        raise ValueError('Ambiguous channels.')
    for ch in channels:
        rate = float(ch.get('PerChannelSampleRate', 'nan'))
        if ch.get('DataType') != 'Float' or ch.get('ChannelType') != 'RandomDataChannel' or not math.isfinite(rate) or rate <= 0:
            raise ValueError('Unsupported channel.')
    spans = {name: [] for name in names}
    for chunk in chunks:
        if chunk['kind'] != 0x3000:
            continue
        base, size = chunk['offset'], chunk['size']
        if size < 32+8*count or integer(blob, base+16, 4) != group or integer(blob, base+28, 4) != count:
            raise ValueError('Invalid data block.')
        first = integer(blob, base+20, 8)
        if first < 0:
            raise ValueError('Negative sample index.')
        occupied = []
        for ch in channels:
            name = ch['Name']; index = int(ch['DataIndex'])
            slot = base+32+8*index
            relative, length = integer(blob, slot, 4), integer(blob, slot+4, 4)
            if relative < 32+8*count or length < 0 or length % 4 or relative+length > size:
                raise ValueError('Invalid descriptor extent.')
            if length:
                occupied.append((relative, relative+length))
            expected = spans[name][-1]['stop'] if spans[name] else 0
            if first != expected:
                raise ValueError('Sample gap/overlap; do not concatenate.')
            spans[name].append(dict(start=first, stop=first+length//4, chunk_offset=base,
                chunk_size=size, data_index=index, descriptor_offset=slot,
                descriptor_hex=blob[slot:slot+8].hex(), payload_offset=base+relative,
                byte_length=length, payload_sha256=digest(blob[base+relative:base+relative+length])))
        occupied.sort()
        if any(a[1] > b[0] for a, b in zip(occupied, occupied[1:])):
            raise ValueError('Overlapping payloads.')
    if not any(spans.values()):
        raise ValueError('No data blocks.')
    return dict(channels=channels, chunks=chunks, spans=spans, index_pointer=pointer,
                xml_sha256=digest(raw_xml), file_format_version=0x10001)


def locate_sample(spans, row):
    if not isinstance(row, int) or row < 0:
        raise ValueError('Invalid original sample index.')
    matches = [s for s in spans if s['start'] <= row < s['stop']]
    if len(matches) != 1:
        raise ValueError('Sample absent or ambiguous.')
    span = matches[0]
    local = row-span['start']
    offset = span['payload_offset']+4*local
    return dict(sample_index=row, local_index=local, byte_offset=offset,
                chunk_offset=span['chunk_offset'], descriptor_offset=span['descriptor_offset'])


def token_kind(token):
    if not token.strip():
        return 'blank'
    try:
        return 'finite' if math.isfinite(float(token)) else 'nonfinite_literal'
    except ValueError:
        return 'invalid_literal'


def runs(mask):
    indices = np.flatnonzero(mask)
    return [[int(p[0]), int(p[-1])+1] for p in np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1) if len(p)]


def physical_csv(path):
    """One CSV record per physical line; record exact source bytes and offset."""
    with path.open('rb') as stream:
        offset, width = 0, None
        for line, raw in enumerate(stream):
            text = raw.decode('utf-8-sig' if line == 0 else 'utf-8')
            records = list(csv.reader([text], strict=True))
            if len(records) != 1:
                raise ValueError('Unsupported multiline/empty record.')
            fields = records[0]
            if line == 0:
                width = len(fields)
                if width == 0:
                    raise ValueError('Empty CSV header.')
            elif len(fields) != width:
                raise ValueError('CSV width changed.')
            yield line-1, offset, raw, fields
            offset += len(raw)


def audit_pair(blob, csv_path, output):
    from hpf_export import decode_hpf  # Compared only after independent address discovery.
    storage = scan_storage(blob)
    metadata, decoded = decode_hpf(blob)
    channels, spans = storage['channels'], storage['spans']
    values, reports, missing = {}, {}, {}
    for ch in channels:
        name = ch['Name']
        raw = b''.join(blob[s['payload_offset']:s['payload_offset']+s['byte_length']] for s in spans[name])
        bits_equal = raw == decoded[name].tobytes()
        if not bits_equal:
            raise ValueError('Existing reader differs from stored bytes.')
        values[name] = np.frombuffer(raw, dtype='<f4')
        reports[name] = dict(channel=name, native_samples=len(values[name]), reader_bits_equal=bits_equal,
            full_payload_sha256=digest(raw), time_kinds=Counter(), zero_time_cross_table=Counter())
        missing[name] = []
    rows = 0
    for row, _, _, fields in physical_csv(csv_path):
        if row == -1:
            header = fields
            if any(header.count(ch['Name']) != 1 for ch in channels):
                raise ValueError('Ambiguous CSV signal header.')
            positions = {ch['Name']: header.index(ch['Name']) for ch in channels}
            if any(i == 0 for i in positions.values()):
                raise ValueError('Missing preceding timestamp.')
            if {h for h in header if 'EMG' in h} != set(positions):
                raise ValueError('Channel set differs.')
            continue
        rows += 1
        for name, position in positions.items():
            kind = token_kind(fields[position-1]); r = reports[name]
            r['time_kinds'][kind] += 1
            missing[name].append(kind != 'finite')
            native = values[name]
            if row >= len(native):
                category = 'no_stored_sample'
            elif native[row] == 0:
                category = 'negative_zero' if np.signbit(native[row]) else 'positive_zero'
            else:
                category = 'nonzero_finite' if np.isfinite(native[row]) else 'nonfinite'
            r['zero_time_cross_table'][kind+'/'+category] += 1
    selected = {name: set() for name in positions}
    for name, r in reports.items():
        n = r['native_samples']
        r.update(csv_rows=rows, counts_equal=rows == n,
                 uncompared_csv_range=[min(rows,n), rows], uncompared_native_range=[min(rows,n), n])
        r['stored_zero_runs'] = runs(values[name] == 0)
        r['missing_runs'] = []
        for a, b in runs(missing[name]):
            intersections = [dict(chunk_offset=s['chunk_offset'], rows=[max(a,s['start']), min(b,s['stop'])])
                             for s in spans[name] if max(a,s['start']) < min(b,s['stop'])]
            r['missing_runs'].append(dict(rows=[a,b], position='leading' if a == 0 else ('trailing' if b == rows else 'internal'),
                block_intersections=intersections, native_absent_rows=max(0,b-max(a,n)),
                begins_at_block_start=any(s['start'] == a for s in spans[name]),
                ends_at_block_stop=any(s['stop'] == b for s in spans[name]),
                unresolved='Stored bytes and export tokens do not identify acquisition, exporter or hardware cause.'))
            selected[name].update(range(max(0,a-2), min(rows,b+2)))
        for s in spans[name]:
            for edge in (s['start'], s['stop']):
                selected[name].update(range(max(0,edge-2), min(rows,edge+2)))
    evidence_count, line_count = 0, 0
    with (output/'sample_bytes.jsonl').open('w', encoding='utf-8') as out, (output/'csv_raw_lines.jsonl').open('w', encoding='utf-8') as lines:
        for row, source_offset, raw_line, fields in physical_csv(csv_path):
            chosen = [name for name in positions if row in selected[name]]
            if row != -1 and not chosen:
                continue
            line_count += 1
            lines.write(json.dumps(dict(raw_row=row, csv_line=row+2, byte_offset=source_offset,
                byte_length=len(raw_line), sha256=digest(raw_line), base64=base64.b64encode(raw_line).decode('ascii')))+'\n')
            for name in chosen:
                record = dict(channel=name, raw_row=row, csv_line=row+2, time_raw=fields[positions[name]-1], signal_raw=fields[positions[name]])
                if row < len(values[name]):
                    location = locate_sample(spans[name], row); offset = location['byte_offset']
                    sample = blob[offset:offset+4]; value = struct.unpack('<f', sample)[0]
                    reader_hex = decoded[name][row:row+1].tobytes().hex()
                    if sample.hex() != reader_hex:
                        raise ValueError('Sample address differs from reader.')
                    record.update(location, native_hex=sample.hex(), reader_hex=reader_hex,
                        raw_value_repr=repr(value), negative_zero=bool(value == 0 and math.copysign(1,value) < 0))
                else:
                    record['native_status'] = 'outside_stored_range'
                evidence_count += 1
                out.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
    opaque = []
    for c in storage['chunks']:
        if c['kind'] in (0x4000, 0x5000, 0x6000):
            raw = blob[c['offset']:c['offset']+c['size']]
            filename = f"opaque_{c['kind']:04x}_{c['offset']}.bin"
            (output/filename).write_bytes(raw)
            opaque.append(dict(**c, file=filename, sha256=digest(raw), status='framing_only_payload_not_decoded'))
    return dict(storage=storage, channels=list(reports.values()), opaque_chunks=opaque,
                sample_evidence_rows=evidence_count, raw_csv_lines=line_count,
                interpretation='Storage addresses and reader bits only. No acquisition or hardware causal verdict.')
