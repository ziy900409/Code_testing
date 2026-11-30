"""Strict, limited HPF reader and nominal-grid export diagnostics.

Binary layout is cross-checked with the independent m2hpf type definitions.
This limited reader is not a vendor-certified HPF decoder.
No signal scaling, timestamp repair, resampling, or study-specific paths.
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import math
import struct
import xml.etree.ElementTree as ET

import numpy as np


def xml_fragment(blob, start, stop, tag):
    end_tag = ('</'+tag+'>').encode('ascii')
    end = blob.find(end_tag, start, stop)
    if not blob.startswith(('<'+tag+'>').encode('ascii'), start) or end < 0:
        raise ValueError('Missing or truncated HPF XML.')
    raw = blob[start:end+len(end_tag)]
    if b'<!' in raw:
        raise ValueError('Unsupported XML declaration.')
    return ET.fromstring(raw), {'offset': start, 'length': len(raw),
        'sha256': hashlib.sha256(raw).hexdigest()}


def decode_hpf(blob):
    chunks, offset = [], 0
    while offset < len(blob):
        if len(blob)-offset < 16:
            raise ValueError('Truncated HPF chunk header.')
        kind, reserved, size = struct.unpack_from('<IIq', blob, offset)
        if reserved != 0 or size < 16 or offset+size > len(blob):
            raise ValueError('Invalid HPF chunk bounds.')
        if kind not in [0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000]:
            raise ValueError('Unsupported HPF chunk kind.')
        chunks.append({'offset': offset, 'kind': kind, 'size': size})
        offset += size
    headers = [c for c in chunks if c['kind'] == 0x1000]
    infos = [c for c in chunks if c['kind'] == 0x2000]
    if len(headers) != 1 or headers[0]['offset'] != 0 or headers[0]['size'] < 36 or len(infos) != 1:
        raise ValueError('Expected one HPF header and one channel group.')
    if blob[16:20] != b'datx' or struct.unpack_from('<q', blob, 20)[0] != 0x10001:
        raise ValueError('Unsupported HPF signature/version.')
    index_offset = struct.unpack_from('<q', blob, 28)[0]
    if index_offset != 0 and not any(c['offset'] == index_offset and c['kind'] == 0x6000 for c in chunks):
        raise ValueError('HPF index pointer does not identify an index chunk.')
    header, header_location = xml_fragment(blob, 36, headers[0]['size'], 'HeaderInfoV1')
    info = infos[0]
    if info['size'] < 24:
        raise ValueError('Truncated channel group.')
    group, count = struct.unpack_from('<ii', blob, info['offset']+16)
    xml, xml_location = xml_fragment(blob, info['offset']+24, info['offset']+info['size'], 'ChannelInformationData')
    channels = [{item.tag: item.text or '' for item in channel} for channel in xml]
    if count <= 0 or len(channels) != count:
        raise ValueError('HPF channel count mismatch.')
    names, indices = [], []
    for channel in channels:
        name = channel.get('Name', '')
        index = int(channel.get('DataIndex', '-1'))
        fs = float(channel.get('PerChannelSampleRate', 'nan'))
        if not name or channel.get('DataType') != 'Float' or channel.get('ChannelType') != 'RandomDataChannel':
            raise ValueError('Unsupported HPF channel type.')
        if not math.isfinite(fs) or fs <= 0:
            raise ValueError('Invalid native nominal sample rate.')
        names.append(name); indices.append(index)
    if len(set(names)) != count or sorted(indices) != list(range(count)):
        raise ValueError('Ambiguous HPF channel names/DataIndex.')
    parts = {name: [] for name in names}
    ends = {name: 0 for name in names}
    blocks = []
    for chunk in chunks:
        if chunk['kind'] != 0x3000:
            continue
        base, size = chunk['offset'], chunk['size']
        if size < 32:
            raise ValueError('Truncated data block.')
        block_group, start, descriptors = struct.unpack_from('<iqi', blob, base+16)
        if block_group != group or descriptors != count or start < 0 or size < 32+8*count:
            raise ValueError('Unsupported data group/descriptor count/start.')
        spans, descriptor_rows = [], []
        for index in range(count):
            relative, length = struct.unpack_from('<ii', blob, base+32+8*index)
            if length < 0 or length % 4 or relative < 32+8*count or relative+length > size:
                raise ValueError('Invalid Float descriptor extent.')
            if length:
                spans.append((relative, relative+length))
            descriptor_rows.append({'data_index': index, 'relative_offset': relative, 'byte_length': length})
        ordered = sorted(spans)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError('Overlapping channel payloads.')
        for channel in channels:
            name, index = channel['Name'], int(channel['DataIndex'])
            desc = descriptor_rows[index]
            if start != ends[name]:
                raise ValueError('HPF sample gap/overlap; concatenation forbidden.')
            n = desc['byte_length']//4
            values = np.frombuffer(blob, dtype='<f4', count=n, offset=base+desc['relative_offset'])
            parts[name].append(values)
            ends[name] = start+n
        blocks.append({'file_offset': base, 'size': size, 'group': group,
                       'data_start_index': start, 'descriptors': descriptor_rows})
    if not blocks:
        raise ValueError('No HPF data blocks.')
    arrays = {name: np.concatenate(pieces) for name, pieces in parts.items()}
    report = {'format_scope': 'datx 0x10001, one group, RandomDataChannel Float only',
        'header': {item.tag: item.text or '' for item in header}, 'header_xml': header_location,
        'channel_xml': xml_location, 'channels': channels, 'chunks': chunks, 'data_blocks': blocks,
        'index_pointer': index_offset, 'group': group,
        'uninterpreted_chunk_kinds': sorted({c['kind'] for c in chunks if c['kind'] in [0x4000, 0x5000, 0x6000]}),
        'scope_limit': 'Index pointer/framing checked; index and event payload semantics not decoded. No measured timestamp channel implied.'}
    return report, arrays


def numeric_tokens(tokens):
    numbers, quantum, categories, precision = [], [], [], Counter()
    for token in tokens:
        text = token.strip()
        try:
            value = Decimal(text)
            if value.is_finite():
                numbers.append(float(value))
                quantum.append(float(Decimal(10)**value.as_tuple().exponent))
                categories.append('finite')
                precision[len(value.as_tuple().digits)] += 1
                continue
            category = 'nan_literal' if value.is_nan() else 'infinity_literal'
        except InvalidOperation:
            category = 'blank' if not text else 'invalid_literal'
        numbers.append(math.nan); quantum.append(math.nan); categories.append(category)
    return np.array(numbers), np.array(quantum), categories, dict(precision)


def compare_export(time_tokens, signal_tokens, native, rate):
    if not math.isfinite(rate) or rate <= 0 or len(time_tokens) != len(signal_tokens):
        raise ValueError('Invalid CSV pairs/native rate.')
    ts, tq, categories, precision = numeric_tokens(time_tokens)
    y, yq, _, _ = numeric_tokens(signal_tokens)
    n = min(len(ts), len(native))
    rows = np.arange(n)
    native = np.asarray(native, dtype=float)
    # Explicit diagnostic hypothesis, never a replacement for observed timestamps.
    nominal = rows/rate
    finite = np.isfinite(ts[:n])
    eps = 32*np.finfo(float).eps*np.maximum(1., np.abs(nominal))
    compatible = finite & (np.abs(ts[:n]-nominal) <= tq[:n]/2+eps)
    hypotheses = [('float64_division', nominal),
        ('float32_final_cast', nominal.astype(np.float32).astype(float)),
        ('float32_step_multiply', (rows.astype(np.float32)*np.float32(1/rate)).astype(float)),
        ('float32_division', (rows.astype(np.float32)/np.float32(rate)).astype(float))]
    hypothesis_results = []
    for name, predicted in hypotheses:
        bad = np.flatnonzero(finite & (np.abs(ts[:n]-predicted) > tq[:n]/2+eps))
        hypothesis_results.append({'name': name, 'finite_rows_checked': int(np.count_nonzero(finite)),
            'incompatible_count': len(bad), 'first_100_incompatible_rows': bad[:100].tolist(),
            'all_finite_compatible': len(bad) == 0})
    finite_pair = np.isfinite(native[:n]) & np.isfinite(y[:n])
    signal_eps = 32*np.finfo(float).eps*np.maximum(1., np.abs(native[:n]))
    signal_match = finite_pair & (np.abs(y[:n]-native[:n]) <= yq[:n]/2+signal_eps)
    both_nonfinite = (~np.isfinite(native[:n])) & (~np.isfinite(y[:n]))
    missing = np.flatnonzero(~np.isfinite(ts))
    runs = []
    for chunk in np.split(missing, np.flatnonzero(np.diff(missing) != 1)+1):
        if not len(chunk):
            continue
        a, b = int(chunk[0]), int(chunk[-1])+1
        runs.append({'rows': [a, b], 'position': 'leading' if a == 0 else ('trailing' if b == len(ts) else 'internal'),
            'literal_counts': dict(Counter(time_tokens[j] for j in range(a, b))),
            'native_finite_samples': int(np.count_nonzero(np.isfinite(native[a:min(b, len(native))]))),
            'native_zero_samples': int(np.count_nonzero(native[a:min(b, len(native))] == 0)),
            'csv_zero_signal_samples': int(np.count_nonzero(y[a:b] == 0)),
            'csv_finite_signal_samples': int(np.count_nonzero(np.isfinite(y[a:b])))})
    first = np.flatnonzero(np.isfinite(ts))
    return {'csv_rows': len(ts), 'native_samples': len(native), 'counts_equal': len(ts) == len(native),
        'first_valid_row': int(first[0]) if len(first) else None,
        'first_valid_time_s': float(ts[first[0]]) if len(first) else None,
        'native_nominal_rate_hz': rate, 'time_hypothesis': 'original CSV row / HPF PerChannelSampleRate; no shift',
        'time_literal_categories': dict(Counter(categories)), 'written_significant_digits_counts': precision,
        'nominal_grid_checked_finite_rows': int(np.count_nonzero(finite)),
        'nominal_grid_compatible_rows': int(np.count_nonzero(compatible)),
        'nominal_grid_incompatible_rows': rows[finite & ~compatible].tolist(),
        'time_hypothesis_checks': hypothesis_results,
        'hypothesis_basis': 'Post-hoc arithmetic reproduction hypotheses on this export; no fitted rate, no replacement time vector, no independent hardware validation.',
        'uncompared_csv_rows': list(range(n, len(ts))), 'uncompared_native_rows': list(range(n, len(native))),
        'signal_rounding_compatible_rows': int(np.count_nonzero(signal_match)),
        'signal_mismatch_rows': rows[finite_pair & ~signal_match].tolist(),
        'native_nonfinite_rows': np.flatnonzero(~np.isfinite(native)).tolist(),
        'native_nonfinite_csv_finite_rows': rows[~np.isfinite(native[:n]) & np.isfinite(y[:n])].tolist(),
        'native_finite_csv_nonfinite_rows': rows[np.isfinite(native[:n]) & ~np.isfinite(y[:n])].tolist(),
        'both_nonfinite_rows': rows[both_nonfinite].tolist(), 'missing_time_runs': runs,
        'interpretation': 'Rounding compatibility only. No hardware timing verification, missingness repair, or signal calibration.'}
