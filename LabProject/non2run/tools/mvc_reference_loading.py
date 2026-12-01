"""Strict MVC file candidates and explicit provenance chains; no scientific approval."""
import hashlib
from io import BytesIO
from pathlib import Path
import re

from openpyxl import load_workbook
from mvc_reference import audit_reference, align_reference


def load_reference(path, *, sheet, expected_sha256):
    """Read one hashed snapshot and an explicitly named sheet, always with formulas."""
    result = dict(status='unresolved', reason=None, source={}, headers=[], rows=[], cells=[],
                  reference=audit_reference([], []), denominator_candidate=False, formal_usable=False)
    if not isinstance(sheet, str) or not sheet or not isinstance(expected_sha256, str) or not re.fullmatch('[0-9a-f]{64}', expected_sha256):
        result['reason'] = 'missing_source_evidence'
        return result
    try:
        payload = Path(path).read_bytes()
    except FileNotFoundError:
        result['reason'] = 'missing_source'
        return result
    except OSError:
        result['reason'] = 'unreadable_source'
        return result
    actual = hashlib.sha256(payload).hexdigest()
    result['source'] = dict(path=str(path), sha256=actual, expected_sha256=expected_sha256, sheet=sheet,
                            value_policy='strict_formula_rejection', snapshot_size=len(payload))
    if actual != expected_sha256:
        result['reason'] = 'source_hash_mismatch'
        return result
    try:
        book = load_workbook(BytesIO(payload), read_only=False, data_only=False)
    except Exception:
        result['reason'] = 'unreadable_source'
        return result
    try:
        if sheet not in book.sheetnames:
            result['reason'] = 'sheet_unresolved'
            return result
        table = book[sheet]
        values = []
        for row in table.iter_rows():
            values.append([c.value for c in row])
            result['cells'].extend(dict(cell=c.coordinate, data_type=c.data_type, raw_value=c.value)
                                   for c in row)
        result['headers'] = values[0] if values else []
        result['rows'] = values[1:]
        result['reference'] = audit_reference(result['headers'], result['rows'])
        result['denominator_candidate'] = result['reference']['passed']
        result['status'] = 'candidate' if result['denominator_candidate'] else 'invalid_reference'
        result['reason'] = 'strict_candidate_only' if result['denominator_candidate'] else 'invalid_reference'
        return result
    except Exception:
        result.update(status='unresolved', reason='unreadable_source', denominator_candidate=False)
        return result
    finally:
        book.close()


def code_locator(value):
    """Validate locator structure only; caller supplies independently checked source evidence."""
    return (isinstance(value, dict)
            and all(isinstance(value.get(k), str) and value[k] for k in ['path', 'symbol'])
            and all(isinstance(value.get(k), str) and re.fullmatch('[0-9a-f]{40}', value[k])
                    for k in ['commit', 'blob_hash'])
            and type(value.get('line')) is int and type(value.get('end_line')) is int
            and 1 <= value['line'] <= value['end_line'])


def resolve_chain(loaded, raw_channels, naming_pairs, processed_channels, *, evidence):
    """Resolve exact names only when the selected source's processing order is evidenced.

    Locators are evidence assertions, not a certificate: the independent report verifies
    their bytes and scope. External documents never grant method approval here.
    """
    raw_channels = list(raw_channels)
    pairs = list(naming_pairs)
    processed = list(processed_channels) if processed_channels is not None else []
    reasons = []
    result = dict(code_status='unresolved', file_status=loaded['status'],
                  external_status='unresolved', reasons=reasons, channels=[],
                  evidence=evidence, formal_usable=False, method_status='provisional',
                  alignment=align_reference(loaded['reference'], []))
    if not raw_channels or any(not isinstance(c, str) or not c for c in raw_channels) or len(set(raw_channels)) != len(raw_channels):
        reasons.append('invalid_raw_channels')
    if not processed or any(not isinstance(c, str) or not c for c in processed) or len(set(processed)) != len(processed):
        reasons.append('invalid_processed_channels')
    if not all(code_locator(evidence.get(k)) for k in ['naming', 'processing']):
        reasons.append('missing_code_evidence')
    if evidence.get('processing', {}).get('selected_source_proven') is not True:
        reasons.append('processing_unresolved')
    valid_pairs = all(isinstance(p, (list, tuple)) and len(p) == 2
                      and all(isinstance(s, str) and s for s in p) for p in pairs)
    if not valid_pairs:
        reasons.append('ambiguous_naming')
        pairs = []
    if len({p[0] for p in pairs}) != len(pairs):
        reasons.append('ambiguous_naming')
    renamed = []
    for raw in raw_channels:
        matches = [p[1] for p in pairs if p[0] == raw]
        name = matches[0] if len(matches) == 1 else None
        if not matches:
            reasons.append('missing_naming')
        renamed.append(name)
        if name is not None and name not in processed:
            reasons.append('exact_mapping_unresolved')
        external = evidence.get('external', {}).get(raw, [])
        external_ok = isinstance(external, list) and bool(external) and all(
            isinstance(d, dict) and isinstance(d.get('sha256'), str) and re.fullmatch('[0-9a-f]{64}', d['sha256'])
            and all(isinstance(d.get(k), str) and d[k] for k in ['path', 'locator']) for d in external)
        if not external_ok:
            reasons.append('external_mapping_unresolved')
        reference = loaded['reference']
        headers = loaded['headers']
        column = headers.index(name) + 1 if name in reference['channels'] else None
        from openpyxl.utils import get_column_letter
        summary = reference['summary_row_index']
        result['channels'].append(dict(raw=raw, renamed=name,
            processed_index=processed.index(name) if name in processed else None,
            mvc_column=column, summary_cell=(get_column_letter(column) + str(summary + 2)
                                           if column is not None and summary is not None else None),
            external_status='document_supplied_not_judged' if external_ok else 'unresolved'))
    names = [name for name in renamed if name is not None]
    if len(set(names)) != len(names):
        reasons.append('name_collision')
    blockers = [r for r in reasons if r != 'external_mapping_unresolved']
    if not blockers:
        result['code_status'] = 'proven'
        result['alignment'] = align_reference(loaded['reference'], renamed)
        if not result['alignment']['passed']:
            reasons.append(result['alignment']['reason'])
    elif loaded['reference']['passed']:
        result['alignment'] = dict(passed=False, reason='mapping_unresolved', denominators=[])
    if 'external_mapping_unresolved' not in reasons:
        result['external_status'] = 'documents_supplied_not_judged'
    result['reasons'] = list(dict.fromkeys(reasons))
    return result
