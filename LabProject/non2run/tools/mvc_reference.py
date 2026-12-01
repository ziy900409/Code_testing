"""Audit saved MVC summary arithmetic and exact channel identity; no signal processing."""
import math


def finite_number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def audit_reference(headers, rows):
    headers=list(headers);rows=[list(row) for row in rows]
    errors=[]
    result=dict(passed=False,errors=errors,channels=[],denominators={},maxima={},summary_row_index=None)
    if not headers or any(not isinstance(h,str) or not h for h in headers) or len(set(headers))!=len(headers):
        errors.append(dict(reason='invalid_or_duplicate_headers'));return result
    if 'FileName' not in headers or any(len(row)!=len(headers) for row in rows):
        errors.append(dict(reason='invalid_table_shape'));return result
    channels=[name for name in headers if name not in {'FileName','time'}]
    result['channels']=channels
    if not channels:
        errors.append(dict(reason='no_channels'));return result
    label_column=headers.index('FileName')
    summaries=[i for i,row in enumerate(rows) if row[label_column]=='Max value']
    if len(summaries)!=1:
        errors.append(dict(reason='summary_count'));return result
    summary_index=summaries[0]
    result['summary_row_index']=summary_index
    source=[(i,row) for i,row in enumerate(rows) if i!=summary_index]
    if not source:
        errors.append(dict(reason='no_source_rows'));return result
    labels=[row[label_column] for _,row in source]
    if any(not isinstance(label,str) or not label for label in labels) or len(set(labels))!=len(labels):
        errors.append(dict(reason='invalid_or_duplicate_source_labels'))
    for channel in channels:
        column=headers.index(channel)
        denominator=rows[summary_index][column]
        if not finite_number(denominator):
            errors.append(dict(channel=channel,reason='invalid_denominator'));continue
        result['denominators'][channel]=float(denominator)
        if denominator<=0:
            errors.append(dict(channel=channel,reason='nonpositive_denominator'))
        values=[row[column] for _,row in source]
        bad=[i for i,row in source if not finite_number(row[column])]
        if bad:
            errors.append(dict(channel=channel,reason='invalid_source_value',source_row_indices=bad));continue
        maximum=max(values)
        result['maxima'][channel]=float(maximum)
        if denominator!=maximum:
            errors.append(dict(channel=channel,reason='summary_mismatch'))
    result['passed']=not errors
    return result


def align_reference(reference, requested):
    requested=list(requested)
    if not reference['passed']:
        return dict(passed=False,reason='invalid_reference',denominators=[])
    if not requested or any(not isinstance(c,str) or not c for c in requested) or len(set(requested))!=len(requested):
        return dict(passed=False,reason='invalid_or_duplicate_requested',denominators=[])
    missing=[c for c in requested if c not in reference['denominators']]
    if missing:
        return dict(passed=False,reason='exact_mapping_unresolved',missing=missing,denominators=[])
    denominators=[reference['denominators'][channel] for channel in requested]
    return dict(passed=True,reason='exact_names_only',channels=requested,denominators=denominators)
