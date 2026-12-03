"""Correct legacy sheet semantics without altering fitted numerical results."""
import re

LABELS = {'median_frequency':'median_frequency_slope', 'frequency_slope':'amplitude_slope'}
TOKEN = re.compile(r'(?<![A-Za-z_])(?:median_frequency|frequency_slope)(?![A-Za-z_])')


def correct_labels(value):
    if isinstance(value,str):return TOKEN.sub(lambda m:LABELS[m.group(0)],value)
    if isinstance(value,list):return [correct_labels(x) for x in value]
    if isinstance(value,dict):return {correct_labels(k):correct_labels(v) for k,v in value.items()}
    return value


def quality_flags(values):
    result=[]
    for key,rows in values.items():
        method=key.split('/')[1]
        for trial,value in rows.items():
            if value is not None and (abs(value)>1e12 or (method in ('mean','max','min') and value<0)):
                result.append(dict(key=key,trial=trial,value=value,
                                   reason='SIGN_OR_EXTREME_STORAGE_FLAG_NOT_AUTOMATIC_EXCLUSION'))
    return result


def numbers(value):
    """Numeric sequence for exact invariance checks through metadata relabeling."""
    if isinstance(value,(int,float)):return [value]
    if isinstance(value,list):return [n for x in value for n in numbers(x)]
    if isinstance(value,dict):return [n for x in value.values() for n in numbers(x)]
    return []
