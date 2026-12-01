"""Exact-key diagnostic reductions and comparisons; no research-method defaults."""
import math

from reproduction_io import ReproductionError

IDENTITY = ('subject', 'task', 'condition', 'trial', 'metric')
STRATA = ('subject', 'task', 'condition', 'metric', 'unit', 'definition')


def _key(row, names):
    if any(not isinstance(row.get(n), str) or not row[n] for n in names):
        raise ReproductionError('RECORD_KEY_UNRESOLVED')
    return tuple(row[n] for n in names)


def aggregate_records(rows, levels):
    from window_summary import group_means
    rows = [dict(r) for r in rows]
    if not rows or not levels:
        raise ReproductionError('NO_AGGREGATION_INPUT')
    seen = set()
    for r in rows:
        k = _key(r, IDENTITY + ('unit', 'definition'))
        if k in seen:
            raise ReproductionError('DUPLICATE_METRIC_RECORD')
        seen.add(k)
        if type(r.get('value')) not in (float, int) or not math.isfinite(r['value']) or not r.get('lineage'):
            raise ReproductionError('INVALID_METRIC_VALUE_OR_LINEAGE')
        r['leaves'] = [r['lineage']]
        r['level_counts'] = []
    previous = set(rows[0])
    for fields in levels:
        if (len(fields) != len(set(fields)) or not set(STRATA) <= set(fields)
                or not set(fields) <= previous):
            raise ReproductionError('UNSAFE_AGGREGATION_LEVEL')
        groups = {}
        for r in rows:
            groups.setdefault(_key(r, fields), []).append(r)
        reduced = []
        for k, members in sorted(groups.items()):
            # A single group per invocation. Keys are already exact tuples, never joined strings.
            mean = group_means([[r['value']] for r in members], ['group'] * len(members))['values'][0, 0]
            reduced.append(dict(zip(fields, k), value=float(mean),
                                leaves=[leaf for r in members for leaf in r['leaves']],
                                level_counts=[r['level_counts'] for r in members] + [len(members)]))
        rows, previous = reduced, set(fields)
    return rows


def compare_records(new, old, pairs, tolerances):
    def index(rows):
        result = {}
        for r in rows:
            k = _key(r, IDENTITY)
            if k in result:
                raise ReproductionError('DUPLICATE_COMPARISON_KEY')
            result[k] = r
        return result
    ni, oi = index(new), index(old)
    used_new, used_old, result = set(), set(), []
    for pair in pairs:
        nk, ok = _key(pair['new'], IDENTITY), _key(pair['old'], IDENTITY)
        if nk in used_new or ok in used_old:
            raise ReproductionError('DUPLICATE_PAIR')
        used_new.add(nk)
        used_old.add(ok)
        base = dict(new_key=list(nk), old_key=list(ok), numeric_compared=False, causal_conclusion=None)
        if nk not in ni or ok not in oi:
            result.append(dict(base, status='PAIRING_UNRESOLVED'))
            continue
        n, o = ni[nk], oi[ok]
        if (not pair.get('evidence') or not o.get('locator') or not o.get('workbook_sha256')
                or not n.get('lineage') or any(r.get(f) is None for r in (n, o)
                    for f in ('unit', 'definition', 'window', 'source_set', 'inclusion_set'))):
            result.append(dict(base, status='PAIRING_UNRESOLVED'))
            continue
        differences = [label for f, label in (('source_set', 'SOURCE_DIFFERENT'),
            ('inclusion_set', 'INCLUSION_DIFFERENT')) if n[f] != o[f]]
        if any(n[f] != o[f] for f in ('unit', 'definition', 'window')):
            differences.append('METHOD_DIFFERENT')
        if differences:
            result.append(dict(base, status='METADATA_DIFFERENT', categories=differences))
            continue
        tolerance_key = _key(n, ('metric', 'definition', 'unit')) + (n['window'],)
        matches = [t for t in tolerances if _key(t, ('metric', 'definition', 'unit')) + (t['window'],) == tolerance_key]
        if len(matches) != 1 or not matches[0].get('basis'):
            result.append(dict(base, status='TOLERANCE_UNRESOLVED'))
            continue
        tol = matches[0]
        values = [n.get('value'), o.get('value'), tol.get('atol'), tol.get('rtol')]
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                or min(tol['atol'], tol['rtol']) < 0):
            raise ReproductionError('INVALID_COMPARISON_NUMBER')
        difference = n['value'] - o['value']
        limit = tol['atol'] + tol['rtol'] * abs(o['value'])
        result.append(dict(base, numeric_compared=True, difference=difference, limit=limit,
                           status='IN_TOLERANCE' if abs(difference) <= limit else 'UNEXPLAINED'))
    for key in sorted(set(ni) - used_new):
        result.append(dict(new_key=list(key), status='UNMATCHED_NEW', numeric_compared=False))
    for key in sorted(set(oi) - used_old):
        result.append(dict(old_key=list(key), status='UNMATCHED_OLD', numeric_compared=False))
    return result
