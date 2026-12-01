"""Unequal invented groups, explicit hierarchy."""
from reproduction_records import aggregate_records, STRATA


def build():
    common = dict(subject='invented_A', task='invented_task', condition='A',
                  metric='invented_metric', unit='invented_unit', definition='invented_definition')
    rows = [dict(common, trial=str(i + 1), value=v, block=b, lineage='invented_' + str(i))
            for i, (v, b) in enumerate([(0, 'x'), (6, 'x'), (9, 'y')])]
    return [dict(name='invented_unequal_groups', args=[rows, [list(STRATA) + ['block'], list(STRATA)]])]
