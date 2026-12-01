"""Invented exact pairing and independently fixed comparison tolerance."""
from reproduction_records import compare_records


def build():
    common = dict(subject='invented_A', task='invented_task', condition='A', trial='1',
       metric='invented_metric', unit='invented_unit', definition='invented_definition',
       window='invented_window', source_set=['invented_input'], inclusion_set=['invented_A'])
    n = dict(common, value=11, lineage='invented_archive')
    o = dict(common, value=10, workbook_sha256='0' * 64, locator={'sheet': 'invented', 'cell': 'C2'},
             formula=None, cached_value=10)
    pair = dict(new=n, old=o, evidence='invented_exact_key_and_cell')
    tolerance = dict(metric=n['metric'], unit=n['unit'], definition=n['definition'], window=n['window'],
                     atol=.2, rtol=0, basis='Invented SPEC hand calculation')
    return [dict(name='invented_unexplained_difference', args=[[n], [o], [pair], [tolerance]])]
