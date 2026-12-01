"""Invented XLSX files only; cache edits change ZIP bytes, never real workbooks."""
from io import BytesIO
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from openpyxl import Workbook


def workbook(path, *, formula=False, cache='4', bad_range=False, missing=False, decoy=True):
    book = Workbook()
    sheet = book.active
    if decoy:
        sheet.title = 'decoy'
        sheet.append(['FileName', 'b', 'a'])
        sheet.append(['one', 90, 90])
        sheet.append(['Max value', 90, 90])
        sheet = book.create_sheet()
    sheet.title = 'chosen'
    for row in [['FileName', 'b', 'a'], ['one', 20, None if missing else 4],
                ['Max value', 20, '=MAX(C2:C2)' if formula else 4], ['two', 10, 2]]:
        sheet.append(row)
    if formula:
        sheet['C3'] = '=MAX(C2:C4)' if bad_range else '=MAX(C2:C2,C4:C4)'
        # MAX supports one contiguous range only; use an end summary in formula cases.
        sheet.delete_rows(3)
        sheet.append(['Max value', 20, '=MAX(C2:C2)' if bad_range else '=MAX(C2:C3)'])
    buffer = BytesIO()
    book.save(buffer)
    book.close()
    with ZipFile(BytesIO(buffer.getvalue())) as archive:
        parts = {name: archive.read(name) for name in archive.namelist()}
    if formula:
        ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        part = 'xl/worksheets/sheet2.xml' if decoy else 'xl/worksheets/sheet1.xml'
        tree = ET.fromstring(parts[part])
        cell = tree.find(".//s:c[@r='C4']", ns)
        cell.find('s:v', ns).text = cache
        parts[part] = ET.tostring(tree, encoding='utf-8')
    with ZipFile(path, 'w') as archive:
        for name, value in parts.items():
            archive.writestr(name, value)


def evidence(*, proven=True, external=True):
    locator = dict(commit='1' * 40, path='synthetic.py', symbol='example',
                   line=1, end_line=2, blob_hash='2' * 40)
    return dict(naming=locator, processing=dict(locator, selected_source_proven=proven),
                external={c: [dict(path='invented-record', sha256='3' * 64, locator='page 1')]
                          for c in ['u', 'v']} if external else {})
