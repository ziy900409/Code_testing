"""Independent HTML-table and scalar-statistics oracle for the presentation-only increment."""
from collections import defaultdict
from html.parser import HTMLParser
import math
import statistics


class Tables(HTMLParser):
    def __init__(self):
        super().__init__();self.tables=[];self.row=None;self.cell=None;self.table=None
    def handle_starttag(self,tag,attrs):
        if tag=='table':self.table=[]
        elif tag=='tr':self.row=[]
        elif tag in ('td','th'):self.cell=[]
    def handle_data(self,data):
        if self.cell is not None:self.cell.append(data)
    def handle_endtag(self,tag):
        if tag in ('td','th') and self.cell is not None:
            self.row.append(''.join(self.cell).strip());self.cell=None
        elif tag=='tr' and self.row is not None:
            self.table.append(self.row);self.row=None
        elif tag=='table' and self.table is not None:
            self.tables.append(self.table);self.table=None


def verify_presentation(out):
    import json
    manifest=json.loads((out/'source_manifest.json').read_text(encoding='utf-8'))
    recordings=json.loads((out/'recordings.json').read_text(encoding='utf-8'))
    parser=Tables();parser.feed((out/'REPORT.html').read_text(encoding='utf-8'))
    tables=[{tuple(row[:2]):dict(zip(table[0],row)) for row in table[1:]} for table in parser.tables[:3]]
    aliases={'SamllFlick':'SmallFlick','SamllTrack':'SmallTrack'}
    tasks=['LargeFlick','SmallFlick','SmallTrack','GridShot']
    def value(cell):
        if not cell or cell['type']=='f' or type(cell['value']) not in (int,float):return None
        return cell['value'] if math.isfinite(cell['value']) else None
    for task in tasks:
        rows=[r for r in manifest['score_cells'] if aliases.get(r['sheet'],r['sheet'])==task]
        for endpoint in ('Score','accuracy','hittcount'):
            available=endpoint!='hittcount' or task in ('LargeFlick','SmallFlick')
            valid=[]
            for r in rows:
                v=value(r['cells'].get(endpoint)) if available else None
                if v is not None and endpoint=='accuracy' and not 0<=v<=100:v=None
                if v is not None and endpoint=='hittcount' and (v<0 or v!=int(v)):v=None
                if v is not None:valid.append(r)
            people={manifest['identity_mapping'][r['cells']['subject']['value']] for r in valid}
            actual=tables[0][task,endpoint]
            assert tuple(int(actual[k]) for k in ('原成績列數','有效筆數','缺失或無效筆數','有效人數'))==(
                len(rows),len(valid),len(rows)-len(valid),len(people))
            if not available:assert actual['狀態']=='NOT_AVAILABLE_COLUMN'
    motion=parser.tables[1]
    for row in motion[1:]:
        task=row[0];rr=[r for r in recordings if r['task']==task]
        assert list(map(int,row[1:]))==[len(rr),sum(r['heading_area'] is not None for r in rr),sum(r['mr_angle_sd'] is not None for r in rr)]
    groups=defaultdict(list)
    for r in recordings:
        v=r['mr_angle_mean']
        if v is not None:groups[r['task'],r['condition'],r['subject']].append(v)
    means=defaultdict(list)
    for (task,condition,_),values in groups.items():means[task,condition].append(statistics.mean(values))
    def fmt(v):return '—' if v is None else format(v,'.4g')
    for row in parser.tables[2][1:]:
        vals=means[row[0],row[1]]
        assert int(row[2])==len(vals)
        expected=[fmt(statistics.mean(vals)) if vals else '—',fmt(statistics.stdev(vals)) if len(vals)>=2 else '—']
        assert row[3:]==expected
    return dict(passed=True,endpoint_counts_from_original_cells=True,metric_counts_from_verified_recordings=True,
                descriptive_mean_angle_scalar_oracle=True,html_tables_checked=3)
