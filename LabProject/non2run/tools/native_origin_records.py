"""Local read-only document/sidecar extraction into a new supplementary directory."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import sys
import traceback
import xml.etree.ElementTree as ET
import zipfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(root, report, out):
    from pypdf import PdfReader
    terms = ['trigger','同步','觸發','触发','匯出','导出','export','delsys','emgworks','trigno','cortex','version','版本','採集','采集','接線','接线']
    paths = sorted({p for folder in [root,root/'0.Document'] for p in folder.glob('*') if p.is_file() and p.suffix.lower() in {'.pdf','.docx','.pptx'}})
    source_trial = next(t for t in json.loads((report/'selection.json').read_text(encoding='utf-8')) if t['system'] == 'Cortex')
    motion = root/source_trial['sources']['motion']
    cap = motion.with_suffix('.cap')
    paths.append(cap)
    cap_text = cap.read_text(encoding='utf-8-sig')
    referenced = []
    for line in cap_text.splitlines():
        if '=' in line and line.split('=',1)[0] in {'Calibration','MarkerSet'}:
            p = (cap.parent/line.split('=',1)[1].strip()).resolve()
            if not p.is_relative_to(root): raise ValueError('External reference.')
            referenced.append(dict(reference=line, resolved=str(p.relative_to(root)),exists=p.is_file()))
            if p.is_file(): paths.append(p)
    results = []
    for path in dict.fromkeys(paths):
        row = dict(path=str(path.relative_to(root)), before_sha256=sha(path),parts=[])
        try:
            if path.suffix.lower() == '.pdf':
                doc = PdfReader(path)
                for page_number,page in enumerate(doc.pages,1):
                    row['parts'].append(dict(locator='page '+str(page_number),text=page.extract_text() or ''))
                row['parser'] = 'pypdf '+importlib.metadata.version('pypdf')
            elif path.suffix.lower() in {'.docx','.pptx'}:
                with zipfile.ZipFile(path) as z:
                    for name in z.namelist():
                        if (name.startswith('word/') or name.startswith('ppt/slides/') or name.startswith('docProps/')) and name.endswith('.xml'):
                            xml = ET.fromstring(z.read(name))
                            paragraphs = [''.join(e.itertext()) for e in xml.iter() if e.tag.rsplit('}',1)[-1] == 'p']
                            row['parts'].append(dict(locator=name,paragraphs=paragraphs,
                                text='\n'.join(paragraphs) if paragraphs else ''.join(xml.itertext())))
                row['parser'] = 'stdlib ZIP/XML; no layout/OCR interpretation'
            else:
                raw = path.read_bytes()
                if b'\0' in raw: raise ValueError('Binary sidecar not decoded.')
                row['parts'] = [dict(locator='UTF-8 source lines',text=raw.decode('utf-8-sig'))]
                row['parser'] = 'strict UTF-8'
            for part in row['parts']:
                lines = part['text'].splitlines()
                selected = {j for i,line in enumerate(lines) if any(term in line.lower() for term in terms)
                            for j in range(max(0,i-1),min(len(lines),i+2))}
                part['keyword_context'] = [dict(line=j+1,text=lines[j]) for j in sorted(selected)]
            row['status'] = 'text_extracted_not_trial_settings_validated'
        except Exception:
            row.update(status='not_decoded',failure=traceback.format_exc())
        row['after_sha256'] = sha(path)
        if row['before_sha256'] != row['after_sha256']: raise ValueError('Source changed.')
        results.append(row)
    return dict(utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),command=sys.argv,
        source_hash=sha(Path(__file__)),documents=results,cap_references=referenced,
        scope='Root and 0.Document direct PDF/DOCX/PPTX plus selected CAP and its existing calibration/marker references. Excludes receipts, unrelated participant photos and workbook analyses.',
        limits='Text extraction only, no OCR or wiring inference. Office AppVersion is document software metadata, not acquisition/exporter version. Unparsed files remain unresolved.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True); p.add_argument('--report',type=Path,required=True)
    args = p.parse_args(); root,report = args.data_root.resolve(),args.report.resolve()
    if not report.is_relative_to(root) or report == root or report.is_relative_to(Path(__file__).resolve().parents[3]):
        return 2
    out = report/'record_review'
    if out.exists(): return 2
    out.mkdir()
    try:
        result = extract(root,report,out)
        (out/'extracted.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print('PASS local document extraction saved; no study values emitted.'); return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('Document extraction incomplete; details in research report only.'); return 1


if __name__ == '__main__': raise SystemExit(main())
