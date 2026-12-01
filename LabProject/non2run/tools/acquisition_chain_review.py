"""Read selected sidecars and retained document locators; no signal/event decoding."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from official_reexport import file_hash


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root', required=True,type=Path)
    p.add_argument('--report', required=True,type=Path)
    a=p.parse_args(); root=a.data_root.resolve(); report=a.report.resolve()
    if not report.is_relative_to(root/'6.Reproducibility'): raise ValueError('Unsafe destination')
    out=report/'acquisition_chain'; out.mkdir()
    load=lambda name: json.loads((report/name).read_text(encoding='utf-8'))
    trial=next(t for t in load('selection.json') if t['system']=='Cortex')
    motion=root/trial['sources']['motion']; emg=root/trial['sources']['emg']; cap=motion.with_suffix('.cap')
    refs=[]; chain=[]
    for i,line in enumerate(cap.read_text(encoding='utf-8-sig').splitlines(),1):
        if '=' in line and line.split('=',1)[0] in {'Calibration','MarkerSet'}:
            path=(cap.parent/line.split('=',1)[1].strip()).resolve()
            if not path.is_relative_to(root): raise ValueError('Escaping CAP reference')
            refs.append(dict(cap_line=i,original=line,target=str(path.relative_to(root)),exists=path.is_file()))
    for i,path in enumerate(dict.fromkeys([cap]+[root/r['target'] for r in refs if r['exists']])):
        before=file_hash(path); stat=path.stat(); raw=path.read_bytes()
        dest=out/(f'source_{i:02d}'+path.suffix); dest.write_bytes(raw)
        lines=raw.decode('utf-8-sig').splitlines()
        chain.append(dict(path=str(path.relative_to(root)),sha256=before,copy=dest.name,
            size=stat.st_size,mtime_ns=stat.st_mtime_ns,ctime_ns=stat.st_ctime_ns,
            writer_lines=[dict(line=j,text=s) for j,s in enumerate(lines,1) if 'Written out by' in s],
            lines=[dict(line=j,text=s) for j,s in enumerate(lines,1)],
            trial_active_immutable_snapshot='NOT_ESTABLISHED',after_sha256=file_hash(path)))
        assert before==file_hash(path)==file_hash(dest)
    inventories=[]; candidates=[]
    for folder in dict.fromkeys([cap.parent,emg.parent,root/'0.Document',root]):
        entries=[]
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.name.startswith('~$'): continue
            stat=path.stat()
            entries.append(dict(path=str(path.relative_to(root)),suffix=path.suffix,size=stat.st_size,mtime_ns=stat.st_mtime_ns))
            if folder in {cap.parent,emg.parent} and path.suffix.lower() in {'.log','.txt','.ini','.cfg','.config','.json','.xml','.bak','.system','.history'}:
                # Only small text sidecars; binary/large candidates explicitly remain unparsed.
                row=dict(path=str(path.relative_to(root)),sha256=file_hash(path),size=stat.st_size,mtime_ns=stat.st_mtime_ns)
                if stat.st_size <= 1024*1024:
                    raw=path.read_bytes()
                    try:
                        if b'\0' in raw: raise ValueError('binary')
                        row['lines']=[dict(line=i,text=s) for i,s in enumerate(raw.decode('utf-8-sig').splitlines(),1)]
                        row['status']='text_preserved_semantics_not_validated'
                    except (UnicodeError,ValueError): row['status']='unparsed_binary_or_encoding'
                else: row['status']='unparsed_size_limit'
                row['after_sha256']=file_hash(path); assert row['sha256']==row['after_sha256']; candidates.append(row)
        inventories.append(dict(folder=str(folder.relative_to(root)),entries=entries,recursive=False))
    documents=load('documents_to_review.json')['documents']; doc_rows=[]
    for d in documents:
        path=root/d['path']
        if path.name.startswith('~$') or path.suffix.lower() not in {'.pptx','.pdf'}: continue
        row=dict(path=d['path'],sha256=file_hash(path),parts=[])
        if path.suffix.lower()=='.pptx':
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    if name.startswith('ppt/slides/slide') and name.endswith('.xml'):
                        xml=ET.fromstring(z.read(name))
                        text='\n'.join(e.text or '' for e in xml.iter() if e.tag.rsplit('}',1)[-1]=='t')
                        row['parts'].append(dict(locator=name,text=text,
                            embedded_image_ids=[e.attrib for e in xml.iter() if e.tag.rsplit('}',1)[-1]=='blip']))
                row['embedded_media']=[dict(locator=n,sha256=__import__('hashlib').sha256(z.read(n)).hexdigest()) for n in z.namelist() if n.startswith('ppt/media/')]
        else:
            from pypdf import PdfReader
            doc=PdfReader(path)
            for i,page in enumerate(doc.pages,1):
                text=page.extract_text() or ''
                part=dict(locator=f'page {i}',text=text,images=[])
                # Existing proposal pages lack extractable text; review these retained locators only.
                if len(doc.pages)>3 and len(text)<50:
                    for j,im in enumerate(page.images):
                        dest=out/f'doc_{len(doc_rows):02d}_page_{i:02d}_image_{j:02d}.png'
                        image=im.image.convert('RGB'); image.save(dest)
                        part['images'].append(dict(file=dest.name,source_image_name=im.name,source_image_sha256=__import__('hashlib').sha256(im.data).hexdigest(),output_sha256=file_hash(dest)))
                row['parts'].append(part)
        row['after_sha256']=file_hash(path); assert row['sha256']==row['after_sha256']; doc_rows.append(row)
    from PIL import Image,ImageOps,ImageDraw
    images=[(r['path'],p['locator'],im['file']) for r in doc_rows for p in r['parts'] for im in p.get('images',[])]
    for start in range(0,len(images),8):
        sheet=Image.new('RGB',(1400,4*500),'white'); draw=ImageDraw.Draw(sheet)
        for k,(_,locator,name) in enumerate(images[start:start+8]):
            im=Image.open(out/name).convert('RGB'); im.thumbnail((680,465))
            x=(k%2)*700;y=(k//2)*500;sheet.paste(im,(x,y+25));draw.text((x+5,y+5),locator,fill='black')
        sheet.save(out/f'contact_{start//8:02d}.png')
    result=dict(utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        parsers=dict(pypdf=importlib.metadata.version('pypdf'),Pillow=importlib.metadata.version('Pillow')),
        liteparse='not_installed_no_install_per_user_constraint; existing local pypdf/Pillow fallback',
        cap_references=refs,chain=chain,inventories=inventories,candidates=candidates,documents=doc_rows,
        scope='CAP-referenced bytes; direct selected motion/EMG folders; retained document locators, no photo sweep; no event/index/ANB decode.',
        limitation='No keyword absence or file timestamp establishes nonexistence or frozen trial settings. Image inspection findings are separate.')
    (out/'evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('PASS selected acquisition chain, document locators and local image extracts saved.')


if __name__=='__main__': main()
