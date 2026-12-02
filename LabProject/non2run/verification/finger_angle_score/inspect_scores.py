"""Read-only workbook structure; all person-bearing content remains in study tree."""
import argparse,html,io,sys,traceback
from datetime import datetime,date,time
from pathlib import Path
from matplotlib.figure import Figure
from openpyxl import load_workbook

HERE=Path(__file__).resolve().parent
UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,new_archive,provenance,seal,sha,snapshot,source


def scalar(v):
    return v.isoformat() if isinstance(v,(datetime,date,time)) else v


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--workbook',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:src=source(root,a.workbook);out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        before=snapshot(src);raw=src.read_bytes();books=[]
        f=load_workbook(io.BytesIO(raw),read_only=True,data_only=False,keep_links=False)
        c=load_workbook(io.BytesIO(raw),read_only=True,data_only=True,keep_links=False)
        try:
            for index,name in enumerate(f.sheetnames):
                fs,cs=f[name],c[name];cells=[];preview=[]
                for fr,cr in zip(fs.iter_rows(),cs.iter_rows()):
                    line=[]
                    for fc,cc in zip(fr,cr):
                        if fc.value is not None or cc.value is not None:
                            cells.append(dict(cell=fc.coordinate,value=scalar(fc.value),cache=scalar(cc.value),type=fc.data_type))
                        line.append('' if fc.value is None else str(scalar(fc.value)))
                    if any(line) and len(preview)<14:preview.append(line[:16])
                books.append(dict(sheet=name,dimensions=fs.calculate_dimension(),max_row=fs.max_row,max_column=fs.max_column,cells=cells))
                width=max((len(r) for r in preview),default=1);display=[[str(v)[:27] for v in r]+['']*(width-len(r)) for r in preview]
                fig=Figure(figsize=(max(10,width*1.5),max(3,len(display)*.4+1)),layout='constrained');ax=fig.subplots();ax.axis('off')
                if display:
                    t=ax.table(cellText=display,loc='center',cellLoc='center');t.auto_set_font_size(False);t.set_fontsize(7);t.scale(1,1.7)
                ax.set_title('Read-only sheet preview: '+name)
                fig.savefig(out/f'preview_{index:03d}.png',dpi=150);fig.clear()
        finally:f.close();c.close()
        dump(out/'workbook_cells.json',books)
        report=['<h1>SmallFlick score source: read-only structural inspection</h1>',
                '<p>Formula expressions and cached values are recorded separately. No calculation, macros, external links or Excel refresh executed.</p>']
        for i,b in enumerate(books):
            report+=['<h2>'+html.escape(b['sheet'])+'</h2>',f'<p>Dimensions: {html.escape(b["dimensions"])}</p>',f'<img style="max-width:100%;" src="preview_{i:03d}.png">']
        (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8">'+''.join(report),encoding='utf-8',newline='\n')
        assert snapshot(src)==before
        dump(out/'run.json',dict(provenance=provenance(),inspection_script_sha256=sha(Path(__file__)),source_relative_path=a.workbook,
            source_before=before,source_after=snapshot(src),scientific_computation=False,formula_cache_separate=True))
        seal(out);print('SCORE_SOURCE_INSPECTION_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_SCORE_INSPECTION');return 1


if __name__=='__main__':raise SystemExit(main())
