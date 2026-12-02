"""Apply an explicit researcher-provided instrument policy to candidate identity joins."""
import argparse,html,json,re,sys,traceback
from collections import defaultdict
from pathlib import Path,PureWindowsPath
from matplotlib.figure import Figure
from openpyxl.utils.cell import coordinate_from_string,column_index_from_string
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,new_archive,provenance,seal,sha,source,verify_archive


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--mapping-inspection',type=Path,required=True)
    p.add_argument('--instrument-policy-json',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prior-attempt',type=Path)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:
        prior=source(root,str(a.prior.absolute().relative_to(root)));mf=source(root,str(a.manifest.absolute().relative_to(root)))
        maps=source(root,str(a.mapping_inspection.absolute().relative_to(root)));out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        verify_archive(prior);verify_archive(maps);policy=json.loads(a.instrument_policy_json);manifest=load(mf)
        prior_attempt=None
        if a.prior_attempt:
            previous=source(root,str(a.prior_attempt.absolute().relative_to(root)));assert (previous/'INCOMPLETE').exists()
            prior_attempt=dict(path=previous.relative_to(root).as_posix(),status='INCOMPLETE',files={p.relative_to(previous).as_posix():sha(p) for p in previous.rglob('*') if p.is_file()})
        identity={i['canonical_id']:i for i in manifest['source_identities']};jobs={c['job_id']:c for c in manifest['cases']}
        ledger=[]
        for item in load(maps/'index.json'):
            child=maps/item['child'];verify_archive(child,item['seal_sha256'])
            for book in load(child/'workbook_cells.json'):
                rows=defaultdict(dict)
                for cell in book['cells']:
                    col,row=coordinate_from_string(cell['cell']);rows[row][column_index_from_string(col)]=cell
                names={i:c['value'] for i,c in rows.get(1,{}).items()}
                if 'Motion_File_C3D' not in names.values():continue
                for row,cells in rows.items():
                    if row==1:continue
                    fields={names[i]:c['value'] for i,c in cells.items() if i in names}
                    name=fields.get('Motion_File_C3D')
                    if isinstance(name,str) and name:
                        ledger.append(dict(workbook=item['path'],sheet=book['sheet'],excel_row=row,fields=fields,stem=PureWindowsPath(name).stem))
        result=[]
        for r in load(prior/'candidate_pairs.json'):
            match=re.fullmatch(r'S([0-9]+)',str(r['score_subject']));assert match,'Unsupported identity syntax.'
            number=int(match.group(1));systems=[system for system,bounds in policy.items() if bounds[0]<=number<=bounds[1]]
            assert len(systems)==1,'Policy gap/overlap.'
            people=[v for v in r['identity_candidates'] if identity[v]['system']==systems[0]]
            row=dict(r,researcher_selected_system=systems[0],identity_candidates_before=r['identity_candidates'],identity_candidates=people)
            for field in ('capture_candidates','staging_candidates'):
                row[field]=[job for job in r[field] if jobs[job]['subject'] in people]
            row['motion_ledger_candidates']={}
            for job in set(row['capture_candidates']+row['staging_candidates']):
                stem=PureWindowsPath(jobs[job]['path']).stem
                row['motion_ledger_candidates'][job]=[v for v in ledger if v['stem']==stem]
            row['status']='INSTRUMENT_IDENTITY_POLICY_APPLIED_TRIAL_AND_WINDOW_NOT_APPROVED';result.append(row)
        summary=dict(score_rows=len(result),unique_identity_rows=sum(len(r['identity_candidates'])==1 for r in result),
            unique_capture_candidates=sum(len(r['capture_candidates'])==1 for r in result),
            unique_staging_candidates=sum(len(r['staging_candidates'])==1 for r in result),
            rows_with_motion_ledger_candidate=sum(any(r['motion_ledger_candidates'].values()) for r in result),
            approved_numeric_pairs=0,score_window_confirmation='UNRESOLVED',score_trial_semantics='UNRESOLVED',
            role='Explicit instrument policy resolves same-name identities; candidate counts do not approve trial semantics.')
        dump(out/'candidate_pairs.json',result);dump(out/'SUMMARY.json',summary);dump(out/'researcher_policy.json',policy)
        fig=Figure(figsize=(15,5),layout='constrained');ax=fig.subplots();ax.axis('off')
        t=ax.table(cellText=[[k,str(v)] for k,v in summary.items()],loc='center',cellLoc='left',colWidths=[.4,.6]);t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.8)
        ax.set_title('Researcher instrument policy applied; no scientific inference performed')
        fig.savefig(out/'summary.png',dpi=150);fig.clear()
        (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><h1>Identity policy and motion-pairing evidence</h1><img style="max-width:100%" src="summary.png"><p>'+html.escape(summary['role'])+'</p>',encoding='utf-8')
        dump(out/'run.json',dict(provenance=provenance(),script_sha256=sha(Path(__file__)),prior_seal_sha256=sha(prior/'FINAL_HASHES.json'),
            mapping_seal_sha256=sha(maps/'FINAL_HASHES.json'),manifest_sha256=sha(mf),scientific_computation=False,prior_attempt=prior_attempt))
        seal(out);print('INSTRUMENT_POLICY_PAIRING_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_INSTRUMENT_POLICY_PAIRING');return 1


if __name__=='__main__':raise SystemExit(main())
