"""Candidate joins only. No alias, task spelling, or trial interpretation is approved here."""
import argparse,html,json,sys,traceback
from collections import Counter,defaultdict
from pathlib import Path
from matplotlib.figure import Figure
from openpyxl.utils.cell import coordinate_from_string,column_index_from_string

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,new_archive,provenance,seal,sha,source,verify_archive


def integer_label(v):
    if type(v) is int:return v
    if type(v) is str and v.isascii() and v.isdecimal():return int(v)
    return None


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--inspection',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--score-sheet',required=True);p.add_argument('--motion-task',required=True)
    p.add_argument('--prior-pairing',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args(argv);root=a.data_root.absolute()
    try:
        prior=source(root,str(a.inspection.absolute().relative_to(root)));manifest=source(root,str(a.manifest.absolute().relative_to(root)))
        out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        verify_archive(prior);prior_seal=sha(prior/'FINAL_HASHES.json');manifest_hash=sha(manifest)
        prior_pairing=None
        if a.prior_pairing:
            previous=source(root,str(a.prior_pairing.absolute().relative_to(root)));verify_archive(previous)
            prior_pairing=dict(path=previous.relative_to(root).as_posix(),seal_sha256=sha(previous/'FINAL_HASHES.json'))
        book=next(b for b in load(prior/'workbook_cells.json') if b['sheet']==a.score_sheet)
        by_row=defaultdict(dict)
        for cell in book['cells']:
            letter,row=coordinate_from_string(cell['cell']);by_row[row][column_index_from_string(letter)]=cell
        header=by_row[1];names={i:c['value'] for i,c in header.items()}
        assert {'subject','task','mouse','trial','Score'}.issubset(set(names.values()))
        scores=[]
        for row,cells in sorted(by_row.items()):
            if row==1:continue
            scores.append(dict(excel_row=row,fields={names[i]:c['value'] for i,c in cells.items() if i in names},
                               cell_evidence={names[i]:c for i,c in cells.items() if i in names}))
        m=load(manifest);identities=m['source_identities'];cases=[c for c in m['cases'] if c['selected'] and c['task']==a.motion_task]
        aliases=defaultdict(set)
        for i in identities:
            for name in [i['directory_id'],*json.loads(i['file_aliases'])]:aliases[name].add(i['canonical_id'])
        joins=[]
        for row in scores:
            fields=row['fields'];people=sorted(aliases.get(str(fields['subject']),set()))
            base=[c for c in cases if c['subject'] in people and c['condition']==fields['mouse']]
            joins.append(dict(excel_row=row['excel_row'],score_subject=fields['subject'],identity_candidates=people,
                raw_task=fields['task'],condition=fields['mouse'],score_trial=fields['trial'],
                capture_candidates=[c['job_id'] for c in base if integer_label(c['capture_trial']) is not None and integer_label(c['capture_trial'])==integer_label(fields['trial'])],
                staging_candidates=[c['job_id'] for c in base if integer_label(c['staging_trial']) is not None and integer_label(c['staging_trial'])==integer_label(fields['trial'])],
                status='CANDIDATES_ONLY_NOT_APPROVED'))
        duplicate=Counter((r['fields'].get('subject'),r['fields'].get('task'),r['fields'].get('mouse'),r['fields'].get('trial')) for r in scores)
        summary=dict(score_rows=len(scores),score_subjects=len({r['fields']['subject'] for r in scores}),
            unique_exact_alias_rows=sum(len(r['identity_candidates'])==1 for r in joins),
            ambiguous_or_unmatched_identity_rows=sum(len(r['identity_candidates'])!=1 for r in joins),
            duplicate_score_keys=sum(n-1 for n in duplicate.values() if n>1),
            unique_capture_candidates=sum(len(r['capture_candidates'])==1 for r in joins),
            unique_staging_candidates=sum(len(r['staging_candidates'])==1 for r in joins),
            raw_task_labels=sorted({str(r['fields']['task']) for r in scores}),motion_task=a.motion_task,
            task_alias_requires_confirmation=any(r['fields']['task']!=a.motion_task for r in scores),
            timestamp_or_duration_columns=[n for n in names.values() if any(t in str(n).lower() for t in ('time','duration','timestamp','秒','時間'))],
            score_formula_cells=sum(r['cell_evidence']['Score']['type']=='f' for r in scores if 'Score' in r['cell_evidence']),
            approval='UNRESOLVED: task alias, score identity provenance, trial semantics and duration/window coverage must be established.')
        dump(out/'score_rows.json',scores);dump(out/'candidate_pairs.json',joins);dump(out/'SUMMARY.json',summary)
        display=[[k,str(v)] for k,v in summary.items() if not isinstance(v,(dict,list))]
        fig=Figure(figsize=(15,7),layout='constrained');ax=fig.subplots();ax.axis('off')
        t=ax.table(cellText=display,loc='center',cellLoc='left',colWidths=[.43,.57]);t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.8)
        ax.set_title('Candidate pairing only: no inferred identities, task renaming or trial remapping')
        fig.savefig(out/'summary.png',dpi=150);fig.clear()
        (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><h1>SmallFlick score candidate pairing</h1><img style="max-width:100%" src="summary.png"><p>'+html.escape(summary['approval'])+'</p>',encoding='utf-8')
        verify_archive(prior,prior_seal);assert sha(manifest)==manifest_hash
        dump(out/'run.json',dict(provenance=provenance(),script_sha256=sha(Path(__file__)),prior_seal_sha256=prior_seal,
            manifest_sha256=manifest_hash,score_sheet=a.score_sheet,motion_task_candidate=a.motion_task,scientific_computation=False,approved_pairs=0,
            prior_pairing=prior_pairing,trial_representation='Strict ASCII decimal string/integer decoding for comparison only; all original values retained.'))
        seal(out);print('SCORE_CANDIDATE_PAIRING_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_SCORE_PAIRING');return 1


if __name__=='__main__':raise SystemExit(main())
