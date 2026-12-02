"""Read-only shallow motion pairing workbooks; preserve their original labels."""
import argparse,sys,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,new_archive,provenance,seal,sha
from inspect_scores import main as inspect


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        motion=root/'1.Motion';files=sorted(p for p in motion.rglob('*.xlsx') if len(p.relative_to(motion).parts)<=2)
        records=[]
        for i,path in enumerate(files):
            target=out/f'workbook_{i:03d}';relative=path.relative_to(root).as_posix()
            assert inspect(['--data-root',str(root),'--workbook',relative,'--output',str(target)])==0
            records.append(dict(path=relative,child=target.name,seal_sha256=sha(target/'FINAL_HASHES.json')))
        dump(out/'index.json',records)
        dump(out/'run.json',dict(provenance=provenance(),script_sha256=sha(Path(__file__)),scope='XLSX at most two path components under 1.Motion',
            scientific_computation=False,reader_script_sha256=sha(HERE/'inspect_scores.py')))
        seal(out);print('MOTION_MAPPING_INSPECTION_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_MOTION_MAPPING_INSPECTION');return 1


if __name__=='__main__':raise SystemExit(main())
