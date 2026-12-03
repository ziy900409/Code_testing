"""Publish sealed numeric results with revised scientific figure layout; no refitting."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sys
import traceback

import pandas as pd

from reproduction_io import new_archive, seal, verify_archive, source, sha, load, provenance, UNIT
from emg_condition_run import save
from emg_condition_figures import make_figures


def publish(root, report, out):
    records = verify_archive(report)
    digest = sha(report/'FINAL_HASHES.json')
    for path in sorted(report.rglob('*')):
        if not path.is_file() or path.name == 'FINAL_HASHES.json':
            continue
        target = out/path.relative_to(report)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    print('RENDERING_PUBLICATION_FIGURES_NO_NUMERICAL_REFIT', flush=True)
    make_figures(pd.read_csv(report/'subject_condition_activity.csv'),
                 pd.read_csv(report/'paired_subject_contrasts.csv'),
                 pd.read_csv(report/'paired_effects.csv'),
                 pd.read_csv(report/'common_pattern_effects.csv'), out/'figures')
    for name in ('emg_condition_publish.py','emg_condition_figures.py','emg_condition_validate.py'):
        shutil.copyfile(UNIT/'tools'/name, out/name)
    shutil.copyfile(UNIT/'verification/emg_condition_activity/README.md', out/'verification/README.md')
    table_files = [name for name in records if name.endswith('.csv') and not name.startswith('figures/')]
    if not all(sha(out/name) == records[name] for name in table_files):
        raise ValueError('PUBLICATION_NUMERIC_TABLE_CHANGED')
    report_text = (out/'REPORT.html').read_text(encoding='utf-8')
    report_text = report_text.replace('工作簿的 Sensor Name 分頁明列肌肉位置與 Vicon／Cortex 對應，已核對全部有效通道',
        '工作簿的 Sensor Name 分頁明列肌肉位置與 Vicon／Cortex 對應，並結合研究者明確確認的Vicon編號差異核對全部有效通道')
    note = '<p>圖表出版版：調整個體圖上界留白、試次數標籤及缺值底色，全部CSV數值與納入集合逐檔hash一致。<a href="publication_provenance.json">出版追溯</a>；<a href="PUBLISH.ps1">重建圖表指令</a>。</p>'
    report_text = report_text.replace('</h1>', '</h1>'+note, 1)
    (out/'REPORT.html').write_text(report_text, encoding='utf-8')
    save(out/'publication_provenance.json', dict(source_stage=report.relative_to(root).as_posix(), source_seal_sha256=digest,
        published_at=datetime.now().astimezone().isoformat(), code=provenance(),
        changes=['Individual axes have explicit positive headroom', 'Count labels have white backgrounds', 'Missing heatmap cells grey'],
        refitting=False, table_files_unchanged=len(table_files), numeric_tables_sha256={name:records[name] for name in table_files}))
    command = "$py = '"+str(Path(sys.executable))+"'\n& $py -u -B '"+str(Path(__file__))+"' `\n"
    command += "  --data-root '"+str(root).replace("'","''")+"' `\n"
    command += "  --report-stage '"+report.relative_to(root).as_posix()+"' `\n"
    command += "  --output '<研究根目錄下尚不存在的新出版階段絕對路徑>'\n"
    (out/'PUBLISH.ps1').write_text(command, encoding='utf-8-sig')
    run = load(out/'run.json')
    run['publication_source'] = dict(path=report.relative_to(root).as_posix(), seal_sha256=digest)
    run['publication_numeric_tables_unchanged'] = True
    save(out/'run.json', run)
    verify_archive(report, digest)


def main():
    p = argparse.ArgumentParser()
    for key in ('data-root','report-stage','output'):
        p.add_argument('--'+key, required=True)
    a = p.parse_args()
    root = Path(a.data_root).resolve()
    out = new_archive(root, Path(a.output))
    try:
        publish(root, source(root,a.report_stage), out)
        seal(out)
        print('SEALED_CONDITION_ACTIVITY_PUBLICATION')
        return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print('INCOMPLETE_PUBLICATION_SEE_STAGE_FAILURE')
        return 1


if __name__ == '__main__':
    sys.exit(main())
