"""Postseal scalar checks plus explicit fallback metadata and availability review."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
UNIT = HERE.parents[1]
sys.path.insert(0, str(UNIT/'tools'))
from reproduction_io import load, dump, source, sha, snapshot, verify_archive, new_archive, seal, no_links
from performance_motion_sources import point_data
from motion_time_validation_run import validate, freeze, write


def main():
    ap = argparse.ArgumentParser();ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--report', required=True);ap.add_argument('--report-seal', required=True)
    ap.add_argument('--output', type=Path, required=True);args = ap.parse_args()
    no_links(args.output.absolute(), args.data_root.absolute())
    root = args.data_root.resolve();output = args.output.resolve()
    if not output.is_relative_to(root/'6.Reproducibility'):raise ValueError('PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY')
    report = source(root, args.report);verify_archive(report, args.report_seal)
    out = new_archive(root, output);config = load(HERE/'analysis_config_02.json')
    run = validate(root, out, args, config)
    fallback = []
    for row in load(report/'c3d_inventory.json'):
        if row['metadata_status'] != 'UNRESOLVED':continue
        p = source(root, row['path']);before = snapshot(p)
        assert before['sha256'] == row['sha256']
        result = dict(path=row['path'], sha256=before['sha256'], lightweight_reason=row['metadata_reason'])
        try:
            points, residual, meta = point_data(p)
            result.update(status='METADATA_RECOVERED_WITH_EXISTING_FALLBACK_READER', metadata=meta)
            del points, residual
        except Exception as exc:
            result.update(status='METADATA_STILL_UNRESOLVED', reason=type(exc).__name__+':'+str(exc))
        assert snapshot(p) == before
        result['physical_reference_status'] = 'NOT_ESTABLISHED_NO_INDEPENDENT_MEASUREMENT'
        fallback.append(result)
    dump(out/'fallback_metadata_checks.json', fallback)
    archives = [];zip_inputs = {}
    for folder in ('1.Motion', '2.Video', 'photo'):
        for path in sorted((root/folder).rglob('*.zip')):
            name = path.relative_to(root).as_posix();before = snapshot(path);zip_inputs[name] = before
            row = dict(path=name, sha256=before['sha256'], extracted=False,
                reference_status='ARCHIVE_DIRECTORY_ONLY_NOT_VALIDATED_REFERENCE')
            try:
                with zipfile.ZipFile(path) as z:
                    row['entries'] = [dict(name=i.filename, bytes=i.file_size, crc=i.CRC) for i in z.infolist() if not i.is_dir()]
            except Exception as exc:row['error'] = type(exc).__name__+':'+str(exc)
            assert snapshot(path) == before;archives.append(row)
    dump(out/'zip_inventory.json', archives);dump(out/'zip_inputs_unchanged.json', zip_inputs)
    images = load(report/'images_inventory.json');docs = load(report/'documents_inventory.json')
    media = load(report/'video_inventory.json');c3d = load(report/'c3d_inventory.json')
    recovered = sum(r['status'] == 'METADATA_RECOVERED_WITH_EXISTING_FALLBACK_READER' for r in fallback)
    summary = dict(c3d=len(c3d), lightweight_unresolved=len(fallback), recovered=recovered,
        image_extension_candidates=len(images), readable_image_headers=sum('error' not in r for r in images),
        unreadable_image_candidates=sum('error' in r for r in images),
        office_document_statuses=dict(Counter(r['status'] for r in docs)),
        videos=len(media), nominal_video_rates=[r.get('nominal_rates_hz') for r in media if r.get('nominal_rates_hz')],
        confirmed_independent_physical_references=0)
    dump(out/'reference_review.json', summary)
    write(out/'REFERENCE_REVIEW.md', '# 參考可用性覆核\n\n'+
        f'C3D {len(c3d)}份；輕量metadata未解析{len(fallback)}份，既有後備讀取器恢復{recovered}份，逐筆見fallback_metadata_checks.json。讀取器問題與缺獨立實驗參考分開。\n\n'+
        f'影像副檔名候選{len(images)}份，其中header可讀{summary["readable_image_headers"]}份、不可讀{summary["unreadable_image_candidates"]}份。候選數不等於實際照片數；附屬檔及錯誤均保留。接觸表只作視覺線索，不提供速度真值。\n\n'+
        '已讀原生Word／試次表提供貼點、問卷、試次安排及產品回饋等內容，未建立可核實的實體滑鼠固定、已知速度、精度或同步證據。PDF／未解碼影片／未OCR影像保留未核實，不宣稱不存在額外資訊。\n\n'+
        f'ZIP封裝{len(archives)}份另存完整檔案目錄、CRC及容器SHA256；未解壓／驗證內含影像或紀錄，不依內含檔名製造真值。\n\n'+
        '影片容器的像素尺寸、名義影格率及時長不能證明實體滑鼠空間解析度、同一C3D或同步誤差；片段0.05／0.10秒的真實可分辨性仍未建立。\n\n'+
        '相機／校正側錄與原生fs只是配置線索，沒有獨立精度證書及對應操作區間。固定、慢速、較快、切換、短片段五種情境均無已確認的獨立定量參考；不進行真實分類準確率計算。\n\n'+
        '兩項指標可靠性、六T與片段規則仍暫定；兩儀器及新舊配置的外推未確立。不得以剛性距離控制取代共同平移誤差或手指皮膚全部誤差。\n\n'+
        '本覆核與既有validate共享archive hash及C3D reader；獨立純量核對曝光、索引、CSV/JSON及原封存表身分；沒有創造物理真值或代填status.judge。\n')
    run['fallback_metadata_recovered'] = recovered;run['fallback_metadata_checked'] = len(fallback)
    freeze(out);dump(out/'run.json', run)
    def q(v):return "'"+str(v).replace("'", "''")+"'"
    cmd = '& '+q(sys.executable)+' -B '+q(out/'code/verification/motion_time_validation/postseal.py')
    cmd += ' --data-root '+q(root)+' --report '+q(args.report)+' --report-seal '+q(args.report_seal)
    cmd += ' --output '+q(output.parent/(output.name+'_REPLAY_NEW_NAME'))
    write(out/'RUN.ps1', cmd+'\n')
    verify_archive(report, args.report_seal)
    print('PASS_INDEPENDENT_REFERENCE_AUDIT_POSTSEAL', seal(out))


if __name__ == '__main__':main()
