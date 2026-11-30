"""Trace the pinned trial's blank timestamps to storage; outputs only to data root."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from clock_export_probe import dump
from native_origin import audit_pair
from repro_audit import sha256, inside, validate_destination
from timing_probe import snapshots, source_path


def search_records(root):
    extensions, candidates, errors = Counter(), [], []
    suffixes = {'.xml','.ini','.cfg','.config','.emt','.ewp','.emtx','.log','.txt','.json',
                '.db','.sqlite','.sqlite3','.set','.setup','.pdf','.docx','.xlsx','.png','.jpg','.delsys'}
    def onerror(error):
        errors.append(str(error))
    for folder, directories, files in os.walk(root, onerror=onerror, followlinks=False):
        directories[:] = [d for d in directories if not (Path(folder) == root and d == '6.Reproducibility') and not (Path(folder)/d).is_symlink()]
        for name in files:
            p = Path(folder)/name; extensions[p.suffix.lower()] += 1
            if name.startswith('~$'):
                continue
            if p.suffix.lower() in suffixes or any(v in name.lower() for v in ['trigger','export','setting','config','acqui']):
                if not inside(p, root) or p.is_symlink():
                    errors.append('Skipped external/symlink candidate: '+str(p.relative_to(root))); continue
                try:
                    stat = p.stat()
                    row = dict(path=str(p.relative_to(root)), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                        sha256=sha256(p), content_status='not_parsed')
                    if p.suffix.lower() in {'.xml','.ini','.cfg','.config','.emt','.ewp','.emtx','.log','.txt','.json','.set','.setup','.cap'} and stat.st_size < 2_000_000:
                        text = p.read_text(encoding='utf-8-sig', errors='strict')
                        matches = [dict(line=i+1,text=line) for i,line in enumerate(text.splitlines())
                                   if any(v in line.lower() for v in ['trigger','export','version','delsys','sample','channel','clock'])]
                        row.update(content_status='utf8_keyword_scan_only', keyword_lines=matches)
                    candidates.append(row)
                except Exception as e:
                    errors.append(dict(path=str(p.relative_to(root)), error=str(e)))
    return dict(scope='Recursive study root, excluding 6.Reproducibility and directory symlinks. No full participant analysis. Keyword scan is not semantic validation.',
                extension_counts=dict(extensions), candidates=candidates, errors=errors,
                unparsed_policy='Office/PDF/images/databases are inventoried, not presumed empty or irrelevant.')


def run(root, baseline, output):
    manifest = json.loads((baseline/'output_hashes.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if sha256(source_path(root, str((baseline/name).relative_to(root)))) != expected:
            raise ValueError('Baseline output hash mismatch.')
    previous = json.loads((baseline/'inputs_after.json').read_text(encoding='utf-8'))
    selection = json.loads((baseline/'selection.json').read_text(encoding='utf-8'))
    trials = [t for t in selection if t['system'] == 'Cortex']
    if len(trials) != 1:
        raise ValueError('One pinned Cortex selection required.')
    csv_path = source_path(root, trials[0]['sources']['emg'])
    hpf_path = source_path(root, str(csv_path.with_suffix('.hpf').relative_to(root)))
    relatives = sorted(set(previous) | {str(p.relative_to(root)) for p in baseline.iterdir() if p.is_file()})
    before = snapshots(root, relatives)
    if any(before[k] != v for k,v in previous.items()):
        raise ValueError('Prior sources changed.')
    dump(output/'inputs_before.json', before)
    (output/'selection.json').write_bytes((baseline/'selection.json').read_bytes())
    tools = Path(__file__).parent
    sources = {p.name:sha256(p) for p in tools.iterdir() if p.suffix in {'.py','.ps1','.cs'}}
    audit = audit_pair(hpf_path.read_bytes(), csv_path, output)
    dump(output/'storage_audit.json', audit)
    records = search_records(root)
    dump(output/'settings_search.json', records)
    inventory = subprocess.run(['powershell.exe','-NoProfile','-File',str(tools/'native_origin_inventory.ps1'),
        '-OutputPath',str(output/'installed_tools.json')], capture_output=True)
    (output/'inventory_stdout.bin').write_bytes(inventory.stdout)
    (output/'inventory_stderr.bin').write_bytes(inventory.stderr)
    if inventory.returncode:
        raise RuntimeError('Installed tool inventory failed.')
    # Working copy is deliberately separated from source and sealed by its hash.
    work = output/'official_reexport'; work.mkdir()
    copy = work/'input.hpf'; copy.write_bytes(hpf_path.read_bytes())
    if sha256(copy) != sha256(hpf_path):
        raise ValueError('Working copy differs.')
    dump(work/'STATUS.json', dict(status='not_executed', source_relative=str(hpf_path.relative_to(root)),
        input_copy_sha256=sha256(copy), reason='Installed component metadata being inspected; no documented compatible HPF import/export invocation verified yet.',
        current_version_is_not_historical_version=True))
    after = snapshots(root, relatives)
    dump(output/'inputs_after.json', after)
    if before != after or sources != {p.name:sha256(p) for p in tools.iterdir() if p.suffix in {'.py','.ps1','.cs'}}:
        raise ValueError('Source/tool changed during run.')
    # Settings files receive an independent after-hash as well.
    settings_after = {r['path']: sha256(source_path(root,r['path'])) for r in records['candidates']}
    dump(output/'settings_after.json', settings_after)
    if any(settings_after[r['path']] != r['sha256'] for r in records['candidates']):
        raise ValueError('Settings candidate changed during run.')
    dump(output/'run.json', dict(utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        baseline_relative=str(baseline.relative_to(root)), source_hashes=sources,
        inventory_exit_code=inventory.returncode, source_before_after_equal=before == after,
        scope='Same selection. Storage/reader evidence only; no causal hardware, acquisition or exporter verdict.'))
    lines = ['# 原生零值與空白時間來源追查', '',
        '沿用前階段 selection；以下是儲存與 reader 的核對，不是採集或硬體原因的確認。', '',
        '| 通道 | Native / CSV rows | reader 全位元一致 | 內部 missing runs | 尾端 missing runs |', '|---|---|---|---:|---:|']
    for r in audit['channels']:
        lines.append(f"| {r['channel']} | {r['native_samples']} / {r['csv_rows']} | {r['reader_bits_equal']} | {sum(x['position']=='internal' for x in r['missing_runs'])} | {sum(x['position']=='trailing' for x in r['missing_runs'])} |")
    lines += ['', '## 可核對產物',
        'storage_audit.json：每通道完整 payload hash、descriptor bytes、sample 範圍、全部 zero runs、missing runs 與 block 交集。',
        'sample_bytes.jsonl：全部 missing 列、前後兩列及每個 block 邊界；原 CSV token、原 sample index、byte offset、4-byte hex 與 reader hex。',
        'csv_raw_lines.jsonl：選取列及 header 的原始實體 bytes/base64/offset/hash；不是修復或重新匯出的 CSV。',
        'opaque_*.bin：event/index 完整原始區塊；僅核對 framing，payload 未解碼。',
        'settings_search.json：研究根目錄遞迴候選、原檔 hash、搜尋錯誤與尚未解析狀態。',
        'installed_tools.json：目前登錄版本、檔案版本、hash 與簽章；不是當年使用版本。',
        'official_reexport/STATUS.json：官方重新匯出執行狀態；input.hpf 僅為相同 HPF 的工作副本。', '',
        '## 證據界線',
        '逐 byte 相同且 sample identity 連續可排除本次 reader 自行填零或壓縮索引造成已定位的零值。',
        '空白時間欄屬 CSV 表示；HPF RandomDataChannel 不構成逐 sample 時間量測。',
        'zero/blank 的相關、run 長度、block 關係不能單獨判定採集佔位、匯出規則或硬體掉點。',
        '設定候選未解析不等於沒有設定。廠商一般文件不等於試次設定。',
        '維持 start-1、analog 相對 index/fs、t_EMG=t_C3D-T；未改正式窗、門檻、持續時間或重取樣。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--baseline', default='6.Reproducibility/export_clock_20261130_01')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    root, output = args.data_root.resolve(), args.output.resolve()
    try:
        validate_destination(root,output)
        baseline = (root/args.baseline).resolve()
        if not inside(baseline,root) or not baseline.is_dir() or (baseline/'INCOMPLETE').exists() or output.exists():
            raise ValueError('Invalid baseline/existing destination.')
        output.mkdir(parents=True,exist_ok=False)
    except (ValueError,OSError):
        print('Origin audit not started: invalid destination/baseline.'); return 2
    marker = output/'INCOMPLETE'; marker.write_text('Audit incomplete.\n',encoding='utf-8')
    try:
        run(root,baseline,output)
        dump(output/'output_hashes.json', {str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p != marker})
        marker.unlink()
        print('PASS storage audit complete; causal and method questions remain unresolved.'); return 0
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('Origin audit incomplete; details only in requested data-root output.'); return 1


if __name__ == '__main__':
    raise SystemExit(main())
