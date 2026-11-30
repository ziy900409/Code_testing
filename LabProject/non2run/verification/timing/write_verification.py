"""Assemble software-only evidence verbatim; never reads study data."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def main():
    checks=json.loads((HERE/'CHECKS.json').read_text())
    impact=json.loads((HERE/'IMPACT.json').read_text())
    baseline=checks['baseline']
    # The trace tool's render output is pasted without hand-transcribing values.
    tracer=Path.home()/'.codex/skills/sci-code-verify/scripts/trace.py'
    # On the sandbox account, Path.home may differ from the skill owner's home.
    if not tracer.is_file():
        tracer=Path(sys.argv[1]) if len(sys.argv)>1 else tracer
    run=subprocess.run([sys.executable,'-B',str(tracer),'render',str(HERE/'trace_synthetic.json'),
                        '--vars','left,right,lo,hi','--predict','lo,hi','--doc-dir',str(HERE)],
                       capture_output=True,text=True,encoding='utf-8',check=True)
    lines=['# 時間、取樣與同步 · 檢核','',
           '候選與環境：見 [ENVIRONMENT.json](ENVIRONMENT.json)。方法不授予研究者簽核。',
           '規格在實作前建立，見 [SPEC.md](SPEC.md)。實作證據來自本目錄可重跑腳本與合成測試。','',
           '## 實作層（自動產生）','',
           f"M0：{baseline['run']} 項；失敗 {len(baseline['failures'])}；錯誤 {len(baseline['errors'])}；跳過 {baseline['skipped']}。",
           'Windows 符號連結權限限制的跳過沿用盤點測試；不掩蓋其他失敗。',
           '獨立判準：C3D writer + 二進位 header、逐樣本布林窗、解析定軸旋轉、Fourier 重取樣 oracle。',
           '角旋轉範圍限平滑小角定軸、無 quaternion 符號轉換；不推廣為任意真實動作已驗證。','',
           '| 錯誤副本 | assertion 失敗 | 執行錯誤 | 結果 |', '|---|---:|---:|---|']
    for r in checks['mutants']:
        lines.append(f"| {r['name']} | {len(r['failures'])} | {len(r['errors'])} | {r['status']} |")
    lines += ['', '錯誤注入只改暫存程式副本，執行全部現有測試；M0 先通過，未將載入失敗當作驗收成功。',
              '詳細失敗 test ID 與來源 hash 見 [CHECKS.json](CHECKS.json)。','',
              '## 符號表','',
              '| 變數 | 單位 | 意義 |','|---|---|---|',
              '| first / last | ezc3d frame | header 的原始影格編號；與檔案 1-based 標籤分開 |',
              '| i / count | sample | 陣列內 0-based 位置／樣本數 |',
              '| rate / t0 | Hz / s | 時鐘頻率與第一個樣本的時間 |',
              '| motion_event_s / emg_event_s | s | 同一事件在各時鐘的座標，須外部事實支持 |',
              '| start / stop | s | 包左不包右區間 |','',
              '## 執行追蹤（工具原文）','',run.stdout.strip(),'',
              '## 方法項目與學習需求','',
              '| 決策 | 替代 | 實測影響／證據 | 依賴概念與 judge | 判定 |', '|---|---|---|---|---|',
              '| 分期編號基準 | relative / ezc3d / C3D label | IMPACT.json 的合成影格差；真實候選留資料根目錄 | 影格慣例；未記錄 | 暫定 |',
              '| 事件與延遲 | 錄製原點／trigger／分期事件 | IMPACT.json 的已知偏移；真實事件未證明對應 | 同步錨點；未記錄 | 暫定 |',
              '| 正式窗長 | 主指標與中頻率分開 | 本階段只執行明確診斷窗；未推定正式分析窗 | 方法時窗；未記錄 | 暫定 |',
              '| 角微分 | header rate／已明確重取樣頻率 | 下列解析訊號影響；樣條 s 與座標慣例未驗證 | 角運動學；未記錄 | 暫定 |',
              '| EMG 重取樣 | polyphase／歷史 Fourier | 合成正弦 oracle、脈衝與原點檢查；真實資料未重取樣 | 重取樣邊緣；未記錄 | 暫定 |',
              '| CSV 缺失處理 | 排除／分段／重建 | 工具只報告及拒絕不合格時鐘，不替研究者選策略 | 時鐘缺失；未記錄 | 暫定 |','',
              '學習需求與閱讀定位見 [kb-drafts/KB-WRITES.md](kb-drafts/KB-WRITES.md)；KB 無對應 judge 紀錄，不修改外部 KB。','',
              '## 合成方法影響（腳本輸出）','','```json',json.dumps(impact,indent=2,ensure_ascii=False),'```','',
              '## 尚未覆蓋','',
              'MVC 肌群配對、峰值窗格、濾波、校正、quaternion 大角度與奇異點、統計、設備延遲／時鐘漂移。',
              '歷史 read_c3d 與 EMG 路徑覆蓋有可執行缺陷證據；沒有直接改寫原函式或產出科學指標。','',
              '## 研究者判定','',
              '| 方法項目 | 研究者的判定與依據 |','|---|---|','| 待補 | |']
    (HERE/'VERIFY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Software-only verification document assembled from executed evidence.')


if __name__=='__main__':main()
