"""Write new UTF-8 engineering documentation from executed evidence, without shell encoding."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
reg = json.loads((HERE/'evidence_01/REGRESSION.json').read_text())
mut = json.loads((HERE/'evidence_01/MUTATIONS.json').read_text())
trace = (HERE/'TRACE.md').read_text(encoding='utf-8')
text = f'''# 動作時間結構 · 工程檢核02

實作驗收與研究方法分開；方法均 PROVISIONAL。KB 的微分、濾波與剛性追蹤概念 judge 均 null，不代研究者核可。

## 執行結果

全庫 {reg['tests']} tests，failures={reg['failures']}，errors={reg['errors']}，exit={reg['exit']}。
正式18項合成檢查；{len(mut['rows'])-1} 種突變在暫存副本皆被 assertion 攔下，errors=0。
repository 套件引用同一驗收案例；數值 oracle 為獨立 BA 濾波、逐元素片段掃描及 statsmodels。
參考階段只對5項片段／時間／索引案例進行鑑別，4種突變攔截；不宣稱整條管線都有獨立參考實作。
首份 VERIFY.md 的繁中字串受 PowerShell stdin 編碼損壞，僅保留為失敗工程產物；本檔以 UTF-8 Python 檔案輸出修正，不覆寫原件。

## 方法項

| 決策 | 替代方案 | 影響範圍 | 概念／judge | 判定 |
|---|---|---|---|---|
| 三標記群XY等權質心 | 其他標記群／實體中心 | 研究區recordings/rigidity_controls | rigid-body-cluster-tracking/null | 暫定 |
| 原濾波及前向區間速度 | 其他cutoff／中央差分 | BA oracle、原生fs及邊界敏感度 | residual-analysis-cutoff、numerical-differentiation-noise/null | 暫定 |
| 固定門檻網格、最短片段／合併 | 獨立靜止真值門檻 | threshold_sensitivity及perturbation_sensitivity | speed-threshold-identifiability/待建立 | 暫定 |
| CR1與八項比較家族 | 其他小群聚方法 | 純合成statsmodels oracle；真實Score閘門未開 | clustered-within-person-inference/待建立 | 暫定 |

學習需求只留本專案：靜止真值、噪聲共模、微分邊界、時間分母與群聚模型；不更新KB，不提升status。

## 執行追蹤（render原文）

{trace}

## 研究者判定

| 方法項 | 判定 | 日期 |
|---|---|---|
| 全部暫定方法 | | |
'''
with (HERE/'VERIFY_02.md').open('x', encoding='utf-8') as f:
    f.write(text)
print('UTF8_VERIFY_02_WRITTEN')
