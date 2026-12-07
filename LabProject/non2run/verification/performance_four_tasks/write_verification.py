"""Paste measured synthetic evidence, never rewrite an existing VERIFY."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    checks=json.loads((HERE/'evidence_01/CHECKS.json').read_text(encoding='utf-8'))
    regression=json.loads((HERE/'REGRESSION.json').read_text(encoding='utf-8'))
    smoke=json.loads((HERE/'report_smoke_02/REPORT_ACCEPTANCE.json').read_text(encoding='utf-8'))
    rows=['|突變|repo assertions|repo errors|checks FAIL|checks errors|assertion攔截|',
          '|---|---:|---:|---:|---:|---|']
    for r in checks['cases']:
        rows.append(f"|{r['case']}|{r['repo']['failures']}|{r['repo']['errors']}|{r['checks']['failures']}|{r['checks']['errors']}|{r['killed_by_assertion']}|")
    m0=checks['cases'][0]
    text=f'''# 四任務增量 · 實作檢核

## 結論

實作層：合成驗收 {'PASS' if checks['passed'] else 'FAIL'}；方法層維持 PROVISIONAL，沒有提升研究者 status.judge。
M0：{m0['repo']['tests']}項、assertion={m0['repo']['failures']}、errors={m0['repo']['errors']}；完整回歸：{regression['tests']}項、failures={regression['failures']}、errors={regression['errors']}、skip={regression['skipped']}。
完整純合成報告：{smoke['figure_pairs']}組PNG/SVG；四任務面板與SmallFlick圖均檢查，字形／非空／連結通過。
首個smoke fixture漏寫CSV而被拒絕，保留失敗紀錄；report_smoke_02為通過證據。沒有以errors當kill。

## 符號與單元

|符號|變數|形狀／單位|意義|
|---|---|---|---|
|M2(t)|raw[:,1]|n×3、來源長度單位|滑鼠標記，與中指標記分開|
|invalid(t)|mask|n布林|只對M2缺失幀重建|
|[lo,hi)|raw_indices|原樣本半開範圍|start−1起完整任務窗|
|RMS|rigidity_rms_mm|mm|有效幀重建與原觀測差|
|m|family|固定整數|8／12／12／18／24，不因不可估縮小|

## 追蹤

舊相同合成輸入：

```text
{(HERE/'TRACE_DIFF.md').read_text(encoding='utf-8-sig').strip()}
```

新M2組裝執行追蹤見 [TRACE](TRACE.md) 與 trace_synthetic.json；不是人工敘述的數字。

## 已執行checks及突變

```text
{m0['checks']['output'].strip()}
```

{chr(10).join(rows)}

原始exit／assertion／errors分欄見 [CHECKS](evidence_01/CHECKS.json)。來源契約的checks與repo共用純合成fixture，不能冒稱兩份獨立來源oracle；剛體Horn、statsmodels、paired t與手算SD／範圍為獨立數值判準。
範圍offset突變由非零來源起點的repo測試攔截；checks的零起點不具該鑑別力，照實列出。

## 方法項與影響

|決策|替代|實測影響|依賴概念|status.judge|判定|
|---|---|---|---|---|---|
|四任務固定家族|原三任務家族|IMPACT.json families|多重比較|未提升|暫定|
|主分析不補值|SmallFlick M2重建|IMPACT.json primary_occluded_window_accepted／reconstructed_area|缺失／剛體|未提升|暫定|
|沿既驗100有效幀與錨點門檻|99幀／放過無效錨點|CHECKS對應突變|有效性與可識別性|未提升|暫定|
|sample SD ddof=1|ddof=0|IMPACT.json sample_sd／mistaken_ddof0|重複試次變異|未提升|暫定|

IMPACT為假設的合成軌跡，不是同批研究資料極值或生理門檻。既有FE／CR1／SVD、濾波與角度kernel沒有改方法。
學習需求：yaw不等於完整3D、剛性品質與遮擋偏差、小群聚CR1、不劣性margin須有外部依據；只留本專案。
真實資料核對及seal另存研究根；本文件不保存真實身分、來源路徑或研究數值。

## 研究者判定

|項目|研究者判定|
|---|---|
|方法適用性| |
|原穩定／靈活研究假設| |
'''
    with (HERE/'VERIFY.md').open('x',encoding='utf-8') as f:f.write(text)
    print('FOUR_TASK_VERIFY_WRITTEN_FROM_EXECUTED_EVIDENCE')


if __name__=='__main__':main()
