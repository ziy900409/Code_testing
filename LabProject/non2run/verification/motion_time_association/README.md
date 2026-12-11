# 動作時間結構與表現：探索性關聯

本輪使用者於2026-12-10明確授權依先前建議實作探索性關聯，並要求所有工作留下其他AI可理解的紀錄。本單元不覆寫舊分析或關閉中的舊Score gate，不將方法提升為已驗證。

## 其他agent的閱讀順序

1. `HANDOFF.md`：目前狀態、已完成與下一步。
2. `SPEC.md`、`analysis_config.json`：本輪凍結後的研究問題、模型、集合、家族與界線；尚未產生時禁止實際關聯擬合。
3. `DECISIONS.md`：授權、方法及工程決策；必須區分提案與已固定設定。
4. `TASKS.md`：擁有者、檔案範圍、介面及依賴。
5. `EXECUTION_LOG.jsonl`：主控append-only事件與前一事件hash。
6. 各子單元的`WORKLOG.md`、SPEC、checks、VERIFY及工程證據。

實際資料、來源ID、數值結果、例外與private worklog只寫研究根目錄下新6.Reproducibility階段。版本庫只保留通用程式、規格與純合成證據。沿既有.venv-analysis，不安裝或更新依賴，不執行歷史driver、不自動commit/push。

```mermaid
flowchart LR
    accTitle: 可追溯的探索性關聯實作
    accDescr: 先固定規格與驗收，各單元留紀錄，再依序預檢、分析、獨立核對與封存。
    A[使用者授權與事前規格] --> B[來源及配對]
    A --> C[已知答案與scratch鑑別]
    C --> D[模型及集合實作]
    B --> E[工程與來源預檢]
    D --> E
    E --> F[探索性分析及固定敏感度]
    F --> G[獨立重算與繁中交付]
```
