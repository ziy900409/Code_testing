# 獨立分段驗證入口

只驗證方法；工程、參考充分性與研究判定分列。新程式不估 Score、不改舊指標或來源；研究者 status.judge 留白。
先讀 SPEC.md、SPEC_02.md、FORMAT.md 及 COLLECTION_PLAN.md。現行設定為analysis_config_02.json；原設定保留，唯一參數差異為增加200 Hz合成fs。純合成工程證據可放本單元；真實清單、標註、例外與結果必須放研究根新階段。

## 執行

以下從版本庫根執行；使用既有 .venv-analysis。$studyRoot請設為研究資料根，不安裝或更新套件。

```powershell
$analysisPython = (Resolve-Path 'LabProject/non2run/.venv-analysis/Scripts/python.exe').Path
$entry = 'LabProject/non2run/tools/motion_time_validation_run.py'
$studyRoot = 'C:/Users/Hsin.YH.Yang/BenQ/01_UR_Lab/2025_02 Asymmetry'

# 純合成驗收（請填尚不存在的輸出名稱）
& $analysisPython -B LabProject/non2run/verification/motion_time_validation/engineering.py --output LabProject/non2run/verification/motion_time_validation/evidence_NEW

# 固定上游seal的參考盤點；--engineering須為本版本PASS工程證據
& $analysisPython -B $entry audit --data-root $studyRoot --engineering LabProject/non2run/verification/motion_time_validation/evidence_NEW --output (Join-Path $studyRoot '6.Reproducibility/motion_reference_audit_NEW')

# 補錄資料到位後：複製template至新補錄階段，填實驗證據及政策hash，再執行
& $analysisPython -B $entry reference-check --data-root $studyRoot --manifest '6.Reproducibility/NEW_COLLECTION/reference_manifest.json' --output (Join-Path $studyRoot '6.Reproducibility/motion_reference_check_NEW')
& $analysisPython -B $entry references --data-root $studyRoot --manifest '6.Reproducibility/NEW_COLLECTION/reference_manifest.json' --output (Join-Path $studyRoot '6.Reproducibility/motion_reference_comparison_NEW')

# 封存後檢查：明示audit相對路徑及FINAL_HASHES.json的SHA256
& $analysisPython -B $entry validate --data-root $studyRoot --report '6.Reproducibility/motion_reference_audit_NEW' --report-seal 'AUDIT_SEAL_SHA256' --output (Join-Path $studyRoot '6.Reproducibility/motion_reference_validation_NEW')
```

每階段保留完整 frozen code、code_version.json、RUN.ps1、run.json及FINAL_HASHES.json。重播用交付內RUN.ps1，輸出名稱必須未存在；禁止續寫既有階段。
政策JSON內容：config_sha256（本單元analysis_config_02.json的實際bytes）、setting_c3d_sha256及acceptance_c3d_sha256陣列、frozen_before_acceptance=true、confirmed_by。
政策檔在驗收前建立並封存；布林欄是研究者聲明，不由檔案日期推斷。政策未驗、分割交叉、場景不足時不能宣稱完整獨立驗收。
reference-check／references即使成功寫出比較，也不自動變成方法通過；方法誤差預算仍為null，需另開規格及研究者判定。

## 證據導航

SPEC_REFERENCE.json為實作前僅針對彙整契約的暫存參考鑑別，不聲稱整條管線的獨立實作。
evidence_01保留首輪突變中測試None數值造成的error；不得算攔截。修正測試斷言後另建evidence_02，不覆寫原件。
初版合成32個錄製涵蓋四fs；SPEC_02增加200 Hz後為40個錄製、五fs。涵蓋靜止／慢速／快移／切換／短島短隙／等門檻，以及假設σ=0.1mm獨立／共模擾動；全部六T保留，不以穩定性選T。
BA在精確等門檻時可有浮點分類差異，independent_checks.json逐筆保留；同一數值的逐元素oracle另驗，不把此差異隱藏為零。
既有來源、規格與工程證據bytes以BASELINE.json查核；新單元.gitattributes關閉文字轉換，外部來源以完整SHA256前後核對。

```mermaid
flowchart LR
  accTitle: 獨立參考驗證閘門
  accDescr: 工程證據、參考充分性及研究者判定各自保留；缺參考轉補錄而非開啟Score。
  A[固定seal上游] --> B[參考盤點]
  C[合成及突變] --> D[工程判定]
  B --> E[身分 精度 同步 配置]
  E --> F[獨立比較或不可估]
  F --> G[研究者方法判定]
  E --> H[補錄及待確認事實]
```
