# Asymmetry 交接：官方來源確認後的 MVC 參考表驗證

## 目前狀態

- 使用者要求先提供 handoff prompt；在此停止分析工作，保留未提交變更。
- HEAD：`3e86dd6cc0dce62d72a11921422858e485000097`，前一階段已 commit，未 push。
- 工作目錄：`C:/Users/Hsin.YH.Yang/BenQ/03_external/gitgit/Code_testing`。
- 研究根目錄：`C:/Users/Hsin.YH.Yang/BenQ/01_UR_Lab/2025_02 Asymmetry`。
- 新研究者確認：既有轉換全部使用 Delsys 官方工具。接受為來源事實；當年版本／選項、缺失成因、硬體完整性及研究方法沒有因此確認。
- 受控重新匯出只保留為匯出成因的補充比較，不再阻擋獨立的其他科學單元。

## 已有變更與設計

本輪選擇不依賴重新匯出／正式任務窗的 MVC 參考表核對；只沿既有 selection 兩套來源，不做真實 iMVC。

未提交的新檔案，必須保留：

- `tools/mvc_reference.py`：`audit_reference` 驗證唯一精確 Max value 標籤、每通道有限正分母及表內最大值；`align_reference` 僅作精確同名／唯一通道對齊。
- `tools/mvc_reference_probe.py`：唯讀 MVC 工作簿／已保存 raw channel 標籤，原 cell／公式/cache、副本、來源 hash 只寫研究目錄；AST 只讀固定候選命名字典。
- `tests/test_mvc_reference.py`。
- `verification/mvc_reference/{SPEC.md,checks.py,inputs.py,SPEC_CHECKS.json}`。
- 本 handoff 及 PROGRESS 的追加紀錄。

規格先寫；暫存參考實作沒有放進 repo。正式實作不以最後列或欄位位置猜分母，不用 dropna／填值掩蓋無效 cell。
候選命名字典是歷史碼證據，未核可實際貼點；raw 次序不同不代表 processing_data 次序不同或當年必然錯配。

## 已執行驗證

專案 Python：`LabProject/non2run/.venv-analysis/Scripts/python.exe`。

```powershell
& $py -B -m unittest discover -s LabProject/non2run/tests -p test_mvc_reference.py -v
& $py -B LabProject/non2run/verification/mvc_reference/checks.py
```

- 新單元測試 6 項通過；獨立已知答案 3 項通過。
- SPEC_CHECKS：暫存參考實作 3 項通過，6 類參考實作 mutation 皆有 assertion failure、無 errors。
- **尚未對正式實作跑 mutation、全體回歸、合成 trace／impact、VERIFY 或本輪 repo guards。** 不把參考實作 mutation 當正式模組驗證。
- 前一已提交階段基線為 63 項，62 通過、1 項權限跳過；不能將此數字當本輪完整回歸。

## 中斷的真實 probe 狀態

先前啟動工具呼叫被對話中斷，但 probe 已產生完整封存：
`6.Reproducibility/mvc_reference_20261201_01/`。

- 已有 `REPORT.md`、`mvc_tables.json`、`candidate_mapping.json`、`researcher_confirmation.json`、兩份工作簿副本、selection、來源前後 hash、run 與 FINAL_HASHES。
- 沒有 INCOMPLETE 或 failure.txt；交接前唯讀核對 FINAL_HASHES 與目前工具 hashes 通過。
- 表內檢查**不是全部通過**；未通過項含 `invalid_denominator`，請直接讀真實報告的 errors 與對應原 cell。
- `align_reference` 在 reference 無效時直接返回 `invalid_reference`。不得將此類 alignment 失敗解釋成已證明通道命名不匹配。
- 完整真實判定與任何來源名稱、cell、數值只在研究目錄；不複製進 repo 或此 handoff。
- 此階段目錄已封存，不覆寫或追加；需要新計算／重跑另取不存在的新階段名稱。

## 保持的限制

- 遵循使用者 AGENTS.md 與 sci-code-verify；`.codegraph/` 不存在，本輪已確認，不自行建立索引。
- 科學候選固定 `2ec841e6373529f807b6a1c1b56a57ead5189eef`；只用 git show／AST，沒有切換或執行舊主科學流程。
- 實作、檔案證據、因果與研究方法四層分列；新方法無研究者 judge，暫定。
- start-1、analog 相對 index/fs、t_EMG=t_C3D-T 不變，不重扣 first_frame；不改正式窗／EMG 重取樣／目標頻率。
- 不填／插值／裁短原訊號，不解碼 event/index/ANB，不從零值／空白推定硬體掉點。
- 不安裝／更新、啟用授權、接硬體、採集或聯絡第三方。沒有必要重啟官方 GUI。
- 程式、合成證據、一般文件只放 non2run；真實識別／數值／設定／操作／報告只放研究根目錄。額外寫入依權限工具申請，不改寫 repo 來繞過。
- 不跑完整 12 人分析或統計，不為 Excel 調參；保持舊 CHECKS／trace／封存不動。
- 官方入口前階段：本次可進主視窗，legacy HPF 匯入入口未取得；舊重新匯出五項比較仍 NOT_RUN。研究者新確認不將 NOT_RUN 改成 PASS。
- 前一階段還有外部簡報與舊擷取 hash 不同；完整舊文件來源驗證失敗與 core view 排除範圍已明列，不撤銷／覆寫該事實。
- 同 session 已讀 KB 本機 origin/main `ee995dc044055dec360f48566f0ee214e89ce0ca`；未 fetch／更新外部 KB。MVC 命名／分母方法未取得 judge。

## 接下來三步

1. 先檢查實際 HEAD／git status；讀 SPEC 與真實 mvc_tables.errors／原 cell，查明無效分母的檔案層原因。保存證據，不直接修表或猜分母；任何新計算先追加 SPEC，輸出到全新研究階段。
2. 完成正式模組 M0、全體回歸、6 類 mutation 的 repo／checks assertion 與 errors 分欄、合成 trace／impact、VERIFY；不重跑舊證據產生器。補足 probe 的獨立來源／算術核對，保留未通過者的拒絕狀態。
3. 更新 PROGRESS、REPRODUCTION_PLAN、CORTEX_TIMING_DECISIONS、ANALYSIS_ENVIRONMENT，清楚記載官方來源確認及受控重新匯出不再阻擋獨立工作；完成 UTF-8／資料隔離／新舊封存 guards 後，僅 commit 程式、合成證據與一般文件，不 push。未具備方法依據前不接正式 iMVC。

## 啟動指示

下一個 session 先讀本檔，再讀 `verification/mvc_reference/SPEC.md` 與研究階段 REPORT／mvc_tables；若現況不同，以實際檔案為準並記錄差異。

## 續接完成註記（2026-12-01）

上文保留為續接前的歷史狀態；目前以 PROGRESS「最新交接：mvc_reference」及本單元 VERIFY／GUARDS 為準。
正式模組 mutation、全體回歸、合成 trace／impact 與隔離驗收已完成；程式與合成證據準備一併提交，不 push。
現行獨立檔案診斷在研究根目錄 `6.Reproducibility/mvc_reference_20261201_04/`；前面失敗／成功輪次原狀保留。
檔案層的公式／cache 診斷沒有改變嚴格 reference 拒絕或新增方法核可；正式 iMVC 尚未接入。
