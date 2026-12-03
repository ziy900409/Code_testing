# 十二人原始 EMG 與 M–R 探索續作紀錄

更新：2026-12-03（Europe/Amsterdam）。實作提交 `3602347`；後續僅條件活動支線提交 `c4a4c01`。本文件只記工程狀態、入口與限制；受試者識別、實測有效筆數、科學結果、實際封存路徑及 seal 維持只在研究資料根目錄。

## 已完成與範圍

已依來源完整性封存建立並執行十二人一致原始 EMG 處理、MVC 候選參考、品質／缺失／同步分類、四任務 B 對照、M–R 夾角人內探索、敏感度、圖表與繁中 HTML 報告，並完成代表實檔獨立核對與最終封裝。原始處理不因成績缺值排除；角度無效只阻擋角度關聯。

這不是完整歷史主程式所有端點的重現，沒有分析 EMG 是否解釋角度與成績的關聯。正式 `%MVC` 未成立，新 MVC 候選比值保持暫定；部分原始通道因正式窗時間支撐未通過而拒絕，不能把十二人來源存在當成十二人每項比較都有效。

## 程式、規格與驗收對照

| 檔案 | 已實作與記錄內容 |
|---|---|
| [emg_cohort.py](../../tools/emg_cohort.py) | Intel 浮點 C3D memory map、analog 尺度／偏移、具名通道設定、區段／同步換算、原 fs 濾波、RMS／品質旗標、新 MVC 候選參考與配對效果 |
| [emg_cohort_run.py](../../tools/emg_cohort_run.py) | 讀取封存來源、CSV／HPF 單位證據、逐通道時間窗、MVC 候選、全部任務處理、拒絕理由、輸入前後 hash、程式快照與封存 |
| [emg_cohort_analysis.py](../../tools/emg_cohort_analysis.py) | 同人條件內試次等權平均、各 B 對比獨立配對、人固定截距及條件調整的人內角度模型、cluster 區間與逐人留一 |
| [emg_cohort_sensitivity.py](../../tools/emg_cohort_sensitivity.py) | 歷史 notch、邊界、整流均值、新參考比值及完整條件試次集合敏感度 |
| [emg_cohort_validate.py](../../tools/emg_cohort_validate.py) | 每人按最小來源檔案規則選一筆，使用 ezc3d、BA 濾波與獨立區段判準核對；重核實際輸入 hash |
| [emg_cohort_report.py](../../tools/emg_cohort_report.py) | 配對／模式／角度及模型診斷圖、有效資料與品質表、MVC／同步對照、舊版本固定倍率診斷、繁中 HTML |
| [emg_cohort_publish.py](../../tools/emg_cohort_publish.py) | 由封存分析封裝最終報告，加入濾波敏感度解讀與圖例；數值 CSV 不重估 |
| [test_emg_cohort.py](../../tests/test_emg_cohort.py) | 手算同步／區段、頻率響應與振幅尺度、MVC 比值、C3D 獨立 reader、以人為單位的配對與已知人內斜率 |
| [SPEC](SPEC.md)、[VERIFY](VERIFY.md)、[CHECKS](CHECKS.json)、[IMPACT](IMPACT.json) | 規格、合成基線與突變驗收、方法暫定狀態及合成影響量測 |
| [inputs](inputs.py)、[trace](trace_synthetic.json)、[TRACE](TRACE.md)、[verify_synthetic](verify_synthetic.py)、[write_verification](write_verification.py) | 純合成輸入、實際 line trace 與可重建的驗收／文件產生程式 |

原始合成 M0 六項通過，五種錯誤突變均由 assertion 揭露且無 errors；非以 crash 當作抓到錯誤。真實資料另以代表來源的讀值、時鐘、區段與 BA 濾波核對，實際範圍與計數見研究封存。這是實作驗收，不是硬體同步、MVC 方法核可或獨立研究重複。

VERIFY 中「尚未提交」描述證據產生當時的基線，實作現已在 `3602347`。研究階段執行先於提交，不能只因 metadata HEAD 較早就認定來源錯誤；應核對當次工具快照／hash。既有 SPEC／CHECKS／trace／VERIFY 不為補進度而重寫。

## 研究者決策與限制

| 項目 | 可採用的事實 | 仍需保留的界線 |
|---|---|---|
| 任務起點／時長 | Vicon 第一樣本就是任務起點；GridShot 150 秒，其餘三任務 20 秒 | 原始階段的起點 provisional 標籤由報告決策檔明示取代，數值窗不變；窗長不是 Cortex 硬體同步證明 |
| Cortex 時間 | `S=(start−1)/fm`、`T=trigger_index/fa`、各通道 EMG 窗 `[S−T,S−T+D)` | 不重扣 first_frame、不補時鐘、不縮短正式窗；觸發偵測參數適用性及延遲／漂移仍暫定 |
| MVC | 研究者未指定有效收縮時段；新候選參考為全部有效原始候選的最大完整 0.5 秒 RMS | `raw_MVC_reference_ratio_percent` 不是已確認方法的 `%MVC`；高比值僅標示，不據此排除 |
| 通道／貼點 | 原始階段依具名通道；後續條件支線已取得指定 Sensor Name 工作表與研究者明確編號差異確認 | 新確認只適用其明示來源與開關，不覆寫原始封存的待補判定，也不解決同步／MVC |
| 處理方法 | 原 fs 二階 Butterworth `20/.802–450/.802 Hz`、雙向 odd pad15；主分析不加儀器特有 notch | 方法仍暫定；notch 敏感度可能改變方向，不能只解讀主圖 |
| 舊摘要與頻率 | 舊表只作來源／版本／可比性核對，不混入十二人新原始結果；MedFreq 保留斜率語意 | 固定倍率相容不證明 MVC 分母；時間單位未確認的斜率不能直接稱中位頻率 |

後續條件支線已記錄 Cortex 延遲／漂移沒有可用紀錄；不能把它改寫成已驗同步。貼點的新依據見其 SPEC 與研究封存 `sensor_mapping.csv`／來源 hash。沒有方法 judge 的項目持續暫定；不由關聯推論因果，不做逐時間點時序因果分析。

## 與後續條件支線的差別

本支線的 B 比較先形成同人／條件的 RMS 平均，再分析 `log2(C/B)`，使用精確 sign-flip 與人內差值的符號對稱假設。角度模型為 `log(RMS) ~ subject + condition + theta_W`；`theta_W` 為人內中心化角度，以受試者 cluster 計算近似區間。固定多重比較 family、小樣本、儀器／批次與濾波限制依 SPEC／報告保留。

後續 [條件活動 HANDOFF](../emg_condition_activity/HANDOFF.md) 不新增角度、成績、MVC 或濾波計算，採精確符號檢定，檢定非零人內差值的正向機率，與 sign-flip 的假設及對象不同，不能混寫同一個 p 值。此支線補方向人數、共同肌群受試者集合、冗餘與候選排序；正式正規化主指標不可估計時保留缺口表，探索性 raw RMS 比值不升格替代。

## 封存如何找回

具體目錄與 seal 只讀研究根目錄 `6.Reproducibility`。舊導航 policy／CATALOG 不一定收錄新階段，不能據此宣稱尚無 EMG 分析；也不能把日期最大或序號最大的目錄自動當成 current。

1. 從已交付最終報告查 `publication_provenance.json.analysis_stage/analysis_seal` 及 `run.json.publication_source`，回到數值分析封存；核對自身 `FINAL_HASHES.json` 與 CSV 不變證據。
2. 數值分析的 `run.json.raw_stage/raw_seal_sha256` 定位原始重算；`independent_validation.json` 定位獨立核對，逐一核對固定 seal。原始流程與條件流程的 metadata 欄名不同，不能猜同一 schema。
3. 原始階段查 `archive_inputs.json`、`inputs_before/after.json`、`parameters.json`、`code_version.json`，回查來源完整性與同區段角度封存。
4. 獨立核對查 `independent_checks.json`、`source_recheck.json`、`run.json`；適用範圍是代表來源及其可用通道，不是每條真實波形的第二次完整重算。
5. 最後讀 `trial_channel_results.json/.csv`、`trial_lineage.json`、MVC 候選與選取表，以及報告的有效資料、配對、模型、敏感度、品質與決策表。缺失／拒絕仍保留，不因出版而補值。

## 下一輪操作

先讀本檔、[README](README.md)、SPEC／VERIFY，再核對研究封存與當前工作樹。工作樹中來源完整性工具的未追蹤檔案另行保留，已有封存輸入不等於其產生工具已提交。

只需確認實作時，使用不覆寫舊證據的單元測試：

```powershell
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
& $py -B -m unittest discover -s LabProject/non2run/tests -p 'test_emg_cohort.py' -v
& $py -B -m unittest discover -s LabProject/non2run/tests -p 'test_cortex_timing.py' -v
& $py -B -m unittest discover -s LabProject/non2run/tests -p 'test_timing.py' -v
```

`verify_synthetic.py`、`write_verification.py` 會寫 CHECKS／IMPACT／VERIFY；不得當成一般原地重跑命令。需新增證據時先建立完整暫存副本／新驗證單元，保留既有 bytes，不重建舊 trace。真實重跑依 README，各 output 必須是研究 root 下不存在的新階段；成功及 INCOMPLETE 都不得追加或重用。

接續重點為正式 MVC 分母、濾波／雜訊適用性與 Cortex 未解同步／時鐘限制；不得放寬規則以湊完整人數。EMG 解釋角度—成績關聯仍須另立範圍。本次只補工程紀錄與入口連結，不重算模型、不更新研究區導航 policy、不改寫或重新簽署研究封存。
