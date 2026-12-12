# LargeFlick 20 秒 EMG × 表現 × 運動學 · 純合成工程驗收報告

- **驗收狀態**：`PASS_SYNTHETIC`（僅代表純合成工程驗收通過）
- **方法層狀態**：`PROVISIONAL`（事後探索性再分析；`method_approval = false`）
- **依據規格**：[SPEC.md](SPEC.md) §6（含 §6.3 之 D003 修訂註記）
- **證據檔**：[CHECKS.json](CHECKS.json)、[MUTATION.json](MUTATION.json)
- **決策紀錄**：[DECISIONS.md](DECISIONS.md) D001–D015
- **驗收日期**：2026-12-12（Claude Code 接手後重跑，交接經過見 D002；同日因 D012 規劃列對應輸入與 D013 報告呈現層修正再次重跑全部驗收）

> **明確界線**：`PASS_SYNTHETIC` 只證明程式在純合成已知答案、獨立 Oracle 數值比對與 M0＋8 項突變測試下符合 [SPEC.md](SPEC.md) 的工程契約。它**不代表核可 `PROVISIONAL` 科學方法**，不構成確認性生理或對外行銷實證，也不能取代 Phase 3 真實資料執行後，在研究資料根目錄 `6.Reproducibility/` 另行封存的獨立驗證（`tools/largeflick_validate.py`）。

---

## 1. 執行環境與驗收範圍

- **固定 Python 環境**：`LabProject/non2run/.venv-analysis/Scripts/python.exe -B`，未安裝或升級任何套件。
- **版本**：Python `3.12.10`（`win32`）；`numpy 1.26.4`、`scipy 1.17.1`、`pandas 2.3.3`、`matplotlib 3.10.8`、`ezc3d 1.7.0`。
- **資料治理**：全部測試、交叉比對與突變執行只用合成訊號、合成軌跡、合成成績表與暫存副本；未讀寫任何真實受試者身分、來源檔名或研究數值。
- **警告政策**：所有單元測試與突變子行程皆以 `-W error::UserWarning` 執行（任何 UserWarning 視為錯誤）。

---

## 2. 合成單元測試與獨立 Oracle（`CHECKS.json`）

執行指令：`LabProject/non2run/.venv-analysis/Scripts/python.exe -B LabProject/non2run/verification/largeflick_biomechanics/oracle_check.py`

### 2.1 合成單元測試（69 / 69 通過）

| 測試套件 | 測試數 | Failures | Errors | Skipped | 狀態 |
|---|---:|---:|---:|---:|---|
| `tests/test_largeflick_signal.py` | 16 | 0 | 0 | 0 | PASS |
| `tests/test_largeflick_kinematics_stats.py` | 18 | 0 | 0 | 0 | PASS |
| `tests/test_largeflick_pipeline.py` | 9 | 0 | 0 | 0 | PASS |
| `tests/test_largeflick_order_mapping.py` | 26 | 0 | 0 | 0 | PASS |
| **合計** | **69** | **0** | **0** | **0** | **PASS** |

交接前的證據只含前兩個套件共 33 項，當時 pipeline 測試尚未納入；pipeline 測試另有 2 項失敗，根因與修正見 D004。`test_18`（S6 共同試次與 FE 同樣本，D007／D008）為接手後新增。pipeline 之 `test_06` 與 `TestLargeFlickReportPresentationUnits`（3 項）為 D013 報告呈現層新增；`test_largeflick_order_mapping.py` 為 D012 新增，其中端到端測試核對有、無規劃列對應時全部統計與資料 CSV 逐 byte 相同。

### 2.2 獨立 Oracle 交叉比對（5 / 5 通過）

Oracle 函式只用 Python 標準庫與 `numpy`／`scipy` 重新實作。AST 稽核確認 9 個 `oracle_*` 函式未引用任何 `largeflick_*`、`emg_cohort`、`motion_time_structure` 或 `timing` 的內部函式（`violations = []`）。

通過判定為逐元素 `|a − b| ≤ max(rtol·max(|a|,|b|), atol)`，其中 `rtol = atol = 1e-9`。

| 檢查 | 獨立方法 | 範圍 | 最大絕對誤差 | 最大相對誤差 | 狀態 |
|---|---|---|---:|---:|---|
| `O1_recording_date_7digit_slash` | 手寫 `YYYY/MM/DD HH:MM:SS.fffffff` 正規化與微秒截斷 | 18 個案例 | `0` | `0` | PASS |
| `O2_bad_mask_segmented_filter_and_50ms_burst` | 逐樣本迴圈缺口偵測、分段 Butterworth 帶通＋系統陷波、逐窗暴力 50 ms 包絡與短窗門檻 | 7 個情境（含 D005 新增之碎片化遮罩情境） | `9.58e-12` | `9.34e-14` | PASS |
| `O3_kinematics_and_vicon_phase_split` | 獨立低通、水平質心速率、低速區段與同源相位切割 | 3 條軌跡 | `5.68e-14` | `2.84e-16` | PASS |
| `O4_paired_signflip_wrist_balance_and_speed_adj` | 窮舉 `2^n` sign-flip、配對 `t`／同時 Bonferroni CI、腕部平衡差、速度校正 OLS 截距 | 通用配對推論、F3 腕部平衡（含增益不變性）、K1、單位速度代價、§4.2(3) 速度校正截距（S6 由 `test_18` 鎖定與 §4.2(3) 一致） | `4.55e-13` | `1.22e-12` | PASS |
| `O5_trial_fe_within_centering_cr1` | 手寫設計矩陣、人內置中、Householder QR 求解、`CR1`／`t(G−1)` | 26 個模型 | `7.77e-07` | `7.29e-10` | PASS |

- **O5 的最大絕對誤差 `7.77e-07`**：出現在實質迴歸項的 `CR1` 共變異矩陣（632 個元素）。這些元素本身為 `Score` 尺度的大數值，該項最大相對誤差僅 `3.37e-11`，符合上列判定。
- **O5 比對範圍（D003，使用者同意）**：`se`／共變異只比對條件指標、`speed_W`、`emg_W`，不比對截距與受試者 dummy。這些 nuisance 參數的 cluster score 解析上為 0，兩種實作只在其浮點雜訊上分歧；全部設計係數（含 dummy）仍逐一比對。
- **O2 情境 E（D005）**：碎片化空白時間戳使 `clean_fraction ≥ 0.50`，但完全純淨的 50 ms 短窗少於門檻。驗證通道維持 `VALID`、RMS 有限、包絡指標為 NaN，且 production 與 Oracle 的門檻判定一致。

---

## 3. M0 基線與 8 項暫存副本突變測試（`MUTATION.json`）

執行指令：`LabProject/non2run/.venv-analysis/Scripts/python.exe -B LabProject/non2run/verification/largeflick_biomechanics/mutation_check.py`

**執行方式**：
- 每個案例將 `tools/`、`tests/` 與 `requirements-analysis.lock` 依 `<repo>/LabProject/non2run/` 原始層級複製到獨立暫存目錄。
- 在該暫存目錄建立僅供本次測試的 git repo，並在套用突變 patch 前提交未突變快照（D006），讓 pipeline 入口的 `provenance()` 可以原樣執行。
- 在隔離子行程中執行全部 69 項測試（D012 起含 `test_largeflick_order_mapping`；該模組匯入 pipeline 測試之合成資料建構器，故副本一併複製 pipeline 測試檔）。

**判定規則**：須同時滿足 `patch_applied = true`、`errors = 0` 且 `failures ≥ 1`；執行期 `errors` 不計為擊殺。

| 編號 | 注入缺陷 | 目標模組 | Patch | Tests | Failures | Errors | Exit | 判定 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `M0_baseline_unmutated` | 未突變基線 | — | true | 69 | 0 | 0 | 0 | **BASELINE PASS** |
| `M1_omit_zero_run_mask` | 停用連續精確零值（≥ 10 samples）遮罩 | `largeflick_signal.py` | true | 69 | 2 | 0 | 1 | **KILLED** |
| `M2_cross_gap_unsegmented_filter` | 移除 `±0.05 s` 緩衝並跨缺口全段濾波 | `largeflick_signal.py` | true | 69 | 4 | 0 | 1 | **KILLED** |
| `M3_omit_system_notch` | 主分析跳過系統特定 50／60 Hz 陷波 | `largeflick_signal.py` | true | 69 | 3 | 0 | 1 | **KILLED** |
| `M4_invert_contrast_sign` | 反轉 `B − C` 為 `C − B` | `largeflick_stats.py` | true | 69 | 7 | 0 | 1 | **KILLED** |
| `M5_shrink_bonferroni_family` | 縮減 F1／F2 家族數 `18 → 6` | `largeflick_stats.py` | true | 69 | 4 | 0 | 1 | **KILLED** |
| `M6_raw_ratio_without_log_gain_cancel` | 腕部平衡比改用未取對數的原始振幅差 | `largeflick_stats.py` | true | 69 | 4 | 0 | 1 | **KILLED** |
| `M7_pooled_centering_or_drop_speed_cov` | FE 人內置中改為全體平均置中 | `largeflick_stats.py` | true | 69 | 5 | 0 | 1 | **KILLED** |
| `M8_naive_6digit_recording_date` | 退回只支援 6 位微秒的 `strptime('%f')` | `largeflick_signal.py` | true | 69 | 10 | 0 | 1 | **KILLED** |

**摘要**：
- M0 通過（69/69，`failures = 0, errors = 0, exit = 0`）。
- 8/8 項突變均由斷言失敗擊殺（`ERRORS = 0`），所有 patch 均成功套用。
- 執行前後工作樹的程式檔雜湊不變（`TREE_UNTOUCHED = True`）。

---

## 4. 本輪接手後的修正（摘要，細節見 DECISIONS）

| ID | 類型 | 內容 |
|---|---|---|
| D003 | 驗收範圍 | Oracle O5 之 `se`／共變異比對限實質迴歸項；OLS 改用 QR（使用者同意） |
| D004 | 測試 fixture | pipeline 合成資料 EMG 無試次變異導致 FE 全部不可估、配對差標準差只剩捨入量級；補入 log-normal 變異並修正洗滌預期值；production 未改 |
| D005 | **程式缺陷（SPEC 偏離）** | 50 ms 純淨短窗不足時原本整條通道失效；改為只有包絡指標 NaN、通道維持 `VALID`，signal、validate、Oracle 與單元測試同步修正 |
| D006 | 驗證腳本 | 突變副本補 lock 檔與暫存 git repo，使 pipeline 測試能在副本中執行 |
| D007 | 方法統一（使用者同意） | S6 速度校正截距改用與 §4.2(3) 相同的共同有效試次 |
| D008 | 方法統一（使用者同意） | FE「未校正速度」敏感度改用主模型同一估計樣本 |
| D010 | 小修正 | 報告不可估面板 `nan` 標籤；測試檔 `typing` import |
| D011 | Phase 3 第一次實測 | 自乾淨 worktree 封存、獨立驗證 `PASS`；報告階段因 D012／D013 保留為「已被取代」紀錄 |
| D012 | 輸入新增（使用者決定） | 選用 `--order-mapping`：受試者↔`Order` 規劃列由研究者提供；僅影響描述性順序稽核，統計逐 byte 不變 |
| D013 | 報告呈現層（使用者決定） | 表格不截斷、決策規則與欄位說明、非事前結果標示、順序／限制／QC 揭露、MD 與 HTML 同源、圖形去價值色；統計與 CSV 不變 |

D005 是由獨立的「逐條 SPEC 對照稽核」發現的。production、獨立驗證器與 Oracle 都是由同一來源撰寫，數值交叉比對無法偵測三者共同的規格誤讀。

---

## 5. 解讀與已知限制（D009，使用者同意維持程式現狀）

以下為程式在 SPEC 字面有歧義或未明定之處採用的解讀，以及方法限制。Phase 3 解讀結果時須一併參照。

1. **帶通濾波實際頻帶**：SPEC 的 `[20/0.802, 450/0.802] Hz` 把 `filtfilt` 的 `/0.802` 校正同時套用到高通端，使高通端往錯誤方向移動。以 `scipy` `butter(2, band)`（實為 4 階帶通）雙向濾波時，2000 Hz 下實際 −3 dB 頻帶約為 **30.6–496 Hz**，而非名目上的 20–450 Hz。此做法沿用上游 `emg_cohort`，為維持與已封存上游一致而不改。
2. **HPF↔CSV 逐點相容**：只要 CSV 數值欄有一格空白而 HPF 為有限值，整條通道就會被拒絕（`NATIVE_HPF_CSV_PRECISION_MISMATCH`）。此規則與已在真實資料執行並封存的 `emg_cohort_run.py` 相同或更寬鬆；合成測試只空白時間欄，未覆蓋數值欄空白。
3. **時鐘驗證**：`float32_division` 只檢查 HPF 原生長度以內的 CSV 時間戳，並另外要求時間戳單調遞增。
4. **爆發—基底比對比**：採 `log2(平均 BTR_B / 平均 BTR_C)`，即條件內 BTR 算術平均的對數比。SPEC §5.1 與 §5.2 寫法不一致，此項只影響附錄。
5. **FE 閘門**：
   - VIF `< 20` 只檢查 `emg_W` 與 `speed_W`，且 `speed_W` 的 VIF 不合格時，EMG 模型同樣判為不可估。
   - 「含 B 且 ≥ 2 條件」在合併後的估計子集判定，不逐人判定。
   - `CR1` 小樣本乘子中的參數數 `k` 包含受試者 dummy，為設計矩陣的字面解讀，較保守。
6. **速度校正 OLS**：至少需要 4 對受試者才估計（SPEC 未明定）。
7. **敏感度範圍**：S3（無陷波）、S5（完整 3 次）、S7（順序／洗滌）只重算 F1–F3；S4（排除低訊噪）重算 F1–F3 與 FE。S5 的「完整 3 次」逐「受試者 × 條件」判定。
8. **洗滌間隔**：定義為相鄰 `.hpf` 起始時間差減去前一檔的實際錄製長度，只在選入的 LargeFlick 試次之間計算（不計未選入的重錄檔與其他任務）。S7 排除短洗滌切換後的第一個試次；觸發旗標以 `same_onset is not True` 判定，`None` 也視為有旗標。
9. **RecordingDate 歧義日期**：非 ISO 的歧義日期格式先試 MDY 再試 DMY。真實 Cortex 檔案為 `YYYY/MM/DD`，不受影響。
10. **配對推論退化防護**：只在 `sd_diff == 0` 時判為退化。若真實資料出現捨入量級的近零標準差，`dz` 與 `p` 會失去意義，屆時應人工檢視。
11. **Vicon 相位切割**：程式未檢查動作 C3D 與 EMG C3D 是否為同一檔案。上游目前為同一 C3D，使用者決定不加防呆。
12. **結構性限制（SPEC §7）**：
    - 無正式 `%MVC` 分母，所有振幅指標都是無量綱對數比，不可寫成 `%MVC`。
    - Cortex 跨模態硬體延遲與漂移沒有紀錄。
    - Vicon 個別試次缺原始數位時間戳，無法驗證實際施測順序（`ORDER_UNVERIFIED`）。
    - 缺逐發擊發事件與實際計分起迄時間。

**Phase 3 補充（D011–D013，程式不改，僅揭露）**：

13. **S2 欄位語意**：`sensitivities_consolidated.csv` 中 S2（LOO）列的 `ci95_low`／`ci95_high` 存放的是 LOO 估計之最小／最大值，不是信賴區間；S6 列的 `p_val` 為 OLS t 檢定 p，其餘列為置換 p。CSV 未改，報告以分表與 `p_type` 欄說明（D013）。
14. **驗證器連結規則**：`largeflick_validate.py` 不接受指向 ≤ 1024 bytes 本地檔案之 HTML 連結；報告對此類小檔改以頁內錨點全文內嵌，Markdown 則直接連結。
15. **獨立驗證器涵蓋範圍**：原始訊號重算為每人 1 試次 × 6 主力肌之抽樣，近端 2 肌未自原始訊號重算；HPF 解碼器與封存工具與 pipeline 共用，非獨立實作；F4 重算之最大絕對差接近 `atol`，依相對容差通過（D011）。
16. **同時 Bonferroni CI 與置換檢定**：同時 CI 以 t 分布建構，理論上可能與精確 sign-flip 之 Bonferroni 判定不一致；報告規定兩者衝突時以 `p_bonferroni` 為準（D013）。

---

## 6. 程式版本綁定（SHA-256，驗收時）

| 檔案 | SHA-256 |
|---|---|
| `tools/largeflick_signal.py` | `d4cb2a720c064d4f33f3696f09847b56aa31900da162cef6e0b4616aef39d7ee` |
| `tools/largeflick_kinematics.py` | `7baf9f4f7051ff21d08369b72218fc2a26ebd292676d69657ffcb5e620bdee8b` |
| `tools/largeflick_stats.py` | `6f8201e89cc5b578405d3033de133621e72cf23cdc6cc7a57a5497b25a3d3433` |
| `tools/largeflick_report.py` | `cf3bfe4e764a1a25b57af933029ae7d01472eb2eaf3cf0effe557aaf4b7f02d0` |
| `tools/largeflick_run.py` | `f93cc2330c057800477de83906538f8d3cfa496bce3656ac4883488fd018c9d0` |
| `tools/largeflick_validate.py` | `3fe55e1d8cffce3882cb4ee885a1dc2e175226bb4fa05c77d54257b042f71e80` |
| `tests/test_largeflick_signal.py` | `605ef6e42038c05341ddbb0d594395dd99c4547132ed6daeffdeb4648dbbc107` |
| `tests/test_largeflick_kinematics_stats.py` | `a3c7d15c9d76be11c5db87e9bbdd793b0962c48b6dcaadb35addb1fd68e279e4` |
| `tests/test_largeflick_pipeline.py` | `fb64d0a146e45349fe3b2f486daa875c4ca8be73fec3ed6fbd086b5a1bcb1995` |
| `tests/test_largeflick_order_mapping.py` | `0899ca90eda50ce8c8d53772a0efbb974819dc47971845408802e70dab4a3477` |
| `verification/largeflick_biomechanics/oracle_check.py` | `93315558dd8a10421ed7c6ea2148a0f63809dd2c488e25b54a4e80451888addd` |
| `verification/largeflick_biomechanics/mutation_check.py` | `4ff00fa309bc116870466f249e6c76412bd89eeb2a12f43aa2c2a0212e8b7ddb` |

上列任一檔案再修改，本報告即失效，須重跑 §2 與 §3。

---

## 7. 後續界線

1. **Phase 3 輸出界線**：真實十二人分析只能輸出到研究資料根目錄 `6.Reproducibility/` 下新建、不可覆寫的唯一目錄。完成後須以 `tools/largeflick_validate.py --data-root … --report … --report-seal … --output …` 做封存後獨立驗證並二次封存，執行時應自本 commit 之乾淨 worktree 啟動（D011）。
2. **Phase 3 首要檢核（D011、D015 兩次實測皆已核對）**：真實通道表中 `envelope_status = INSUFFICIENT_CLEAN_BURST_WINDOWS` 為 0（D005），HPF↔CSV 不相容而被拒絕的通道數為 0（§5 第 2 點）；兩次實測之統計與資料 CSV 逐 byte 相同。
3. **再次實測前之程式變更**：`--order-mapping` 之規劃列唯一性須改為「同系統內唯一」，才能接受研究者更正後之對應（D015）；修改後本報告失效，須重跑 §2 與 §3。
4. **方法層維持 `PROVISIONAL`**：任何顯著或方向一致的發現，僅作為機制生成證據與後續確認性實驗設計依據。
