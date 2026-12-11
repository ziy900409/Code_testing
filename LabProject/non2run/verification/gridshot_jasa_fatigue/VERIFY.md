# GridShot 150 秒 EMG 疲勞斜率（JASA）· 純合成工程驗收報告

- **驗收狀態**：`PASS_SYNTHETIC`（僅代表純合成工程驗收通過）
- **方法層狀態**：`PROVISIONAL`（事後探索性支線；`method_approval = false`）
- **依據規格**：[SPEC.md](SPEC.md) §§1–8
- **證據檔**：[CHECKS.json](CHECKS.json)、[MUTATION.json](MUTATION.json)

> **明確界線**：本報告之 `PASS_SYNTHETIC` 僅證明程式實作在純合成已知答案、獨立 Oracle 數值比對與 M0＋6 項突變測試下符合 [SPEC.md](SPEC.md) 的工程契約，**不代表核可 `PROVISIONAL` 科學方法或確認性生理／行銷實證**，亦不取代真實資料執行後於研究資料根目錄 `6.Reproducibility/` 另立之封存後獨立驗證（`tools/gridshot_jasa_validate.py`）。

---

## 1. 執行環境與驗收範圍

- **固定 Python 環境**：`LabProject/non2run/.venv-analysis/Scripts/python.exe -B`（未安裝或升級任何套件）
- **執行環境版本**：Python `3.12.10`（`win32`）；`numpy 1.26.4`、`scipy 1.17.1`、`pandas 2.3.3`、`matplotlib 3.10.8`、`ezc3d 1.7.0`
- **資料治理**：全部測試、交叉比對與突變執行皆使用 100% 合成訊號、合成軌跡與暫存副本，未讀入或寫入任何真實受試者身分、來源檔名或研究數值。

---

## 2. 合成單元測試與獨立 Oracle 結果（`CHECKS.json`）

執行指令：`LabProject/non2run/.venv-analysis/Scripts/python.exe -B LabProject/non2run/verification/gridshot_jasa_fatigue/checks.py`

### 2.1 Wave 1 合成單元測試（26 / 26 通過）

| 測試套件 | 測試數 | Failures | Errors | Skipped | 狀態 |
|---|---:|---:|---:|---:|---|
| `tests/test_gridshot_jasa_signal.py` | 11 | 0 | 0 | 0 | PASS |
| `tests/test_gridshot_jasa_kinematics_stats.py` | 11 | 0 | 0 | 0 | PASS |
| `tests/test_gridshot_jasa_pipeline.py` | 4 | 0 | 0 | 0 | PASS |
| **合計** | **26** | **0** | **0** | **0** | **PASS** |

### 2.2 獨立 Oracle 交叉比對與封存驗證器端對端測試（5 / 5 通過）

獨立實作位於 `tools/gridshot_jasa_validate.py`，不匯入亦不呼叫 `gridshot_jasa_signal.py`、`gridshot_jasa_kinematics.py` 或 `gridshot_jasa_stats.py` 之任何內部函式：

| 獨立檢查項目 | 獨立方法 | 容差契約 | 觀測最大絕對誤差 | 狀態 |
|---|---|---|---|---|
| `oracle_welch_psd_mdf_mnf` | 逐段純淨 `scipy.signal.periodogram` + 手算累積梯形面積與線性內插 MDF／MNF（含偶數與奇數 `n_seg` 與遮罩缺口） | `rtol=1e-9, atol=1e-9` | `RMS: 0.0`、`MDF: 1.71e-13 Hz`、`MNF: 8.53e-14 Hz` | PASS |
| `oracle_ols_and_theilsen` | 手算封閉式 `cov(t, y) / var(t)` OLS + `scipy.stats.theilslopes` | `rtol=1e-9, atol=1e-9` | `OLS: 3.55e-15`、`Theil-Sen: 0.0` | PASS |
| `oracle_paired_sign_flip_and_ci` | 窮舉 `itertools.product([-1, 1], repeat=n)` 精確雙側 permutation `p` + `ttest_1samp` 95% CI + 固定 Bonferroni ×18 | `rtol=1e-9, atol=1e-9` | `4.44e-16` | PASS |
| `oracle_mouse_speed_ba` | `butter(..., output='ba')` + `filtfilt(..., padtype='odd', padlen=9)` 水平質心速度與斜率（100 / 200 Hz + Z 軸干擾） | `rtol=1e-9, atol=1e-9` | `speed/path: 2.18e-11`、`slope: 2.10e-13` | PASS |
| `synthetic_post_seal_validator_e2e` | 以合成 Vicon C3D 與 Cortex HPF+CSV 建立封存報告，執行 `validate_report_archive` 重驗封存、F1/F2/速度表、BA 原始通道／運動學與 5 PNG + 5 SVG 圖表連結，並確認錯誤 seal 被拒 | 表 `1e-9`、原始訊號 `1e-7` | 9 / 9 項目通過；輸出封存完成；錯誤 seal 拒絕 | PASS |

---

## 3. M0 基線與 6 項暫存副本突變測試（`MUTATION.json`）

執行指令：`LabProject/non2run/.venv-analysis/Scripts/python.exe -B LabProject/non2run/verification/gridshot_jasa_fatigue/mutation_check.py`

每項測試皆將 `tools/` 與 `tests/` 複製至獨立暫存目錄並於隔離子行程執行全部 26 項合成單元測試；判定規則嚴格要求 **`patch_applied = true`、`errors = 0` 且 `failures ≥ 1`**（執行期 `errors` 不計入 kill）。

| 編號 | 突變目標與注入缺陷 | 目標模組 | Patch | Tests | Failures | Errors | Exit | 判定 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `M0_baseline_unmutated` | 未突變基線 | — | true | 26 | 0 | 0 | 0 | **BASELINE PASS** |
| `M1_omit_extended_zero_mask` | 關閉連續精確零值遮罩（`zero_min_samples`） | `tools/gridshot_jasa_signal.py` | true | 26 | 2 | 0 | 1 | **KILLED (assertion)** |
| `M2_omit_guard_buffer_and_cross_gap_filter` | 移除 `±0.05 s` 緩衝區並跨缺口全段濾波 | `tools/gridshot_jasa_signal.py` | true | 26 | 3 | 0 | 1 | **KILLED (assertion)** |
| `M3_skip_system_notch` | 主線跳過系統特定 `NOTCH[system]` 陷波 | `tools/gridshot_jasa_signal.py` | true | 26 | 2 | 0 | 1 | **KILLED (assertion)** |
| `M4_include_masked_samples_in_rms` | 計算 `RMS_k` 時未排除 `guarded_bad_mask` | `tools/gridshot_jasa_signal.py` | true | 26 | 1 | 0 | 1 | **KILLED (assertion)** |
| `M5_invert_contrast_sign` | 反轉條件對比 `B − C` 為 `C − B` | `tools/gridshot_jasa_stats.py` | true | 26 | 4 | 0 | 1 | **KILLED (assertion)** |
| `M6_shrink_bonferroni_family` | 縮減 Bonferroni 固定家族數 `18 → 1` | `tools/gridshot_jasa_stats.py` | true | 26 | 3 | 0 | 1 | **KILLED (assertion)** |

- **摘要**：M0 通過（26/26，`failures=0, errors=0, exit=0`）；6/6 項突變均由純斷言失敗擊殺（`KILLS=6/6`，`ERRORS=0`）。

---

## 4. 科學治理與後續界線

1. **僅限工程驗收**：`PASS_SYNTHETIC` 證實演算法與統計實作忠實對應 [SPEC.md](SPEC.md) 規格；不構成方法層 `PROVISIONAL` 之解除或對外實證核可。
2. **真實分析與封存後獨立驗證**：真實十二人 GridShot 150 秒分析結果僅可輸出至研究資料根目錄 `6.Reproducibility/` 下新建之不可覆寫封存目錄，並須於封存後以 `tools/gridshot_jasa_validate.py --data-root ... --report ... --report-seal ... --output ...` 完成獨立驗證與二次封存。
3. **方法限制維持明示**：Vicon 施測順序未由數位檔證實（`ORDER_UNVERIFIED`）、Cortex 延遲與漂移無硬體紀錄、GridShot 為單試次設計、HPF 內部零值成因未經官方重匯驗證。
