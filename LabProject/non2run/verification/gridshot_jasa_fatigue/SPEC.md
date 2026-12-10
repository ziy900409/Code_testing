# GridShot 150 秒 EMG 疲勞斜率（JASA）· 事前分析規格

2026-12-10；事後探索性疲勞支線規格（含 Vicon 與 Cortex 十二人一致規格）。
本規格為事前固定分析契約，不含真實受試者身分、來源檔名或真實數值；所有真實分析輸出、例外與封存僅寫入研究資料根目錄 `6.Reproducibility/` 下之新唯一階段，絕不修改原始檔或既有封存。
方法層狀態維持 `PROVISIONAL`（探索性）：工程驗收通過不代表確認性臨床或對外行銷實證核可，亦不取代既有四任務主分析。

---

## 1. 研究問題與範圍

- **核心問題**：在 150 秒連續高強度目標點擊任務（GridShot）中，滑鼠條件 B 相較於 I、DA、HS，是否在操作主力肌群上展現較平緩的肌電疲勞軌跡（JASA 疲勞象限：振幅 RMS 上升且頻譜中位頻率 MDF 下降），且該差異無法僅以滑鼠移動速度變化解釋。
- **納入對象**：全體十二人（Vicon 與 Cortex 兩系統皆納入），各自依原生取樣率獨立處理，**不重取樣、不插值補零、不壓縮時間軸**。
- **肌群分層（事前固定）**：
  - **主分析肌群（6 條前臂與手部操作主力肌）**：Extensor Carpi Radialis (ECR)、Extensor Carpi Ulnaris (ECU)、Flexor Carpi Radialis (FCR)、1st Dorsal Interosseous (1st DI)、Abductor Digiti Quinti (ADQ)、Extensor Indicis (EI)。
  - **次要附錄肌群（2 條近端肌）**：Biceps Brachii、Triceps Brachii（因滑鼠操作時多數個案活化極低或低訊噪，不併入主推論家族，獨立呈報）。

---

## 2. 輸入閘門與跨系統時間契約

先核對上游已封存來源查核（`emg_source_completeness`）與既定交付鏈之 `FINAL_HASHES.json` seal，並於執行前後驗證全部讀取來源雜湊不變。

| 項目 | Vicon 系統 | Cortex 系統 |
|---|---|---|
| 訊號來源 | Intel float32 C3D（memory-map），`(stored − OFFSET) × SCALE × GEN_SCALE` | 原生 `.hpf` 二進位檔搭配對應 `.csv`；兩者訊號須逐點相容（`rtol = 6e-7, atol = 1e-12`），單位取自 `.hpf` |
| 取樣率 | C3D `ANALOG:RATE` 原生速率（2000 Hz） | `.hpf` `PerChannelSampleRate` 各通道原生標稱速率（允許同錄製內多速率，例如 Mini/Avanti 與 Quattro 各自原生 fs） |
| 任務起點 | 沿研究者已確認決策：`start = 0.0 s`（首樣本起計 150.0 s） | `S = (start_1based − 1) / fm`、`T = unique_trigger / fa`，EMG 任務窗 `[S − T, S − T + 150.0)`；保留 `trigger_diagnostics` 敏感度旗標 |
| 時間軸驗證 | C3D 均勻類比時鐘核對（`fa == fm × ratio`） | 放寬 150 秒 CSV `float32` 捨入假警報：所有有限 CSV 時間戳須符合 `float32_division`（`\|t_csv − float32(row)/float32(fs)\| ≤ 1e-4 s`），且 150 秒標稱索引完整落於有效記錄邊界內 |
| 順序與休息資訊 | 數位檔 `mtime` 為事後匯出時間，不可作施測順序；除非補入研究者簽核之實驗順序表，否則標記 `ORDER_UNVERIFIED` | 自 `.hpf` XML header 讀取 `RecordingDate`（若存在）記錄條件先後順序與相鄰試次休息秒數，並盤點同資料夾未選入 GridShot 錄影（重錄／中斷旗標） |

- **通道解析**：Vicon 沿用既有具名肌群 prefix 唯一解析及 `confirm-vicon-numbering-variants` 契約；Cortex 按完整具名 EMG 欄位與緊鄰 `X[s]` 時間欄唯一解析。
- **同步誠實界線**：Cortex 觸發延遲與時鐘漂移未有硬體紀錄，所有時間對齊維持 `provisional`，不宣稱毫秒級跨模態同步驗證。

---

## 3. 缺口遮罩、分段濾波與市電陷波

### 3.1 無效樣本遮罩（`bad_mask`）
針對每條 150 秒通道建立逐樣本布林遮罩 `bad_mask`（`True` 表示排除），定義為以下三項聯集：
1. **內部空白時間欄**：CSV 時間欄為空白或非有限值之列；
2. **連續精確零值／常數缺口**：原始訊號連續精確等於 `0.0` 達 `≥ 10` samples，或任意連續常數 run 達 `≥ 0.01 s` 之完整區段（確保完整覆蓋無線封包遺失伴隨之延伸零值點，不遺留零值邊界）；
3. **濾波振鈴緩衝區（Guard Buffer）**：將上述第 1、2 項聯集之每段無效區段向前後各擴張 `±0.05 s`（以原生 `fs` 換算取整樣本數），避免濾波邊界暫態混入頻譜與振幅估計。

### 3.2 分段濾波與系統特定陷波
- **禁止跨越無效零值區段直接全段濾波**（避免零值階躍造成濾波器振鈴與頻譜洩漏）。
- 將 150 秒原始訊號依「原始無效區段（第 1、2 項聯集）」切割為互不重疊之連續有效片段；僅對長度 `> 30` samples 之有效片段各自執行：
  1. **帶通濾波**：二階 Butterworth `[20 / 0.802, 450 / 0.802] Hz`，SOS 零相位雙向濾波（`sosfiltfilt`, `padtype='odd'`, `padlen=15`）。
  2. **市電諧波陷波（主分析必要步驟）**：因頻譜中位頻率（MDF）極易受 50/60 Hz 市電諧波鎖死，主分析於帶通後依系統施作既有窄頻帶阻濾波器（沿用 `emg_cohort.NOTCH`：Vicon 50 Hz 諧波與既知窄頻線；Cortex 60 Hz 諧波與既知窄頻線）。
- 另完整保留「僅帶通、無陷波」版本作為固定敏感度對照。

---

## 4. 時間分窗、JASA 指標與通道可估門檻

### 4.1 大窗切割與純淨 Welch 子段遮罩法
- **主時間分窗**：將 150.0 秒切成 **`15` 個連續不重疊的 `10.0 s` 大窗（epoch）**，`k = 0, 1, ..., 14`，各窗中心時間 `t_k = (k + 0.5) × 10 / 60` 分鐘（範圍 `0.083..2.417 min`）。另保留 **`30` 個 `5.0 s` 大窗** 作為敏感度。
- **各 `10.0 s` 大窗內指標**：
  - **有效振幅 `RMS_k`**：僅對該大窗內 `~bad_mask` 樣本計算 `sqrt(mean(z²))`；要求有效樣本占比 **`≥ 50%`**，否則該大窗 `RMS_k = null`。
  - **純淨 Welch 頻譜（`MDF_k` 與 `MNF_k`）**：在該大窗內以固定長度 `1.0 s`、50% 重疊（步長 `0.5 s`，每 10 秒大窗共 19 個候選子段）建立 Hann 窗子段；**僅保留 100% 樣本皆為 `~bad_mask` 的純淨子段**。對每個純淨子段去均值後算單邊功率譜密度（PSD），將所有純淨子段之 PSD 等權平均後，於 `[20, 450] Hz` 頻帶內計算：
    - **主頻譜指標 `MDF_k`（Median Frequency）**：使累積功率達總頻帶功率 50% 之線性內插頻率（Hz）。
    - **次頻譜指標 `MNF_k`（Mean Power Frequency）**：`Σ (f · P(f)) / Σ P(f)`（Hz）。
  - 要求每 10 秒大窗至少保留 **`≥ 50%`（即 ≥ 10 個）純淨 1.0 秒子段**，否則該大窗 `MDF_k` 與 `MNF_k` 標為 `null`。

### 4.2 試次層級可估與低訊噪閘門
- **時間覆蓋可估門檻**（未達者該通道標記 `INSUFFICIENT_CLEAN_SUPPORT` 並拒絕斜率估計）：
  1. 150 秒內原始缺口（不含緩衝）占比 `< 5%`；
  2. 全 150 秒內至少 **`≥ 10 / 15` 個有效大窗**；
  3. 起始段（前 30 秒，`k ∈ {0, 1, 2}`）與結束段（後 30 秒，`k ∈ {12, 13, 14}`）各至少有 **`≥ 2` 個有效大窗**。
- **低訊噪旗標（`LOW_SNR_FLAG`）**：
  - 計算每條 150 秒有效通道的 `bandpass_power_fraction`（帶通能量 / 原始有效能量）與陷波後有效 `notch_rms_uv`（µV）。
  - 若 `bandpass_power_fraction < 0.15` 或 `notch_rms_uv < 5.0 µV`，標記 `LOW_SNR_FLAG = True`（主分析保留全部符合時間覆蓋門檻之通道以維持平衡與透明，另於固定敏感度中呈報排除 `LOW_SNR_FLAG` 後之結果，不依結果調整門檻）。

### 4.3 試次內基線正規化與 JASA 斜率定義
- **試次基線**：取起始段（`k ∈ {0, 1, 2}`）有效大窗之中位數作為 `RMS_0`、`MDF_0`、`MNF_0`；任一基線 `≤ 0` 或非有限即拒絕。
- **無量綱百分比序列**（消除 Vicon／Cortex 絕對增益、取樣率與未核可 MVC 分母之跨系統差異）：
  - `RMS_pct(t_k) = 100 × (RMS_k − RMS_0) / RMS_0`
  - `MDF_pct(t_k) = 100 × (MDF_k − MDF_0) / MDF_0`
  - `MNF_pct(t_k) = 100 × (MNF_k − MNF_0) / MNF_0`
- **時間斜率估計（單位：`%/min`）**：
  - 主估計量：對所有有效大窗 `(t_k, value_pct)` 以普通最小平方（OLS）求斜率 `slope_RMS`、`slope_MDF`（次指標 `slope_MNF`）。
  - 穩健敏感度：同時保存 Theil–Sen 中位斜率、原始單位斜率（`Hz/min`）與 `log2(RMS_k / RMS_0)` 斜率（`log2/min`）。
- **JASA 四象限（Luttmann et al., 2000）**：
  - `Fatigue`（疲勞）：`slope_RMS > 0` 且 `slope_MDF < 0`
  - `Force_Increase`（負荷增加）：`slope_RMS > 0` 且 `slope_MDF > 0`
  - `Force_Decrease`（負荷下降）：`slope_RMS < 0` 且 `slope_MDF > 0`
  - `Recovery`（恢復）：`slope_RMS < 0` 且 `slope_MDF < 0`
  - 次要輔助綜合指數：`JASA_fatigue_index = slope_RMS − slope_MDF`（`%/min`），僅作輔助描述，不取代 `slope_MDF` 與 `slope_RMS` 之分開檢驗。

---

## 5. 動態任務運動學協變量控制（滑鼠速度斜率）

GridShot 為動態非等長任務，EMG 振幅與頻譜斜率可能受選手後段「加速／減速」操作節奏影響，因此必須同步計算同 150 秒窗的滑鼠移動速率變化：
- **標記與濾波**：沿用 `motion_time_structure` 契約，取 `M1/M2/M3`（Vicon 對應 `MOS1/MOS2/MOS3`）等權水平 XY 質心（要求三標記整窗有限且 `residual ≥ 0`；無效時該試次速度協變量標記 `KINEMATICS_UNAVAILABLE`，不補值、不刪除 EMG 主分析）。以二階 Butterworth `10 / 0.802 Hz`（`12.468827930174562 Hz`）SOS 零相位雙向濾波（`odd`, `padlen = 9`）。
- **速度斜率計算**：於原生動作幀率 `fm` 下計算瞬時水平速率 `v_i = ‖(c_{i+1} − c_i) × fm‖`（mm/s），切為相同 15 個 `10.0 s` 大窗計算各窗平均速率 `speed_k`（mm/s），對前 30 秒基線中位數 `speed_0` 正規化為 `speed_pct(t_k)`，以 OLS 求 `slope_speed`（`%/min`）。
- **解讀護欄**：
  1. 條件間（`B − C`）比較 EMG 疲勞斜率時，必須同頁並列同群受試者之 `Δslope_speed`（`B − C`）；
  2. 以固定敏感度檢核「於受試者內條件差回歸調整 `Δslope_speed` 後之截距（即當 `Δslope_speed = 0` 時之條件差）」；
  3. 若某條件之 EMG 變化可由操作速率下降／上升完全解釋，禁止宣稱生理抗疲勞優勢。

---

## 6. 統計推論、多重校正家族與固定敏感度

- **獨立單位**：受試者（`N ≤ 12`）。每個肌群與每個 B 對比（`B − I`、`B − DA`、`B − HS`）各自獨立配對，不要求跨肌群或跨對比完整四條件；任一條件缺值保留缺值原因。
- **方向約定（明示防誤讀）**：
  - `Δslope_MDF = slope_MDF(B) − slope_MDF(C)`：正值（`> 0`）表示 B 的中位頻率下降較平緩（相對抗疲勞方向）。
  - `Δslope_RMS = slope_RMS(B) − slope_RMS(C)`：負值（`< 0`）表示 B 的振幅隨時間上升較緩（相對省力／抗疲勞方向）。
- **描述與推論量**：`n`、均值差、配對 `t(n−1)` 95% CI、中位數、Q1/Q3、min/max、`paired dz`、雙側精確 sign-flip permutation `p`（`2^n` 全列舉，與 `emg_cohort.py` 一致）、符合「B 較抗疲勞」方向之人數比例。`n < 3` 不估區間與檢定。
- **固定多重校正家族（不可估不縮家族）**：
  - **家族 F1（主頻譜疲勞斜率）**：`6` 主力肌 × `3` 對比 = **18** 項（`Δslope_MDF`，Bonferroni × 18）。
  - **家族 F2（主振幅疲勞斜率）**：`6` 主力肌 × `3` 對比 = **18** 項（`Δslope_RMS`，Bonferroni × 18）。
  - 次要附錄（不混入主家族、僅描述）：近端 2 肌（Biceps、Triceps）、`Δslope_MNF`、`ΔJASA_fatigue_index`、JASA 四象限轉移列聯表、以及疲勞斜率與 GridShot Score／accuracy 之探索性人內關聯。
- **固定敏感度分析（全部事前固定，不依結果篩選）**：
  1. **系統分層**：`All (N=12)`、`Vicon-only (n=8)`、`Cortex-only (n=4)` 並列呈報，檢視兩系統方向一致性；
  2. **逐人留一（LOO）**：列舉每次剔除 1 人後之均值差極值與是否翻向，特別檢視具額外完整重錄或超短休息間隔（`< 60 s`）之試次／受試者；
  3. **無陷波對照**：僅帶通、不施作 50/60 Hz 陷波；
  4. **穩健斜率與細分窗**：Theil–Sen 斜率與 `5.0 s`（30 大窗）分窗；
  5. **低訊噪排除**：移除 `LOW_SNR_FLAG = True` 通道後重算；
  6. **速度協變量調整**：於受試者內條件差加入 `Δslope_speed` 調整；
  7. **Cortex 順序與休息間隔檢核**：以 `.hpf` `RecordingDate` 描述施測順位、前置休息時間與 `slope_MDF`／`slope_RMS` 之關係。

---

## 7. 工程驗收契約（已知答案、獨立 Oracle 與突變測試）

所有測試僅使用合成訊號與合成軌跡，不讀入真實資料至程式庫：

| 合成已知答案情境 | 預期結果與容差 |
|---|---|
| 合成 150 秒帶通雜訊，頻譜中心線性下移 `-10%/min`、包絡線性上升 `+15%/min` | 還原 `slope_MDF ≈ −10%/min`、`slope_RMS ≈ +15%/min`，正確分類至 `Fatigue` 象限 |
| 植入離散 15/16/44-sample 空白時間欄＋相連 14-sample 延伸零值＋50/60 Hz 強正弦干擾 | `bad_mask` 完整覆蓋延伸零值與 `±0.05 s` 緩衝；陷波後 Welch 純淨子段還原正確 `slope_MDF` 與 `slope_RMS`，與無缺口真值一致 |
| 植入超過 5% 缺口，或使有效大窗 `< 10` 個，或使前／後 30 秒不足 2 窗 | 明確拒絕並標記 `INSUFFICIENT_CLEAN_SUPPORT`，絕不補值 |
| 模擬 `float32_division` 合法長時記錄（187 秒）vs 真實時鐘線性漂移（`> 1e-4 s`） | 前者通過時間契約；後者拒絕 |
| 合成滑鼠等速 vs `-20%/min` 線性減速 XY 軌跡 | `slope_speed` 還原 `0%/min` 與 `−20%/min`（容差 `≤ 0.5%/min`） |
| 固定增益倍率（×10）與不同取樣率（2000 vs 2148.15 vs 2222.22 Hz） | 正規化 `slope_RMS`（`%/min`）與 `slope_MDF`（`%/min`）對倍率不變、跨速率無系統偏差 |

- **獨立 Oracle**：以獨立腳本使用 `scipy.signal.welch`／手動 FFT 週期圖、手算線性內插 MDF、手算 OLS、`scipy.stats.theilslopes` 與窮舉 `2^n` sign-flip permutation 交叉驗證（數值容差 `rtol = 1e-9, atol = 1e-9`）。
- **M0 與暫存副本突變測試**（`failures`／`errors`／`exit` 分欄，`errors` 不算 kill）：
  1. 僅遮罩空白時間欄而漏遮罩延伸零值（`≥ 10` samples）；
  2. 移除 `±0.05 s` 濾波緩衝區或跨零值段全段濾波；
  3. 主線漏做系統對應陷波；
  4. 計算 `RMS_k` 時未排除 `bad_mask` 樣本；
  5. 條件對比 `B − C` 符號反轉；
  6. 縮減 Bonferroni 固定家族數（18）。

---

## 8. 資料治理與交付界線

- 本程式庫（`LabProject/non2run`）僅保存規格、通用程式、合成驗收與進度文件；嚴禁寫入真實受試者代號、檔名、數值或例外片段。
- 真實分析結果須輸出至研究根目錄 `6.Reproducibility/` 下新建且不可覆寫之唯一階段，包含：完整逐試次／逐通道指標表、150 秒子窗時序表、Cortex 缺口與順序清冊、統計結果與敏感度總表、繁中分析報告、圖表（PNG/SVG）、`inputs_before.json`、`inputs_after.json`、`code_provenance.json`、`run.json` 與 `FINAL_HASHES.json` seal。
- **判讀紅線**：本支線屬事後探索且存在「Vicon 施測順序未補齊、Cortex 延遲漂移無紀錄、GridShot 單試次設計、HPF 內部零值成因未由官方重匯驗證」等限制。結果用於辨識值得投入 Phase 2 確認性實驗的肌群與疲勞指標，不得逕行宣稱為獨立驗證之對外行銷實證。

```mermaid
flowchart LR
  A["封存來源與 seal 檢核"] --> B["Vicon C3D (2000 Hz) / Cortex HPF+CSV (2148/2222 Hz)"]
  B --> C["bad_mask (空白∪連續零值∪±50ms緩衝)"]
  C --> D["分段帶通 [20,450] Hz + 系統特定陷波 (50/60 Hz)"]
  D --> E["15×10s 大窗：有效 RMS + 純淨 1s Welch MDF/MNF"]
  B --> F["同 150s 窗 M1-M3 水平速度斜率 (slope_speed)"]
  E --> G["前 30s 基線正規化斜率 (%/min) + JASA 象限"]
  F --> H["受試者內 B−C 配對推論 (F1/F2 固定家族18) + 7項敏感度"]
  G --> H
  H --> I["研究區新封存階段 + 獨立核對 + FINAL_HASHES seal"]
```
