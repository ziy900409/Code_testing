# LargeFlick 20 秒 EMG × 表現 × 運動學生物力學深度分析 · 事前分析規格（SPEC）

2026-12-11；既有 12 位頂尖 FPS 職業選手資料之事後探索性生物力學再分析規格（Vicon 與 Cortex 雙系統全納入一致規格）。
本規格為事前固定分析契約，**嚴禁寫入任何真實受試者身分代號、原始檔名、實測數值或真實例外片段**；所有真實分析輸出、圖表、繁中報告、例外與封存僅寫入研究資料根目錄 `6.Reproducibility/` 下新建且不可覆寫之唯一階段，絕不修改原始檔或既有封存。
方法層狀態維持 `PROVISIONAL`（探索性再分析）：工程驗收（`PASS_SYNTHETIC`）與封存後獨立重算（`PASS`）通過，不代表確認性臨床或可對外逕行發布之行銷實證核可。

---

## 1. 研究背景、生物力學機制假說與範圍

### 1.1 任務動作本質（禁止盲抄 GridShot 150 秒耐力疲勞斜率）
LargeFlick 為短時（正式任務窗 `20.0 s`、每條件預期 `3` 次重複試次）之高爆發大視角目標切換任務，其神經肌肉控制本質遵循快速精準瞄準之**雙階段控制模型（Two-component ballistic flick + braking / settling control）**：
1. **大位移彈道推進期（Ballistic impulse）**：瞬間高倍率徵召運動單位以產生大角速度甩槍位移；
2. **拮抗急停制動與終端微調鎖定期（Braking & terminal settling）**：接近目標時前臂腕部伸／屈與橈／尺偏肌群快速制動減速，並由手部固有肌維持滑鼠底盤穩定以完成終端微調與食指擊發。

### 1.2 待檢驗之核心生物力學問題與對立假說
以滑鼠條件 `B` 為參考焦點，分別對比 `I`、`DA`、`HS`（不合併對照條件）：
1. **條件間神經肌肉負荷與腕部穩定平衡（問題 Q1）**：在 LargeFlick 中，`B` 是否在遠端操作主力肌群展現可重現的受試者內無量綱活化差異（全窗有效 `RMS` 或 `50 ms` 爆發包絡峰值 `P95_env`），或伴隨前臂「伸／屈腕」與「橈／尺偏」穩定平衡比的系統性偏移？
2. **速度—準確性取捨排查與神經肌肉效率（問題 Q2）**：既有線索觀察到 LargeFlick 命中率 `B > HS`。該表現差異是否能排除「選手在 `B` 只是放慢甩槍速度換取高命中率」之運動學替代解釋？在相同甩槍速度基準下（單位速度肌電代價與回歸控制 `Δspeed = 0`），`B` 的肌電差異是否依然成立？
3. **受試者內試次層級 EMG ↔ 表現關聯與個體吻合度（問題 Q3）**：在控制個人固定效應、滑鼠條件與動態甩槍速度後，同一選手於重複試次間的肌電活化變化是否與 `Score`、`accuracy`（及次要 `hittcount`）共變？受試者層級的 `ΔEMG(B−C)` 與 `Δ表現(B−C)` 是否在同一人、同一對比上吻合（嚴守描述性吻合，不作因果中介宣稱）？

### 1.3 納入母集合與事前肌群分層（依唯讀 Preflight 訊號品質鎖定，未看條件效果）
- **受試者母集合**：全體 12 位頂尖 FPS 職業選手（Vicon 系統 `n = 8` + Cortex 系統 `n = 4`），四種滑鼠條件（`B`、`I`、`DA`、`HS`），每條件預期 3 次重複試次。兩系統各自於原生取樣率獨立處理，**不重取樣、不插值補零、不壓縮時間軸**。
- **肌群事前分層（固定不變）**：
  - **主分析遠端主力肌群（6 條前臂腕部與手部固有／指肌）**：
    1. `Extensor Carpi Radialis`（ECR，伸腕橈偏）
    2. `Extensor Carpi Ulnaris`（ECU，伸腕尺偏）
    3. `Flexor Carpi Radialis`（FCR，屈腕橈偏）
    4. `1st Dorsal Interosseous`（1st DI，食指外展／擊發與橈側捏握）
    5. `Abductor Digiti Quinti`（ADQ，小指外展／右側底盤支撐穩定）
    6. `Extensor Indicis`（EI，食指獨立伸展復位）
  - **次要附錄近端肌群（2 條上臂肌）**：`Biceps Brachii`、`Triceps Brachii`（唯讀預檢確認兩肌於 LargeFlick 具高比例 `< 5.0 µV` 或低頻帶能量占比之 `LOW_SNR_FLAG`，不併入主檢定家族以免稀釋檢定力，獨立於次要附錄與遠近端分工描述完整呈報）。

---

## 2. 輸入閘門、跨系統時間契約與施測順序治理

### 2.1 上游封存與儲存格核驗閘門
執行前必須透過 `reproduction_io.verify_archive` 核對上游已封存階段之 `FINAL_HASHES.json` seal（嚴禁依目錄日期猜測版本），包含：
- `emg_source_completeness`（原始試次來源清單）、`cortex_staging_mr_angles` 與 `cortex_staging_mr_analysis`（全域身分映射、分期與 `capture` 試次配對契約）、`accuracy_hittcount` 與 `performance_four_tasks` 交付鏈。
- 唯一鍵嚴格採用 `KEY = (subject, task, condition, capture_trial)`（`capture_trial` 經 `positive_trial` 正規化為正整數；同時保留 `score_trial` 與 `staging_trial` 溯源欄位，歧義或重複鍵雙側隔離不膨脹）。
- `All_Score.xlsx` 與 Cortex 分期工作簿須逐儲存格核對（僅容許指定成績表 `exact-cell-equivalence` 例外）；`Score`（主端點）、`accuracy`（`100 × 擊殺數 / 開槍數`）、`hittcount`（擊殺數）屬數學相依端點，缺原始開槍數與實際計分起迄時長，**禁止由四捨五入值反推開槍分母，亦禁止將 20.0 秒分析窗當成確認計分 exposure 計算每秒擊殺率**。

### 2.2 Vicon 與 Cortex 訊號與時間契約

| 項目 | Vicon 系統（`n = 8`） | Cortex 系統（`n = 4`） |
|---|---|---|
| EMG 訊號來源 | Intel float32 C3D（mmap），`(stored − OFFSET) × SCALE × GEN_SCALE` | 原生 `.hpf` 二進位檔搭配對應 `.csv`；兩者有效範圍須逐點相容（`rtol = 6e-7, atol = 1e-12`），採用 `.hpf` 原生 float32 陣列與單位 |
| 原生取樣率 | C3D `ANALOG:RATE`（`2000.0 Hz`，且 `fa == fm × ratio`） | `.hpf` `PerChannelSampleRate` 各通道原生速率（允許同錄製多速率，如 `~2148.15 / 2222.22 Hz`） |
| 正式任務窗（`20.0 s`） | 動作與 EMG 皆自 `start = 0.0 s` 起算 `[0.0, 20.0)` | 動作窗 `[S, S + 20.0)`（`S = (start_1based − 1) / fm`）；EMG 窗 `[S − T, S − T + 20.0)`（`T = selected_trigger_index / fa`）；保留 `trigger_diagnostics` 敏感度旗標 |
| 時鐘驗證 | C3D 均勻時鐘與通道數一致性核對 | 所有有限 CSV 時間戳須通過 `float32_division` 驗證：`\|t_csv − float32(row)/float32(fs)\| ≤ 1e-4 s` |
| 通道解析 | 具名肌群 prefix 唯一解析，並須顯式傳入 `--confirm-vicon-numbering-variants` 核對 `Sensor Name` 分頁 | 完整具名 EMG 欄位與左鄰 `X[s]` 時間欄唯一解析，並核對 `Sensor Name` 分頁 |
| `.hpf` 時間戳防呆與施測順序 | 研究者說明規劃順序對應 `Order` 分頁 `S01–S08`；惟 C3D 檔案 `mtime` 僅為匯出時間，數位檔頭無法獨立驗證現場是否偏離規劃表，故並列規劃順位與 `VICON_DIGITAL_TIMESTAMP_UNVERIFIED`（`ORDER_UNVERIFIED`）標記 | `.hpf` XML `RecordingDate` 實測含斜線日期與 **7 位小數秒（`YYYY/MM/DD HH:MM:SS.fffffff`）**；解析器必須先正規化 `/` 與 `-` 並將小數秒截斷／補齊至 6 位微秒再解析。同時比對研究者規劃順位（`S09–S12`）與 `.hpf` 物理時間戳真實施測順序、跨條件洗滌休息秒數（`< 60 s` 旗標）及同資料夾未選入 LargeFlick 重錄檔（2026-12-12 註：「Vicon `S01–S08`／Cortex `S09–S12`」對應假設未獲實測稽核支持，受試者↔規劃列改由研究者提供之 `--order-mapping` 決定，見 [DECISIONS.md](DECISIONS.md) D012；順序稽核僅供描述，不進入任何統計） |

---

## 3. 缺口遮罩、分段濾波與無量綱 EMG 指標定義

### 3.1 無效樣本遮罩（`bad_mask`）與分段零相位濾波
對每條 `20.0 s` 通道訊號建立逐樣本布林遮罩：
1. **`raw_bad_mask`**：非有限值 ∪ CSV 時間欄空白列 ∪ 連續精確零值（`== 0.0`）達 `≥ 10` samples ∪ 任意連續常數區段（相鄰差為 0）達 `≥ ceil(0.01 × fs)` samples；
2. **`guarded_bad_mask`（濾波振鈴緩衝區）**：將每段 `raw_bad_mask` 連續區段向前後各擴張 `round(0.05 × fs)` samples（`±0.05 s`）；
3. **禁止跨缺口全段濾波**：將 `~raw_bad_mask` 切為互不重疊之連續有效片段；僅對長度 `≥ 31` samples（`> 2 × padlen`）之片段各自施作：
   - 二階 Butterworth 帶通 `[20.0 / 0.802, 450.0 / 0.802] Hz`（`sosfiltfilt`, `padtype='odd'`, `padlen=15`）；
   - **系統特定市電與窄頻陷波（主分析必要步驟）**：依系統依序施作 `emg_cohort.NOTCH[system]` 二階帶阻濾波（`sosfiltfilt`, `padtype='odd'`, `padlen=15`，僅套用上限 `< 0.5 × fs` 之頻帶）。另保留「僅帶通、無陷波（`sens_unnotched`）」作為固定敏感度；
   - 長度 `≤ 30` samples 之零碎片段併入 `guarded_bad_mask` 排除。
4. **通道可估門檻與 `LOW_SNR_FLAG`**：
   - 可估門檻：`raw_bad_fraction < 0.05`（`< 5%`）且 `clean_fraction = mean(~guarded_bad_mask) ≥ 0.50`（`≥ 50%`），並成功轉換為微伏（`µV`）；未達者標記 `INSUFFICIENT_CLEAN_SUPPORT` 或 `REJECTED`，絕不補值。
   - 低訊噪旗標：以純淨樣本 `clean_mask = ~guarded_bad_mask` 計算 `bandpass_power_fraction = mean(y_bp²) / mean(x_raw²)` 與陷波後有效振幅 `notch_rms_uv = sqrt(mean(y_notch_uv²))`。若 `bandpass_power_fraction < 0.15` 或 `notch_rms_uv < 5.0 µV`，標記 `low_snr_flag = True`（主分析保留全部通過可估門檻之通道以維持平衡，於固定敏感度排除 `low_snr_flag = True` 重算）。

### 3.2 試次層級 EMG 指標（克服無正式 `%MVC` 分母限制）
因正式 `%MVC` 分母未成立（`formal_usable = False`），**嚴禁將任何指標寫成 `%MVC`**。對通過可估門檻之每條通道（轉換為 `µV` 後之濾波訊號 $z$）：
1. **全窗有效均方根振幅 `rms_uv`**：
   $$\text{RMS} = \sqrt{\frac{1}{|C|}\sum_{t \in C} z_t^2}, \quad C = \{t : \neg\text{guarded\_bad\_mask}_t\}$$
   （同步記錄全窗平均整流值 `mav_uv = mean(|z_C|)` 與標稱 20 秒等效積分肌電 `iemg_uv_s = 20.0 × mav_uv` 作輔助核對）。
2. **`50 ms` 純淨滑動爆發包絡分位數（`p95_env_uv`、`p90_env_uv`、`p50_env_uv`）與爆發—基底比（`burst_tonic_ratio`）**：
   - 令滑動窗長 $w = \text{round}(0.050 \times f_s)$ samples。對所有起點 $i \in \{0, \dots, N - w\}$，**僅保留窗內 $w$ 個樣本 100% 皆屬 `~guarded_bad_mask` 之純淨短窗**，計算短窗均方根包絡：
     $$e_i = \sqrt{\frac{1}{w}\sum_{u=i}^{i+w-1} z_u^2}$$
   - 要求純淨短窗數量 $\ge \max(10, \lceil 0.50 \times (N - w + 1) \rceil)$，否則包絡指標記為 `NaN`。
   - 以線性內插分位數（`np.quantile(..., method='linear')`）提取：
     - `p95_env_uv`（第 95 分位數：代表大位移甩槍推進與急停瞬間之高爆發峰值徵召）；
     - `p90_env_uv`（第 90 分位數：爆發敏感度對照）；
     - `p50_env_uv`（第 50 分位數：試次內持續握持基底張力）；
     - `burst_tonic_ratio = p95_env_uv / p50_env_uv`（`p50_env_uv > 0` 時可估；**於單一試次內部即完成無量綱自正規化**，刻畫脈衝發力清晰度相對於基底緊繃度之比值）。

### 3.3 跨通道固定增益精確抵消之「腕部穩定平衡比」（Wrist Stabilization Balance）
不同肌群通道因欠缺 `%MVC` 具未知固定電極增益倍率 $g_m$，故單一條件下的跨肌群比值不可解釋為絕對共收縮百分比；但在**同一受試者固定貼點配置**下，先於各條件內對**所需肌群同時有效之共同試次**等權平均振幅 $\bar{A}_{i,c,m}$，再取條件間對數比值差，未知固定增益 $g_1, g_2$ 完全精確抵消：
$$\Delta \log_2 \left(\frac{\text{EMG}_1}{\text{EMG}_2}\right)_{i, B - C} = \left[\log_2 \bar{A}_{i,B,1} - \log_2 \bar{A}_{i,B,2}\right] - \left[\log_2 \bar{A}_{i,C,1} - \log_2 \bar{A}_{i,C,2}\right]$$
事前鎖定兩項具明確腕部功能解剖意義的平衡偏移：
1. **伸／屈腕穩定偏移（`ext_flex_balance`）**：背側伸腕肌群幾何平均 $\sqrt{\text{ECR}\cdot\text{ECU}}$ 相對於掌側屈腕肌 `FCR`：
   $$\text{Balance}_{\text{ext/flex}, i, c} = \frac{1}{2}\left(\log_2 \bar{A}_{i,c,\text{ECR}} + \log_2 \bar{A}_{i,c,\text{ECU}}\right) - \log_2 \bar{A}_{i,c,\text{FCR}}$$
2. **橈／尺偏橫向導向偏移（`rad_uln_balance`）**：橈偏伸腕肌 `ECR` 相對於尺偏伸腕肌 `ECU`（對應水平橫向甩槍與尺／橈制動扭矩平衡）：
   $$\text{Balance}_{\text{rad/uln}, i, c} = \log_2 \bar{A}_{i,c,\text{ECR}} - \log_2 \bar{A}_{i,c,\text{ECU}}$$

---

## 4. 動態運動學協變量與 Vicon 同源 C3D 相位切割附錄

### 4.1 同 20 秒窗滑鼠水平運動學指標
沿用 `motion_time_structure` 既驗契約：
- 取滑鼠三標記 `M1, M2, M3`（Vicon 對應 `MOS1, MOS2, MOS3`），要求 `20.0 s` 正式窗 `[S, S + 20.0)` 內三標記座標全數有限且 `residual ≥ 0`（不插值補點；無效則標記 `KINEMATICS_UNAVAILABLE`）。
- 換算為 `mm` 後對原始三維座標施作單次二階 Butterworth 低通濾波 `10.0 / 0.802 Hz`（`sosfiltfilt`, `padtype='odd'`, `padlen=9`），取三標記等權水平 XY 質心 $c_k \in \mathbb{R}^2$，計算逐幀瞬時水平速率 $v_k = \|c_{k+1} - c_k\| \cdot f_m$（`mm/s`）。
- 提取試次層級運動學指標：
  1. **`mean_speed_mm_s`**：20 秒窗平均水平移動速率（`mm/s`；同步保存總水平路徑長 `total_path_mm = sum(v) / fm`）；
  2. **`peak_speed_p95_mm_s`**：水平速率第 95 分位數（`mm/s`，穩健表徵彈道甩槍高速峰值，另存 `peak_speed_p90_mm_s` 與 `median_speed_mm_s`）；
  3. **`low_speed_fraction_50`**：依 `motion_time_structure.summarize`（`threshold = 50.0 mm/s`, `minimum_move_s = 0.10 s`, `merge_low_gap_s = 0.05 s`）計算之低速微調／停留時間占比（另存 `25, 100, 150 mm/s` 多門檻描述敏感度）。

### 4.2 速度—準確性取捨之三層排查機制
1. **直接運動學條件對比**：檢驗 `B − C` 在 `mean_speed_mm_s`、`peak_speed_p95_mm_s` 與 `low_speed_fraction_50` 是否存在減速或停留延長；
2. **單位速度神經肌肉代價（Speed-Normalized EMG Cost）**：於共同有效試次計算 $\Delta\log_2(\overline{\text{RMS}} / \overline{\text{mean\_speed}})_{B-C}$（負值表示每單位甩槍速度所耗費的肌電振幅較低）；
3. **跨受試者條件差之速度協變量回歸校正**：對配對受試者 $i = 1,\dots,n$ 配適 $\Delta\log_2\text{RMS}_{i, B-C} = \alpha + \beta \cdot \Delta\text{speed}_{i, B-C} + \varepsilon_i$，估計截距 $\hat{\alpha}$（即當條件間速度差 $\Delta\text{speed} = 0$ 時之調整後殘餘 EMG 條件差，分別以 `Δmean_speed_mm_s` 與 `Δpeak_speed_p95_mm_s` 檢核）。

### 4.3 Vicon 同源 C3D 相位切割診斷附錄（嚴格限定 Vicon `n = 8`）
鑑於 Cortex 無硬體觸發延遲／時鐘漂移紀錄，毫秒級跨模態相位切割不納入雙系統主分析；僅於 **Vicon 同源 C3D**（光學點位 `fm` 與類比肌電 `fa` 共用單一硬體時鐘 `fa == fm × ratio`，`start_1based == 1`）列為次要機制診斷附錄：
- 將第 $m$ 個動作速度區間 $[m/f_m, (m+1)/f_m)$（$0 \le m < N_{\text{frames}} - 1$）直接映射至同檔案類比樣本區間 $[m \cdot \text{ratio}, (m+1) \cdot \text{ratio})$；
- 依 `50.0 mm/s` 區段遮罩 `moving_mask_50` 將純淨 `~guarded_bad_mask` 肌電樣本切分為**「高速彈道甩槍期（`flick`）」**與**「低速急停微調期（`settle`）」**（要求兩相位各自具備 `≥ 0.5 s` 純淨樣本支撐），分別計算 `flick_rms_uv`、`settle_rms_uv` 與試次內比值 $\log_2(\text{flick\_rms} / \text{settle\_rms})$，檢視 `B − C` 差異集中於推進期或急停微調期。

---

## 5. 統計推論、事前鎖定精簡檢定家族與固定敏感度

### 5.1 兩個估計層級嚴格分離（獨立推論單位永遠為受試者 $N \le 12$）
1. **條件配對對比層級（問題 Q1 / Q2）**：
   - 先於每位受試者、每條件內對有效重複試次等權平均（絕不按試次編號 `1, 2, 3` 跨條件硬配），再對同時具備 `B` 與對照條件 `C`（`C ∈ {I, DA, HS}`）之受試者計算個體配對差 $d_i$：
     - 單肌無量綱振幅／包絡：$d_i = \log_2(\bar{A}_{i,B} / \bar{A}_{i,C})$（`B − C` 方向；**負值 `< 0` 表示 `B` 活化振幅較低**）；
     - 腕部穩定平衡與爆發基底比：$d_i = \text{Index}_{i,B} - \text{Index}_{i,C}$；
     - 表現與運動學：$d_i = \bar{Y}_{i,B} - \bar{Y}_{i,C}$。
   - 推論統計量（當配對人數 $n \ge 3$）：`n`、均值差、標準差（`ddof=1`）、配對 `t(n−1)` 雙側 95% CI、同時 Bonferroni 95% CI（`1 − 0.05 / (2 × m)`）、中位數、Q1/Q3、min/max、`paired dz`、**雙側精確 `2^n` sign-flip permutation `p_perm`**（全列舉 `2^n` 符號組合：$\text{mean}(|\bar{d}_{\text{flip}}| \ge |\bar{d}_{\text{obs}}| - 10^{-12})$）及 `p_bonferroni = min(1.0, p_perm × m)`。
2. **試次層級人內重複量測關聯模型（問題 Q3）**：
   - 以 `subject × task × condition × capture_trial` 為觀測列（最高 144 列），對特定表現端點 $Y \in \{\text{Score}, \text{accuracy}\}$ 與特定肌群無量綱對數振幅 $X = \log_2(\text{RMS}_{\mu\text{V}})$，保留 `(Y, X, mean_speed_mm_s)` 完整且每名受試者至少 `≥ 2` 筆有效試次之子集（要求有效群聚數 $G \ge 6$、含 `B` 且至少 2 條件）。
   - 於該有效子集內**重新執行受試者人內置中（Within-subject centering）**：$X_{it,W} = X_{it} - \bar{X}_{i\cdot}$（注意人內置中精確消去每位選手未知的固定電極增益與欠缺的 `%MVC` 分母！）、$V_{it,W} = \text{mean\_speed}_{it} - \overline{\text{mean\_speed}}_{i\cdot}$。
   - 線性模型設計矩陣：
     $$Y_{it} = \beta_0 + \sum_{g=2}^{G} \alpha_g \mathbb{I}(\text{subject}_i = g) + \sum_{c \in \{I, DA, HS\}} \gamma_c \mathbb{I}(\text{cond}_{it} = c) + \theta V_{it,W} + \beta_W X_{it,W} + \varepsilon_{it}$$
   - 以受試者為群聚計算小樣本修正 **`CR1` 群聚穩健共變異數矩陣**（乘子 $\frac{G}{G-1}\frac{N-1}{N-k}$），對 $\hat{\beta}_W$ 以 `t(df = G − 1)` 計算雙側 `p`、95% CI、同時 Bonferroni CI 與 `p_bonferroni = min(1.0, p × m)`（設計矩陣須滿秩、VIF `< 20`、縮放條件數 `< 1e8`）。

### 5.2 事前鎖定多重比較檢定家族（不可估絕不縮減家族規模）

| 家族代號 | 生理／統計構念 | 涵蓋範圍 | 固定家族數 `m` | 校正方式 |
|---|---|---|---:|---|
| **F1** | 遠端主力肌全窗有效活化強度 | 6 遠端肌 × 3 對比（`B−I, B−DA, B−HS`）：`Δlog2_RMS` | **18** | Bonferroni × 18 |
| **F2** | 遠端主力肌 `50 ms` 彈道爆發峰值 | 6 遠端肌 × 3 對比：`Δlog2_P95env` | **18** | Bonferroni × 18 |
| **F3** | 跨通道增益抵消之腕部穩定平衡比 | 2 平衡比（`ext_flex_balance`, `rad_uln_balance`）× 3 對比 | **6** | Bonferroni × 6 |
| **K1** | 動態滑鼠運動學（排查減速假象） | 3 指標（`mean_speed`, `peak_speed_p95`, `low_speed_fraction_50`）× 3 對比 | **9** | Bonferroni × 9 |
| **F4a** | 控制速度與條件後之人內 EMG ↔ `Score` | 6 遠端肌各自對主端點 `Score` 之 `FE + CR1 / t(G−1)` 斜率 $\beta_W$ | **6** | Bonferroni × 6 |
| **F4b** | 控制速度與條件後之人內 EMG ↔ `accuracy` | 6 遠端肌各自對命中率 `accuracy` 之 `FE + CR1 / t(G−1)` 斜率 $\beta_W$ | **6** | Bonferroni × 6 |

- **結構化次要與機制診斷附錄（事前明列為探索性描述，不混入主家族、不另挖顯著宣稱）**：
  1. 近端 2 肌（`Biceps Brachii`、`Triceps Brachii`）之 `Δlog2_RMS`、`Δlog2_P95env` 及遠近端分工偏移 $\Delta\log_2(\text{Distal\_geom\_mean}) - \Delta\log_2(\text{Proximal})$；
  2. 試次內自正規化爆發—基底比 `Δlog2(Burst_Tonic_Ratio)` 與 `P90_env`、`iEMG` 冗餘檢核；
  3. 單位速度肌電代價 $\Delta\log_2(\text{RMS} / \text{mean\_speed})_{B-C}$；
  4. 次要端點 `hittcount` 之人內 `FE + CR1` 模型，以及受試者層級條件差聯合吻合度（`ΔEMG(B−C)` vs `ΔScore / Δaccuracy / Δhittcount(B−C)` 之四象限人數、Spearman 與 Pearson 描述相關；嚴禁解釋為因果中介）；
  5. Vicon 同源 C3D（`n = 8`）之「高速甩槍期 vs 低速急停微調期」相位 EMG 對比。

### 5.3 七項事前鎖定固定敏感度分析
1. **雙系統分層（System Stratification）**：全部主分析指標一律同表並列 `All (N=12)`、`Vicon-only (n=8)`、`Cortex-only (n=4)` 檢驗跨儀器方向一致性；
2. **逐人留一（Leave-One-Subject-Out, LOO）**：列舉每次移除 1 位選手後之均值差極值（`loo_min`、`loo_max`）與是否發生均值方向翻轉（`loo_sign_flip`）；
3. **無陷波對照（Unnotched Sensitivity）**：僅施作分段帶通、不施作 50/60 Hz 系統陷波；
4. **低訊噪通道排除（Exclude `LOW_SNR_FLAG`）**：移除 `low_snr_flag = True` 之試次通道後重算條件配對與人內模型；
5. **完整 3 次重複試次與試次間變異（Repeatability SD）**：核驗僅保留滿 3 次有效重複試次之配對結果，並描述各條件內跨 3 次試次之標準差（`ddof=1`）；
6. **動態速度協變量調整（Kinematics Covariate Adjustment）**：條件配對層級報告回歸調整 `Δmean_speed_mm_s = 0` 與 `Δpeak_speed_p95_mm_s = 0` 後之殘餘 EMG 條件差截距；試次 FE 模型並列調整 `peak_speed_p95_W` 與未調整速度之係數穩定度；
7. **施測順序、Cortex 短洗滌間隔與觸發敏感度（Order / Washout / Trigger Audit）**：並列研究者規劃順序表（Vicon `S01–S08`、Cortex `S09–S12`）與 Cortex `.hpf` `RecordingDate` 真實物理順序之對照、檢核跨條件洗滌休息 `< 60 s`、同資料夾未選入重錄檔受試者，以及 `trigger1` 敏感度差異試次之影響。（2026-12-12 修訂：規劃列對應改依研究者 `--order-mapping`，理由見 [DECISIONS.md](DECISIONS.md) D012；S7 之排除條件僅為洗滌、觸發與重錄，不依規劃順序是否相符。）

---

## 6. 模組架構與工程驗收門檻（`PASS_SYNTHETIC`）

在觸碰任何 12 人實測資料執行正式分析前，必須於純合成資料上全數通過以下三道工程驗收閘門：

### 6.1 分模組程式架構（與他支線完全隔離）
- `tools/largeflick_signal.py`：7 位小數斜線時間戳解析、`float32_division` 時鐘驗證、`bad_mask`、分段帶通＋系統陷波、全窗有效 `RMS`、`50 ms` 純淨滑動爆發包絡 `P95/P90/P50` 與 `Burst_Tonic_Ratio`、`LOW_SNR_FLAG`。
- `tools/largeflick_kinematics.py`：`M1–M3` / `MOS1–3` 讀取、20 秒水平質心軌跡濾波與速率指標（`mean_speed`, `peak_speed_p95`, `low_speed_fraction`）、Vicon 同源 C3D 相位切割 EMG。
- `tools/largeflick_stats.py`：條件內等權彙整、F1/F2/F3/K1 精確 `2^n` sign-flip 與配對 `t` 區間、跨通道增益抵消平衡比、單位速度效率、速度協變量回歸校正截距、F4a/F4b 受試者 `FE + CR1 / t(G−1)` 模型、個體聯合吻合表與 7 項固定敏感度。
- `tools/largeflick_report.py`：6 組高解析繁體中文出版級圖表（`PNG` + `SVG`）與繁中 `REPORT.md` / `REPORT.html` 報告產生器（含字形／負號／非空／本地連結檢核）。
- `tools/largeflick_run.py`：封存上游 seal 驗證、`All_Score.xlsx` 與分期表逐 cell 核對、前後 `inputs_before/after.json` 雜湊不變性驗證、零個資終端機輸出與 `FINAL_HASHES.json` 封存入口。
- `tools/largeflick_validate.py`：封存後外部獨立 raw-to-table 驗證器（核對 `report_seal_sha256`、從原始 C3D/HPF+CSV/Excel 儲存格獨立重算代表試次與全部主統計家族、核對圖表與 HTML 連結、確認原始輸入零變動）。

### 6.2 純合成已知答案測試（`-W error::UserWarning` 零警告）

| 合成測試情境 | 預期結果與容差 |
|---|---|
| Delsys `.hpf` `YYYY/MM/DD HH:MM:SS.fffffff`（斜線＋7 位小數秒）與 `-` / ISO / `Z` 變體 | 精確正規化至微秒 `datetime` 不靜默回傳 `None`，正確排序試次並區分條件內重複間隔與跨條件洗滌間隔 |
| 20 秒合成訊號植入空白時間欄＋連續 `≥ 10` samples 精確零值＋50/60 Hz 強干擾 | `bad_mask` 完整遮罩延伸零值與 `±0.05 s` 緩衝；分段帶通＋陷波不跨缺口振鈴，準確還原無干擾真值 `RMS` 與 `50 ms` `P95_env` |
| 跨通道未知固定增益倍率（如 `ECR × 7.5`、`FCR × 0.3`） | 單條件比值改變，但條件間腕部穩定平衡偏移 `Δlog2(sqrt(ECR*ECU)/FCR)_{B−C}` 與 `Δlog2(ECR/ECU)_{B−C}` 對任意正數通道增益倍率**完全不變（誤差 `< 1e-12`）** |
| 運動學「放慢速度換高準度／低肌電」合成反例（`Δlog2_RMS = β · Δspeed`，真實截距 `α = 0`） | 未校正 `Δlog2_RMS(B−C) < 0` 呈現假象省力，但速度協變量校正截距精確還原 `α = 0`（容差 `< 1e-9`），成功攔截速度—準確性取捨假象 |
| 不平衡重複試次（如 3 次 vs 2 次）＋重複／歧義鍵值植入 | 先於人內條件等權平均再跨人配對（不按同試次號硬配、不以試次總和取代平均）；歧義鍵雙側隔離不膨脹筆數 |
| 試次層級人內效應與人間效應相反之合成面板（Simpson's paradox） | `FE + 人內置中 + CR1 / t(G−1)` 精確還原真實人內斜率 $\beta_W$，且每位受試者乘上任意個人通道增益常數後 $\hat{\beta}_W$ 與 `CR1` 標準誤**完全不變（`< 1e-11`）** |

### 6.3 獨立數學預言機（Oracle）與暫存副本變異測試（Mutation Testing）
- **獨立 Oracle（`oracle_check.py`）**：嚴禁匯入任何 `largeflick_*` 模組，以純 `numpy`/`scipy` 獨立重寫分段濾波、累積平方滑動 `50 ms` 包絡分位數、腕部平衡差、水平質心速率、窮舉 `2^n` sign-flip、速度校正 OLS 截距與手動投影矩阵 `FE + CR1 / t(G−1)`，全數交叉比對須達 **`rtol = 1e-9, atol = 1e-9`**。（2026-12-12 修訂：`FE + CR1` 之 `se`／共變異比對範圍限於非截距、非受試者 dummy 之實質迴歸項，理由與核可見 [DECISIONS.md](DECISIONS.md) D003；容差不變。）
- **暫存副本 M0 與變異測試（`mutation_check.py`）**：複製至系統暫存目錄執行，嚴禁原地污染工作樹；M0 基線須 `0 failures, 0 errors`，且以下 **8 項關鍵缺陷突變**須全數由單元測試 `AssertionError` 擊殺（**`failures ≥ 1` 且 `errors = 0`**，程式崩潰 `errors > 0` 不計入成功擊殺）：
  1. `M1_omit_zero_run_mask`：漏遮罩連續精確零值（`≥ 10` samples）；
  2. `M2_cross_gap_unsegmented_filter`：跨越缺口直接全段濾波或移除 `±0.05 s` 振鈴緩衝；
  3. `M3_omit_system_notch`：主分析漏施作系統特定 50/60 Hz 陷波；
  4. `M4_invert_contrast_sign`：反轉條件對比符號（`B − C` 誤算為 `C − B`）；
  5. `M5_shrink_bonferroni_family`：縮減事前固定 Bonferroni 家族數（如 `18 → 6` 或因不可估縮小分母）；
  6. `M6_raw_ratio_without_log_gain_cancel`：腕部平衡比改用未取對數之原始振幅加減，破壞跨通道固定增益抵消性質；
  7. `M7_pooled_centering_or_drop_speed_cov`：FE 模型改用跨人混合置中（混入人間增益／速度差異）或漏除動態速度協變量；
  8. `M8_naive_6digit_recording_date`：退回僅支援 6 位微秒之 `strptime('%f')` 導致 7 位小數斜線 `RecordingDate` 解析失敗。

---

## 7. 資料治理與對外行銷實證紅線

1. **零實測數據入 Git**：`LabProject/non2run` 內所有程式、測試、規格、`VERIFY.md`、`CHECKS.json`、`MUTATION.json` 與終端機 stdout 嚴禁包含任何真實受試者代號、原始檔名、實測數值或真實例外路徑。
2. **唯讀來源與不可覆寫封存**：所有真實輸出僅寫入研究根目錄 `6.Reproducibility/` 下新建唯一目錄；失敗階段保留 `INCOMPLETE`，絕不刪除、覆寫或續寫。
3. **行銷實證紅線（`PROVISIONAL`）**：
   - 本研究為 $N = 12$ 之事後探索性再分析，且存在「正式 `%MVC` 分母未建立、Cortex 跨模態硬體延遲／漂移無紀錄、Vicon 個體試次欠缺原始數位時間戳驗證施測順序、缺逐發擊發事件與實際計分起迄紀錄」等結構限制。
   - 任何統計顯著或方向一致之發現，僅定位為**生物力學機制生成證據與 Phase 2 確認性實驗設計依據**，**嚴禁對外直接宣稱為已完成獨立確認之產品行銷實證、絕對 `%MVC` 省力百分比或因果中介證明**。

```mermaid
flowchart LR
  A["上游 13 項封存 seal 與逐 cell 核驗"] --> B["Vicon C3D (n=8, 2000Hz) + Cortex HPF/CSV (n=4, 多速率)"]
  B --> C["bad_mask (空白∪連續零值/常數∪±50ms) + 分段帶通 + 系統陷波"]
  C --> D["F1 全窗有效 RMS (m=18) / F2 50ms 爆發 P95 (m=18) / F3 腕部平衡比 (m=6)"]
  B --> E["同 20s 窗 M1-M3 水平運動學 K1 (m=9): 平均速度 / P95 峰值速度 / 低速停留占比"]
  D --> F["三層速度取捨排查 + F4a/F4b 速度校正人內 FE/CR1 表現模型 (m=6+6)"]
  E --> F
  F --> G["7 項固定敏感度 + Vicon 同源相位附錄 + 研究區封存與外部獨立 raw-to-table 驗證"]
```
