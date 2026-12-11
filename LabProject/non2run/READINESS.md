# Asymmetry 完整重現 readiness

## GridShot 150 秒 EMG 疲勞斜率（JASA）支線狀態（2026-12-11）

接續入口見 [GridShot JASA HANDOFF](verification/gridshot_jasa_fatigue/HANDOFF.md)、[事前規格](verification/gridshot_jasa_fatigue/SPEC.md) 與 [工程驗收 VERIFY](verification/gridshot_jasa_fatigue/VERIFY.md)。本支線工程實作與純合成驗收已完成（`PASS_SYNTHETIC`），尚未執行真實十二人分析。

| 層次 | 目前狀態 | 邊界／後續 |
|---|---|---|
| 事前規格與方法契約 | 已固定 | 採原生多速率、不重取樣、空白∪延伸零值∪緩衝遮罩、分段帶通＋系統特定陷波、純淨 1s Welch 子段、滑鼠速度協變量與固定 F1/F2 家族（各 18） |
| Cortex 150 秒唯讀預檢 | 已於研究區封存 | 詳細逐試次／通道結果與 seal 只存研究區 `6.Reproducibility/`；確認須處理 `float32` 時間欄捨入、相連延伸零值與重錄／短休息敏感度 |
| 通用實作與合成驗收 | **`PASS_SYNTHETIC`** | 單元測試 26/26、獨立 Oracle 5/5（`rtol=1e-9`）、M0 通過且 6/6 暫存副本突變由 assertion 攔截（`errors=0`）；詳見 `VERIFY.md`、`CHECKS.json`、`MUTATION.json` |
| 真實十二人分析與交付 | 尚未執行 | 嚴禁將 `PASS_SYNTHETIC` 誤判為真實結果或方法核可；方法層維持 `PROVISIONAL`（Vicon 順序未由數位檔證實、Cortex 延遲／漂移無紀錄、單試次設計、HPF 零值未官方重匯） |

## 三方關聯整合的目前判定（2026-12-03）

目前續作入口為 [accuracy／hittcount HANDOFF](verification/accuracy_hittcount/HANDOFF.md)，前輪主要結果見 [角度—EMG—Score HANDOFF](verification/angle_emg_score/HANDOFF.md)。來源唯一性、同錄製同窗、各端點獨立集合、四任務條件調整的人內探索、群聚區間、診斷／敏感度、出版與獨立來源／模型重播均已完成並封存；實際數值與有效集合只在研究區。

這是附限制的探索性關聯可用性，沒有解除正式MVC、Cortex延遲／漂移、實際計分時段、同批候選選擇與小樣本方法限制，也沒有因果中介或已驗預測增益結論。研究者另確認四任務accuracy＝100×擊殺數／開槍數、hittcount＝擊殺數；原始逐筆開槍數仍未取得。新增端點有自身規格、合成／獨立核對與封存，不是直接外推Score驗收。

| 新增端點層次 | 目前狀態 | 邊界 |
|---|---|---|
| 實作與交付 | 逐端點整合、A／C模型、敏感度、圖表與繁中報告已封存，獨立驗證PASS | 原始數值、有效集合及方向判讀只在研究報告 |
| accuracy | 原始百分比與百分點線性人內關聯可探索 | 缺實際開槍分母，不反推或聲稱完成二項模型 |
| hittcount | 已確認為擊殺數；計數差主模型及log-mean敏感度完成 | 時長未知，不稱每秒率或命中率 |
| 主要／次要地位 | Score保留主要結果，新端點在看過Score後探索 | 不當成獨立重複證據；方法judge維持provisional |

## 條件活動支線的目前判定（2026-12-03）

接續以 [條件活動 HANDOFF](verification/emg_condition_activity/HANDOFF.md) 為入口。十二人同規格原始 EMG 重算及本輪 B 對照探索均已交付，不能再概括為「完全沒有 EMG 重算」。完整研究 readiness 與正式正規化可用性仍分開判斷；下方較早的門檻表是歷史階段紀錄。

| 層次 | 目前狀態 | 邊界／後續 |
|---|---|---|
| 工程與獨立實作驗收 | 已完成並保留程式、合成證據、研究區核對及 seal | 工程提交 `c4a4c01`；不是生理方法核可 |
| 條件活動探索 | 可使用通過既定訊號／時間支撐規則的原始 RMS；先人內平均試次，再分任務／肌群配對 B | 原單位差值只作同人同肌群比較；群體摘要是人內 log2 比值 |
| 主要正規化振幅與 %MVC 百分點 | 不可估計 | 尚缺有效 MVC 收縮時段、每通道正式分母及接受依據；原始參考比值不可升格 |
| 通道肌群對應 | 已有研究者指定 Sensor Name 文件與編號差異確認 | 保留儲存格、hash、文件與原檔標籤；不將此確認泛化到新資料 |
| Cortex 同步與儀器／批次 | 方法暫定；延遲／漂移沒有紀錄 | 嚴格保留拒絕與儀器分層，不能分離固定重疊的儀器／受試者效果 |
| B 接近噪音與實質改變 | 未有已驗證閾值 | 不加常數；方向人數不是實質重要性判定 |
| 夾角—EMG—表現整合 | 原條件活動支線未做；後續Score整合已完成 | 見上方新單元的規格／驗收；同批探索候選仍不可當獨立驗證 |

本輪結果與實際有效集合只在研究區；不能將某一支線門檻通過推廣成全部研究方法已通過。

## 高面積診斷的分層判定（2026-12-01）

| 項目 | 實作 | 檔案證據 | 方法／因果 |
|---|---|---|---|
| 等權平均與正式面積 | 重算一致 | 只讀既存batch與原C3D；逐來源hash核對 | 不更動既定歷史重現範圍 |
| 時間／追蹤／座標診斷 | 新已知答案、M0與mutation通過 | 研究區新診斷封存與獨立核對 | 只判數學／訊號貢獻；實際動作與硬體原因未定 |
| mouse-frame與短區塊探針 | 合成與實際計算獨立核對 | 與正式結果分欄保存 | PROVISIONAL_DIAGNOSTIC_ONLY；不替代正式研究指標 |
| 既有正式統計與缺失 | 未修改 | 原成功、INCOMPLETE與SmallFlick阻擋保留 | 不新增排除／補值／納入規則或KB judge |

規格與VERIFY在 `verification/dispersion_diagnosis`；真實數字、身分與圖表僅存研究根目錄 `dispersion_diagnosis_20261201_01` 及 `_02`。

2026-12-01（Europe/Amsterdam）；起始 HEAD `ce558a873bb8554a8a90b549c1e05885f664365a`，首次工作樹乾淨。
本階段已獲授權：門檻滿足後依序單試次、十二人、統計與比對；不再要求重複授權。
PASS_SYNTHETIC 是實作證據；充分檔案證據與研究者方法核可各自判定。未取得 judge 不要求憑記憶猜參數。
真實逐筆狀態、來源差異、參數與名單只存研究根目錄 `6.Reproducibility/integration_20261201_01/`。
逐來源身分／任務／條件的交付視圖為 `integration_20261201_02/STATUS.json`，明示引用 `_01` seal；不是重跑或向舊階段追加。

| 條件 | 實作驗收 | 檔案證據充分性 | 方法核可 | 證據位置與缺件／受影響輸出 |
|---|---|---|---|---|
| 完整研究對象與來源身分 | 盤點介面已驗 | 未充分：來源資料夾非研究者身分認證 | 未決 | 研究區 audit_20261130_02/identity_map.csv；全部十二筆仍為 directory_provenance_only_pending_person_confirmation；需正式名冊與來源／別名對照，影響所有個體／組統計 |
| 任務、條件、試次、兩套來源鏈 | 盤點與 selection 已驗 | 局部來源鏈充分；錄製／分期標籤與預期規則未全解決 | 未決 | 同區 raw_inventory、staging_links、condition_completeness、trial_completeness；timing_20261130_02/selection.json；不得猜配或改標籤 |
| 每通道單位、fs、時間基準 | timing／clock_export 已驗 | 所選 Cortex native fs 有來源；全體單位／時鐘未逐筆驗 | 部分同步定義確認 | CORTEX_TIMING_DECISIONS.md；研究區 export_clock_20261130_01；需逐來源 units 與有效時間範圍，影響濾波、峰窗、頻譜 |
| 同步、正式窗、缺失、邊界 | timing_cortex 局部窗已驗 | 正式主窗／頻譜窗、缺失政策、延遲／漂移評估缺 | start-1、analog index/fs、t_EMG=t_C3D-T 已確認；其餘未決 | timing_20261130_04；verification/peak_windows；診斷窗不得升格 |
| 濾波、校正與座標 | 六個相關單元合成通過 | 實際 cutoff 適用性、靜態姿勢來源／列、上臂軸與 Euler 慣例缺 | 暫定 | verification/filtering、calibration、segment_frames、joint_rotation、kinematic_angles、timing；COMPUTATION_INVENTORY.md |
| MVC 試次、處理、分母與通道 | mvc_preprocess／reference／loading／normalization 合成通過 | 原 MVC 試次與處理、貼點、公式/cache 使用／重算與正式 reference 缺 | 暫定；formal_usable=False | 研究區 mvc_reference_20261201_04、mvc_reference_loading_20261201_03；不可用 cache 診斷取代正式分母 |
| 峰、峰窗、頻譜與斜率 | peak_detection／peak_windows／spectral_metrics 已驗 | 正式 adaptive 選峰、秒窗、幅度／功率、grid、時間尺度缺 | 暫定 | 各 SPEC／VERIFY；固定 height 不是歷史 adaptive15 的替代核可 |
| 平面橢圓及全部任務輸出 | ellipse_metrics／window_summary 合成通過 | 同名函式當年解析、平面與單位、5.99／2.45 定義缺 | 暫定 | COMPUTATION_INVENTORY.md 任務表；ellipse_metrics/SPEC、VERIFY；面積單位長度²，非名稱即可證明 95% 均值信賴域；秩不足拒絕 |
| 試次／受試者彙整、統計 | group_means 只驗算術；新介面另驗 | 研究設計、假設／對比、有效試次、排除、模型／校正、效果量／CI 未具備 | 未決 | verification/aggregation/SPEC.md；固定候選 Statistic_table 僅 ai-extracted 線索，statistic.R 空檔非方法證據 |
| 舊結果對應與容差 | 盤點指紋只作候選；新 exact-key 比對另驗 | 未認證身分／指標／窗／單位，無正式 tolerance | 未決 | audit workbook_coverage、row_fingerprints、merge_candidates；verification/comparison/SPEC.md；不得按列配對或調容差 |
| 實際產出版本／模組解析 | 固定 Git blob／AST 已驗 | `2ec841e` 是候選，未證明當年產出與同名模組 | 未決 | HISTORICAL_CODE_REVIEW.md；computation_inventory/SOURCES.json、SUPPLEMENTAL_SOURCES.json |
| 全部單元方法判定 | 十二單元既有 CHECKS／trace 封存 | 可讀／hash 完整不代表方法依據充分 | 全部暫定 | 各最新 SPEC／VERIFY；KB origin/main a5cb69a，相關 judge=null／未建立；KB-WRITES 不變 |

受控官方重新匯出不是獨立工程的先決條件；Delsys 官方轉換來源事實接受，舊五項 NOT_RUN 保留。
現階段不具完整單試次門檻，因而沒有十二人正式納入集合或正式統計。這是現有科學／來源缺件，不是沿用舊授權暫停。
實際原來源 hash、封存與候選重驗見新階段及 verification/integration/PREFLIGHT.json；既有文件 drift 不隱藏、不歸因、不覆寫。
本輪所查現行 audit inputs、最新 loading source snapshots 與 selection outputs 均一致；先前舊文件來源 drift 的歷史紀錄仍保留，這個局部重驗不改判所有舊外部文件。

## 整段任務分散支線的範圍更新

研究者已選「整段任務的相對位置分散」，比較 I、B、HS、DA；見 [增量規格](verification/task_dispersion/SPEC.md)。這項選擇只確認研究區段層級與條件集合，未核可正式起訖／橢圓係數／統計方法。
這條動作標記支線不依賴 EMG／MVC／EMG 重取樣／峰窗；自身來源、任務標籤、正式窗、動作前處理／單位／平面、指標與納入方法仍需確認。完整研究 readiness 與既有封存判定不變。

後續研究者已確認任務 LargeFlick／SmallFlick，兩者均從正式任務起點取 20 秒；最新範圍依 task_dispersion/TASK_SCOPE.md 與 WINDOW_DECISION.md。窗長已確認，逐來源正式起點及其他方法仍須驗證；此局部決策不提升完整研究 readiness。

## 歷史定義實作的新增來源事實與授權

研究者確認 Vicon data 第一個樣本就是分析起點，十二個來源資料夾分別為不同受試者；這條支線可依原 canonical_id 作十二位個體，不合併跨儀器別名。Cortex 仍用唯一分期 start-1。
研究者明確選擇原濾波／橢圓面積、個體條件內試次等權平均、各任務重複量數 ANOVA 與 Bonferroni；詳 task_dispersion/ANALYSIS_DECISION.md。這是允許附限制重現數值的明確範圍選擇，不代填 KB judge。
新增實作為 tools/task_dispersion、task_dispersion_run、dispersion_plotting、dispersion_statistics；支線沒有 EMG／MVC gate。四個代表試次通過 source／BA濾波／scalar covariance area 獨立核對後才全批。
第一輪 Vicon reader 沒有套固定候選的 MOS2／RMD1 mapping，原因與舊封存保留；增量 label_mapping_01 只補精確白名單，沒有改訊號或為舊結果調參。
完整研究的其他計算、硬體／EMG 時鐘與五項 NOT_RUN 仍保持既有狀態。此分散支線的真實逐筆狀態、實際納入、統計與圖表只在研究目錄新 dispersion 階段。

分散支線的結果現行交付為 dispersion_results_20261201_01：LargeFlick 完整十二人統計獨立核對通過；SmallFlick 有必要試次含無效／缺失標記。研究者無既定處理規格，因此其完整集合推論未執行，不自行剔除或補值。這個部分交付不改判完整研究 readiness。
