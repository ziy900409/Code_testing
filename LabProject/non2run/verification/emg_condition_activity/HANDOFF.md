# 條件與肌群活動續作交接

更新：2026-12-03（Europe/Amsterdam）。實作提交 `c4a4c01`；前置原始 EMG 核心提交 `3602347`。本檔保存工程狀態，不保存受試者識別、實測數值、實際研究階段路徑或 seal。

## 已完成與範圍

十二人同規格原始 EMG 處理已有可追溯封存；本輪由通過既定檢查的原始振幅完成 GridShot、LargeFlick、SmallFlick、SmallTrack 各自的 I−B、DA−B、HS−B 探索、圖表、繁中報告及獨立實作核對。不執行新的夾角、成績或中介分析，不依成績缺值排除 EMG。

研究要求的主要指標是已驗證任務平均正規化振幅；正式 MVC 有效分母仍未成立，主要結果表明列 NOT_ESTIMABLE。已交付的原始 RMS 人內比值只作探索，不升格為 %MVC 或 %MVC 百分點結果。

## 實作與驗收檔案

| 檔案（相對 `LabProject/non2run`） | 責任與已記錄內容 |
|---|---|
| `tools/emg_condition_activity.py` | 保留全部預期格；人內先平均有效試次、再配對 B；原差值／log2 比值、方向、t 區間、精確符號檢定；共同肌群集合、逐人留一及冗餘 |
| `tools/emg_condition_run.py` | 封存與來源引用閘門、原始輸入核對、Sensor Name 文件及研究者確認、敏感度、資料表、設定與執行紀錄；拒絕既存輸出 |
| `tools/emg_condition_figures.py` | 四條件個體活動圖、B 比值區間圖、共同色階模式／個體熱圖及個體原單位差值圖 |
| `tools/emg_condition_report.py` | 繁中問題回答、完整方向／區間、資料缺口、方法限制及探索性候選排序 |
| `tools/emg_condition_publish.py` | 唯讀已封存表格，調整圖表版面；數值 CSV hash 必須不變，來源封存保持不變 |
| `tools/emg_condition_validate.py` | Python scalar 彙整／配對、獨立 SciPy 區間、手算二項機率、主要指標缺口、文件確認、HTML 連結與圖檔核對；另寫新驗收階段 |
| `tests/test_emg_condition_activity.py` | 不平衡試次、非同號試次配對、缺條件、零分母、單位、品質敏感度、增益不變、區間／符號、共同人集合 |
| `tests/test_emg_condition_mapping.py` | 合成文件標籤；編號差異必須明確確認，不接受不同肌群 prefix |
| 本單元 `SPEC.md`、`VERIFY.md` | 執行前規格、研究者補充、實作證據與方法 provisional 狀態 |
| 本單元 `CHECKS.json`、`inputs.py`、`TRACE.md`、`trace_synthetic.json`、`verify_synthetic.py` | 合成 M0、錯誤突變、line trace 與可重建的驗收程式；不是受試者資料 |

已執行合成回歸七項通過。合成統計 M0 六項通過，四個錯誤突變均產生 assertion failure，errors 為零；不是以 crash 當作抓到錯誤。研究區獨立驗收十項通過。這些是實作／檔案核對，不是方法核可或獨立研究重複。

## 研究區產物如何找回

實際階段名、輸入 hash 與來源引用只讀研究根目錄下 `6.Reproducibility`。研究導航尚未在本輪重建，舊 `navigation/CURRENT.md`／CATALOG 未必收錄本輪產物；目錄名稱只能作候選盤點，不能作有效性或 current 判準。

1. 先檢查候選條件活動獨立驗收階段：必須沒有 INCOMPLETE，`run.json.status` 為 PASS，並核對該階段自身 `FINAL_HASHES.json`。
2. 依該 `run.json.report` 與 `report_seal_sha256` 定位出版報告；用 `reproduction_io.verify_archive` 核對固定 seal 與所有檔案。不能單憑日期、目錄序號或只有成功文字挑選。
3. 由報告 `publication_provenance.json.source_stage/source_seal_sha256` 回到數值分析封存；核對 CSV 不變證據。出版只改版面，`published_at` 與分析的執行時間分開。
4. 由分析 `input_archives.json`、`config.json`、`source_selection.json` 回到來源完整性、十二人原始重算、獨立來源驗證及決策封存；核對每個明示 seal 和交互引用。
5. 讀 `researcher_supplement.json`、`sensor_mapping.csv`、`prior_attempt.json`，保留首次通道文件比對中止的 INCOMPLETE；不得補寫或刪除舊失敗階段。若有多個都合格的候選，並列用途與來源鏈，不自動選最新。

分析執行先於工程提交，因此研究區 `code_version.json.commit` 可能早於 `c4a4c01`。實際執行版本以程式快照及逐工具 hash 核對；出版階段另有 `publication_provenance.json.code`，不能把分析與出版版本混為同一次執行。

## 研究區必讀產物

| 用途 | 檔案 |
|---|---|
| 交付與限制 | 出版階段 `REPORT.html`、`run.json`、`publication_provenance.json` |
| 主要指標缺口 | `primary_normalized_unavailable.csv` |
| 個體活動與 B 配對 | `trial_channel_activity.csv`、`subject_condition_activity.csv`、`paired_subject_contrasts.csv` |
| 摘要與缺失 | `paired_effects.csv`、`pair_missingness.csv`、`subject_task_availability.csv`、`exclusion_reasons.csv` |
| 穩健性與模式 | `paired_sensitivity.csv`、`leave_one_subject_out.csv`、`common_pattern_subjects.csv`、`common_pattern_effects.csv` |
| 候選、冗餘與儀器 | `candidate_ranking.csv`、`metric_redundancy.csv`、`muscle_redundancy.csv`、`instrument_participant_batch.csv` |
| 文件與研究者補充 | `sensor_mapping.csv`、`researcher_supplement.json`、`source_selection.json`、`prior_attempt.json` |
| 來源與重跑 | `input_archives.json`、`inputs_before.json`、`inputs_after.json`、`raw_source_recheck.json`、`config.json`、`code_version.json`、`RUN.ps1`、`PUBLISH.ps1` |
| 獨立驗收 | 獨立驗收階段 `checks.json`、`image_checks.json`、`run.json`、`FINAL_HASHES.json` |

原始上游輸入重新 SHA-256 一次，分析結尾核對其 size／mtime；本輪直接讀取的分析輸入則前後重新 hash。不得描述成所有原始訊號都做了前後雙 hash。舊成功封存與 INCOMPLETE 均保留。

## 方法與研究者確認

- 主指標缺口仍在；目前振幅是全正式窗帶通後 RMS，不是整流平均。兩者定義、替代敏感度及固定參數見 SPEC，不依顯著性改指標。
- 原單位 B、C、C−B 僅作同人同肌群比較；跨人摘要是先各自比較 B 的 log2 比值。不作未正規化振幅的跨人／跨肌群大小推論。
- 每任務、每肌群、每條件先等權平均有效試次；每個 B 對比使用相同個人與肌群，不以同號試次配對。獨立分析單位是受試者。
- t 區間為 pointwise；精確符號檢定檢驗非零差值正向機率，與均值區間估計對象不同。All 的固定主要探索家族為四任務×八肌群×三對比；分層與敏感度只作描述。
- 研究者提供 Sensor Name 對應文件並確認部分 Vicon 肌群名稱正確、只是通道編號不同。確認範圍與原始標籤留在研究區，不推廣到新資料。
- 研究者確認 Cortex 延遲／漂移沒有紀錄；同步保持暫定。MVC 有效收縮時段／正式分母、B 噪音下限與實質改變閾值仍未取得。
- 儀器與受試者群組固定重疊，只能分層描述。不同肌群方向是描述性模式，未作肌群間差異／交互作用檢驗；不由活動增減推論疲勞、效率、改善或肌力比例。
- 候選依覆蓋、處理穩定、個體方向及冗餘挑選，不按 p 值排名。同批結果產生的候選仍為探索性選擇，科學排序只在研究報告。

## 下一輪操作

從 repository 根目錄使用既有環境，先 `git status --short` 保留其他工作；有來源完整性工具的既有未追蹤檔案，不能擅自回復或混入本輪提交。

```powershell
$py = 'LabProject/non2run/.venv-analysis/Scripts/python.exe'
& $py -B -m unittest discover -s LabProject/non2run/tests -p 'test_emg_condition*.py' -v
```

真實重跑依 [README](README.md) 的分析→出版→獨立核對入口，各用研究root內尚不存在的新目錄。`--confirm-vicon-numbering-variants` 僅在本輪明確確認範圍內使用；實際參數應從已核對封存的 `RUN.ps1` 取得。

`verify_synthetic.py` 會寫入旁邊的 CHECKS；既有 CHECKS／trace 已提交，不能原地重跑產生器。需要新增合成證據時，先建立完整暫存副本／新的驗證單元，保留原 bytes。獨立驗收本身也會產生新階段，不追加舊報告。

接續順序：核對上列封存鏈與工作樹 → 補 MVC 有效分母及接受規則 → 若要整合夾角／表現，再另定來源配對、品質與少數指標規格。缺件時繼續明列缺口；不自行核可方法、插值、放寬規則或新開整合分析。

下一個 session 先開本檔，再讀 README、SPEC／VERIFY，最後才讀已核對的研究報告與必要資料表。
