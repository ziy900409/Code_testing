<!-- ARCHIVE_NAVIGATION_START -->
## 目前入口：研究封存導航（2026-12-02）

先讀研究資料根目錄內 `6.Reproducibility/README.md` → `navigation/CURRENT.md` → 主題頁與 `CATALOG.json`。建立、查詢、唯讀檢查及 agent 啟動指示見 [ARCHIVE_NAVIGATION.md](ARCHIVE_NAVIGATION.md)，本輪交接見 [NAVIGATION_HANDOFF.md](NAVIGATION_HANDOFF.md)。

目前手指角度是中指–無名指 **M–R**：`u = R.M.Finger2 − R.M.Finger1`，`v = R.R.Finger2 − R.R.Finger1`。下方 I–M 提案與舊分析為歷史；來源配對、分數 cells 與同來源 EMG 品質證據仍可在明示範圍內支援目前研究。不要依日期或整個前綴選擇／廢棄階段。

導航將執行、資料完整性、獨立實作驗證與方法狀態分開；父 INCOMPLETE 與子封存各自記錄。Heading 正式選定研究量、全域 dispersion、診斷重算與正式 EMG／%MVC 可用性也分開判讀。實際階段、來源 seal、當次檢查及未決項只在研究區，不進 Git。
<!-- ARCHIVE_NAVIGATION_END -->

# 專案進度

## 目前接續：SmallFlick 角度僅條件比較與小指 MCP 角（2026-12-17）

探索性、只看角度（不需 Score 配對）的 I／B／HS／DA 比較；真實數值、seal 與圖只在研究區新階段，皆未改既有階段。
- `tools/finger_mr_angle_conditions_run.py`：沿封存 M–R 逐試次角度，納入 Score 缺失但角度有效的 Vicon:S05（12 人），不重算角度；同 `secondary_conditions`。11 人子集逐值重現原封存、numpy 獨立 RM-ANOVA／paired t 一致。研究區 `finger_mr_angle_conditions_20261217_01`。
- `tools/finger_p_mcp_angle.py`、`tools/finger_p_mcp_run.py`、`tests/test_finger_p_mcp_angle.py`：研究者定義小指 MCP 角＝angle(P1−W, P2−P1)，P1／P2＝R.P.Finger1／2（Vicon RLT1／RLT2），W＝R.Wrist.Uln／Rad（RUS／RRS）中點代表掌骨方向；0°＝成直線，無號 3D、屈伸與側偏混合。窗／濾波／拒絕規則同 M–R；144 試次全有效、逐試次獨立 C3D oracle 全過；13 項合成測試通過。研究區 `finger_p_mcp_angle_20261217_01`。
- `tools/finger_angle_conditions_figure.py`：兩面板個人配對線＋條件平均／Cousineau–Morey 人內 95% CI（PNG 300dpi／PDF），研究區 `finger_angle_conditions_figure_20261217_01`。
- `All_Score.xlsx` bytes 已非 preflight snapshot（研究者說明：人工檢視時重新排序，未改其他內容）。2026-12-17 唯讀比對：四工作表表頭、列數、逐 cell 值與 cache 及位置皆與 `finger_angle_score_preflight_20261202_01/workbook_cells.json` 相同，無公式；僅檔案 bytes 不同。既有封存的 cell 參照仍有效，但凍結 snapshot 檢查的 Score 相關重跑會以 `IMMUTABLE_SOURCE_CHANGED` 拒絕，需研究者決定是否建立新 snapshot 階段。

## 目前進度：GridShot 150 秒 EMG 疲勞斜率（JASA）工程實作與純合成驗收通過（2026-12-11）

事後探索性疲勞支線（納入 Vicon 與 Cortex 十二人一致規格）已完成通用模組實作與純合成工程驗收（`PASS_SYNTHETIC`）；**尚未執行真實十二人分析與封存後驗證**，不可誤認為真實結果已交付。入口見 [HANDOFF](verification/gridshot_jasa_fatigue/HANDOFF.md)、[事前規格](verification/gridshot_jasa_fatigue/SPEC.md)、[工程驗收](verification/gridshot_jasa_fatigue/VERIFY.md) 與 [單元說明](verification/gridshot_jasa_fatigue/README.md)。

- 已建置 `tools/gridshot_jasa_signal.py`、`gridshot_jasa_kinematics.py`、`gridshot_jasa_stats.py`、`gridshot_jasa_report.py`、`gridshot_jasa_run.py` 與獨立驗證器 `gridshot_jasa_validate.py`；純合成單元測試 26/26 通過（0 failures/errors/warnings）、獨立 Oracle 5/5 通過（`rtol=1e-9, atol=1e-9`）、M0 基線通過且 SPEC §7 全部 6/6 暫存副本突變由 assertion 攔截（`errors=0`）。
- 唯讀預檢（真實清單、缺口明細、採集時間與 seal 只存研究區 `6.Reproducibility/`）與規格契約維持不變：主分析 6 條前臂／手部主力肌 × 3 個 B 對比（固定家族 F1 `Δslope_MDF` = 18、F2 `Δslope_RMS` = 18）、近端 2 肌次要附錄、同步 `slope_speed` 協變量與 7 項敏感度。方法層維持 `PROVISIONAL`；待確認執行指令即可跑全十二人真實分析與封存後獨立驗證。

## 目前接續：accuracy／hittcount 次要探索已交付（2026-12-03）

最新入口為 [次要端點 HANDOFF](verification/accuracy_hittcount/HANDOFF.md)、[操作說明](verification/accuracy_hittcount/README.md) 與 [事前規格](verification/accuracy_hittcount/SPEC.md)。本輪已完成各端點獨立整合、A／C 主模型、固定敏感度、診斷／逐人移除、PNG／SVG、繁中報告及封存後獨立驗證。實際科學判讀、有效人數／筆數、係數／區間與來源 seal 只存研究區。

研究者在新關聯結果前確認四任務 accuracy＝100×擊殺數／開槍數、原始 hittcount＝擊殺數。accuracy 效果為百分點，hittcount 主效果為擊殺數差；沒有實際開槍數，不反推分母；實際計分時長未確認，不使用分析窗或 offset 冒充 exposure。

主模型採個人固定截距、B參考、人內預測變數與受試者群聚CR1／t區間；A家族固定6項、C固定18項。擊殺數另做Poisson log-mean QMLE敏感度，並非命中率或每秒率。沿用既定肌群、原始RMS／B參考與已驗M–R角度；不重算訊號、不重選候選，Score及端點獨立的角度—EMG結果直接重用。

八項新增合成測試與十項沿用測試通過；M0及突變以assertion／errors分開判定。最終報告22項產物驗收通過，封存後獨立驗證38項通過，全部主模型可估；少人數儀器分層等敏感度保留不可估狀態。數值／圖檔沿完成的候選產物逐bytes複製後重新驗原cell、集合、模型與全部正式來源，INCOMPLETE不是已驗上游，亦未被續寫或改成功。

Score維持主要結果，新端點為看過Score後的次要探索。正式MVC、Cortex延遲／漂移、計分時長、同批候選選擇與小群組推論限制仍在，無因果中介或已驗預測增益結論。下節保留前輪整合範圍；其新端點待執行狀態由本節更新。

## 前輪：M–R 夾角、EMG 與 Score 整合（2026-12-03）

已完成來源串接、三組探索關聯、診斷／敏感度、PNG／SVG、繁中 HTML 與獨立驗證，成功階段均已封存。先讀 [本輪 HANDOFF](verification/angle_emg_score/HANDOFF.md)、[操作說明](verification/angle_emg_score/README.md) 與 [事前規格](verification/angle_emg_score/SPEC.md)。實際研究階段、seal、個別有效集合、科學數值與判讀只在研究根目錄。

| 項目 | 已完成範圍／限制 |
|---|---|
| 身分／試次／來源整合 | 全域身分、任務、條件、capture 試次唯一串接，保留原始試次與 cell／來源；角度和 EMG 同錄製、來源 hash、起點／窗長交叉核對，歧義不擴張筆數 |
| 三組主要關聯 | 角度—Score、角度—EMG、條件及夾角調整後的 EMG—Score；各自建有效集合，不以其他端點缺失裁減 |
| 模型與穩健性 | 個人固定截距、B 參考、人內預測變數、CR1／t 群聚區間；人間描述、共線性、殘差、逐人移除、條件平均、儀器及既定 EMG 處理敏感度另存 |
| 指標／解讀 | 重用已驗 M–R 平均角度與一致原始 RMS；三候選肌群沿同批 B 對照排序，探索性；不作正式 %MVC 或因果中介 |
| 實作驗收 | 十項合成測試通過；M0 通過、六種突變由 assertion 揭露且無 errors；獨立來源／陣列／EMG／子集／模型重播十一項通過 |
| 出版／封存 | 字型、負號／下標、PNG／SVG與連結驗收通過；出版數值表逐檔與分析封存完全相同，未重新選擇或估計結果 |
| 成績版本 | 指定工作簿 bytes hash 與上游不同，全部原 cell／type／cache／location 完全一致才允許使用目前檔案；新舊 snapshot 及未知變動原因只存研究區 |
| 新端點 | 前輪僅來源查核；後續次要探索、圖表／報告及獨立驗證已完成，見上方最新交接 |

研究者確認 Score 越高越好；後續新端點的公式與尺度另由研究者確認，見上節，不由Score方向延伸推定。Score 演算法／實際計分時段、正式 MVC 分母、Cortex 延遲／漂移仍未確認。原任務窗不能冒充成績涵蓋時段；工程通過不授予方法 judge。

續接先讀最新次要端點HANDOFF並核對封存鏈；不再重做已交付分析。新來源、端點定義或方法變更須另立增量規格及新階段，不覆寫舊封存或重跑舊證據產生器。來源完整性工具原有未追蹤檔案不屬本輪提交。

## 原始 EMG 與 M–R 探索的實作紀錄（2026-12-03）

提交 `3602347` 已完成原始一致處理、MVC 候選、品質／時間支撐拒絕、B 配對、人內 M–R 角度模型、敏感度、繁中報告及代表實檔獨立核對。原始流程與驗收入口見 [原始 EMG 操作說明](verification/emg_cohort/README.md)；真實數值與有效集合只在研究區。
本支線使用 sign-flip 與角度模型；後續條件活動改採符號檢定並增加共同肌群集合等分析，兩者假設與範圍不可混寫。該原始支線已做角度—EMG 探索，當時未做 EMG—成績整合；後續關聯整合現已完成，見上方新單元，仍不作因果解釋。正式 `%MVC`、Cortex 同步及濾波適用性限制依各階段保留，不由工程驗收提升。

## 條件與肌群活動：目前接續狀態（2026-12-03）

已完成本輪實作與研究區交付；工程提交 `c4a4c01`，前置原始 EMG 核心提交 `3602347`。續作先讀 [HANDOFF](verification/emg_condition_activity/HANDOFF.md)；下方較早的「尚未重跑／沒有正式指標」只保留當時範圍，不能據此否認本輪探索性產物。

| 項目 | 目前狀態 | 可追溯入口 |
|---|---|---|
| 十二人同規格原始 EMG | 已有可追溯探索性重算；與正式正規化分開 | [原始流程說明](verification/emg_cohort/README.md) |
| 四任務 B 對照條件活動 | 已完成人內等權試次彙整、獨立 B 配對、方向／區間、敏感度與共同肌群集合 | `tools/emg_condition_activity.py`、`tools/emg_condition_run.py` |
| 圖、繁中報告與出版 | 已交付；出版版僅調整圖表版面，既有 CSV hash 保持一致 | `tools/emg_condition_figures.py`、`emg_condition_report.py`、`emg_condition_publish.py` |
| 獨立核對 | 已驗收表格、配對、區間、符號檢定、多重比較、連結與圖檔；不代表方法核可 | `tools/emg_condition_validate.py`；真實 checks 與 seal 在研究區 |
| 正式正規化主指標 | NOT_ESTIMABLE；保留缺口表，未以暫定原始 MVC 比值替代 %MVC | [SPEC](verification/emg_condition_activity/SPEC.md)、研究區 `primary_normalized_unavailable.csv` |
| 通道對應 | Sensor Name 文件加研究者明確確認；文件與原檔名稱並列 | 研究區 `sensor_mapping.csv`、`researcher_supplement.json` |
| Cortex 時間對齊 | 依既有嚴格時間欄契約；延遲／漂移仍暫定，研究者確認沒有紀錄 | 研究區 `source_selection.json`、`config.json` |

本輪合成單元測試七項通過；統計合成 M0 六項通過，四個錯誤突變均由 assertion 揭露且無 errors。研究區獨立核對十項通過，適用範圍為實作／檔案，不能稱新的獨立研究驗證。實測樣本數、方向、p 值、候選排序及科學判讀只留研究報告，不複製至本檔。

下一步：先按 HANDOFF 核對研究區封存與當前工作樹，再取得 MVC 有效收縮時段／每通道分母及接受規則；若續做整合分析，先另訂同試次夾角／EMG／表現的品質與指標規格。本輪並未授予新整合分析結果的方法核可，也不重跑舊證據產生器。現有來源完整性工具的未追蹤檔案仍保留，不能誤列為本輪提交。

## I–M 四點夾角與 SmallFlick 分數整合提案（2026-12-02）

研究者明示向量I1→I2與M1→M2，並提供分數來源及對象儀器範圍；本輪以四點定義為準，保留先前口述指別不同的註記。規格與來源hash在 `verification/finger_angle_score`。
唯讀分數／配對工作簿及候選配對另封存研究根目錄 `finger_angle_score_preflight_20261202_01` 至 `_06`；初版試次表示問題與一次參數傳遞失敗均保留，`_06`明示引用INCOMPLETE前次檔案。
儀器政策後全部SmallFlick分數列有唯一錄製候選，capture與staging在同時存在時一致；尚未核可numeric pairs，也未計算真實角度、相關或p值。下一步先四點有效性與整合驗收，再按SPEC作受試者內主要分析及EMG／heading次要分析。
固定候選included_angle忽略第四點已有舊合成證據，不能直接使用舊欄位代表本輪I–M角；原科學工具、歷史封存與既有heading變更保留。

## heading 研究量正式化分析（2026-12-01）

研究者決定：研究量＝手指在滑鼠上的位移（heading 面積）；SmallFlick 以剛體重建補 M2 為主分析，可用試次平均與排除 Cortex:S10 為敏感度；原始 mm² 為主、log 為敏感度；條件順序 I, B, HS, DA。
入口 `tools/heading_analysis_run.py`，規格／已知答案／mutation／獨立核對在 `verification/heading_analysis`；結果在研究根目錄 `heading_analysis_20261201_01`，獨立核對 `_02` 全數通過。
兩任務現皆有完整 12 人統計；主分析條件差異不顯著。圖：配對點線＋受試者內 95% CI＋雜訊底限帶；兩兩差異 Bonferroni 同時 CI。
待決：滑鼠標記剛性品質門檻（少數試次不符剛體）是否事前訂定；目前未刪除任何試次。

## 隨滑鼠轉動座標重算（2026-12-01）

研究者指示改用隨滑鼠轉動的座標作診斷並重做分析。新入口 `tools/mouse_frame_dispersion_run.py`，規格／已知答案／mutation／獨立核對在 `verification/mouse_frame_dispersion`。
heading（主要）：M1–M3 水平投影逐幀求 yaw，把 M2−手指水平向量轉回滑鼠朝向；plane（對照）：沿用三點平面座標，因貼點平面傾斜隨滑鼠／條件而異，只作對照。
正式窗、濾波、係數、等權平均、納入與統計設定不變；真實結果在研究根目錄 `mouse_frame_dispersion_20261201_01`，獨立核對 `_02` 全數通過。
LargeFlick 正式面積主要反映滑鼠 yaw 幅度；heading 座標下條件差異仍不顯著；SmallFlick 仍依完整性規則阻擋。
更正：初版文件稱 heading 分散「接近追蹤雜訊」是未量測的粗估。以滑鼠上剛性標記 M2−M4 走同一 heading 流程量得的雜訊底限，多數格遠小於手指 heading 面積；此底限不含手指皮膚標記的軟組織誤差。
研究者決定（2026-12-01）：研究量為「手指在滑鼠上的位移」＝heading 座標面積。正式全域結果保留為歷史重現；heading 分析的納入／呈現規則見下一階段規格。

## 高面積來源診斷（2026-12-01）

研究者指定三個條件組，已由封存指標重算等權平均，固定檢查這兩人的四條件及相同條件既存群組。新入口 `tools/dispersion_diagnosis_run.py`、規格與合成證據 `verification/dispersion_diagnosis`；原主程式與正式科學單元未改。
真實逐試次六面板圖／訊號與來源鏈另封存研究根目錄 `6.Reproducibility/dispersion_diagnosis_20261201_01`，獨立 scalar area／分段 trace／向量化 body frame 核對與結論另存 `_02/REPORT.html`，不追加既有封存。
指定組均非單次試次拉高；量測顯示全域方向／座標表達是重要貢獻，濾波並未造成放大。這是訊號與數學層的診斷，實際動作、握持、錯標及硬體成因仍不可單靠這些資料判定；正式窗、權重、納入與統計完全保留。
mouse-frame與去除短區塊均值只作診斷，不核可替代指標或填寫KB judge；SmallFlick及原五項NOT_RUN維持原狀。

更新日期：2026-12-01（Europe/Amsterdam）。本文件不保存受試者識別、來源資料檔名或衍生數值。

| 階段 | 狀態 | 證據／下一步 |
|---|---|---|
| 需求及資料存放規則 | 已確認 | 完整 12 人；真實資料及報告僅存於指定資料根目錄 |
| 歷史版本定位 | 已定位候選，未證明為原始產出版本 | 本機 `origin/workfeature`：`2ec841e6373529f807b6a1c1b56a57ead5189eef`；整個分支提交日期 2025-10-12，`non2run` 最後修改 2025-06-11 |
| 階段 A：盤點工具 | 已完成並執行 | `tools/repro_audit.py` |
| 合成測試（原基線） | 22 項通過、1 項跳過 | 盤點＋時間軸／同步／來源選擇測試；Windows 帳號無建立符號連結權限 |
| 真實資料盤點 | 已完成並驗證 | 正式報告：資料根目錄內 `6.Reproducibility/audit_20261130_02/REPORT.md` |
| 完整來源與整合表比對 | 已完成第一輪；確認有來源未納入可追溯結果 | 詳細名單、編號差異與候選合併來源均存於正式報告區 |
| 階段 B：執行環境 | 已恢復獨立驗證環境 | Python 固定、全部依賴含 hash 鎖定；實際匯入與相容性通過；不宣稱還原當年環境 |
| 階段 B：時間／取樣／同步實作 | 已建立規格、驗證與新入口 | verification/timing；九個錯誤副本皆被 assertion 揭露；研究方法保持暫定 |
| 階段 C：兩套儀器小範圍核對 | 已完成時間診斷，實際同步仍未證實 | 正式階段報告：資料根目錄內 6.Reproducibility/timing_20261130_02/REPORT.md |
| 階段 C：完整科學重跑 | 尚未執行 | MVC／峰值窗／濾波／校正／統計與同步事實仍待驗證 |
| 階段 D：Cortex 同步入口與逐通道診斷 | 已實作並完成同一來源局部核對 | `verification/timing_cortex`；真實報告 `6.Reproducibility/timing_20261130_04/REPORT.md`；局部通過不代表整段時鐘通過 |
| 階段 E：HPF／CSV 匯出與 trigger 證據 | 已完成同一試次檔案核對，方法仍未決 | `verification/clock_export`；真實報告 `6.Reproducibility/export_clock_20261130_01/REPORT.md` |
| 階段 F：空白時間與 native 零值來源 | 儲存／reader 層已核對；官方重新匯出未取得，成因未決 | `verification/native_origin`；現行真實報告 `6.Reproducibility/native_origin_20261130_02/REPORT.md` 及 `SUPPLEMENT.md` |
| 階段 G：官方啟動診斷與採集來源鏈 | 本次可啟動；已核對入口格式限制；重新匯出未取得 | `verification/official_reexport`；真實報告 `6.Reproducibility/official_reexport_20261201_01/REPORT.md` |
| 階段 H：MVC 參考表驗證 | 實作驗收與獨立檔案診斷完成；方法暫定 | `verification/mvc_reference/VERIFY.md`；真實報告 `6.Reproducibility/mvc_reference_20261201_04/REPORT.md`；嚴格拒絕保持 |
| 階段 I：MVC 讀取／通道來源鏈 | 實作與檔案候選驗收；正式對應仍未決 | `verification/mvc_reference_loading/VERIFY.md`；不提升公式/cache 或 mapping |
| 階段 J：獨立科學計算單元 | 十二單元通過合成驗收；方法暫定 | `COMPUTATION_INVENTORY.md`、各 SPEC／VERIFY、`verification/computation_inventory/SUMMARY.json`；沒有真實 iMVC 或完整單試次重現 |
| 階段 K：readiness／新驅動與 cohort 診斷 | 新介面與合成整合通過；完整研究門檻未滿足 | `READINESS.md`、`verification/integration`、`aggregation`、`comparison`；真實逐筆狀態只存研究區新階段，沒有正式指標／統計 |

## 驗證紀錄

- 獨立環境：`LabProject/non2run/.venv-analysis/Scripts/python.exe -B -m unittest discover -s LabProject/non2run/tests -v`：22 項通過、1 項因 Windows 符號連結權限限制跳過。
- 盤點環境確認：Python 3.12.10、openpyxl 3.1.5、ezc3d 1.7.0；這不等於歷史科學分析環境已恢復。
- 正式報告匯出完成，沒有 `INCOMPLETE` 標記；所有輸出檔雜湊與受查工作簿的來源雜湊均重新核對通過。
- 報告記錄的盤點工具雜湊與目前工具一致；兩次盤點間原始錄製檔的大小與修改時間均未改變。
- 詳細研究資料只存在資料根目錄；本文件不記錄個別識別、試次、來源檔名或衍生數值。
- 獨立科學驗證環境的固定版本與候選來源 hash：`verification/timing/ENVIRONMENT.json`；重建步驟：`ANALYSIS_ENVIRONMENT.md`。沒有找到歷史套件鎖定檔。
- 已執行候選角微分函式的合成資料驗證；真實試次只讀取原始訊號及時鐘，沒有執行濾波、MVC、峰值或統計。
- 非零首影格的 C3D linspace 時間伸縮、函式內 EMG 路徑覆蓋與浮點 arange 長度錯誤有可執行缺陷證據；頂端／迴圈測試覆蓋與固定頻率呼叫另有來源行號證據。
- 新入口不匯入歷史驅動程式。白名單載入三個候選角微分函式，僅改 Time 長度、傳入實際頻率並複製輸入；原始程式保持不動。
- 真實來源選擇、事件候選、兩套試次標籤、各欄時鐘失敗原因及逐樣本映射均在正式 timing 報告。Cortex 仍有缺失／非均勻時鐘；未靜默刪除、補零或重建。
- 真實來源的執行前後 SHA-256／大小／mtime 一致；正式盤點產物與新報告輸出雜湊已核對。`timing_20261130_01` 是本階段初版診斷，保留；以 `_02` 作現行交接。

## 盤點規則修正

- 第一版以預期錄製編號判定缺漏，未分離檔案數量與試次標籤。複核後已修正為兩層查核，不擅自認定檔名或分期表任一方為正確編號。
- `audit_20261130_01` 保留作為初版稽核紀錄，不作為當前盤點結論；已驗證的現行版本是 `audit_20261130_02`。
- 身分別名僅由任務檔擷取，不將一般儀器校正檔前綴當作受試者別名。

## 下一步

已依研究者定義修正：`start-1`、analog 相對索引／實際 fs 取得 trigger 時間、每通道用原始時間欄截取 `[S-T,S-T+D)`。
`93a327e` 與原 `verification/timing` 保留；`_02` Cortex 映射仍只作舊假設下的歷史診斷。
本次不修改共用 `timing.py`、候選主程式、重取樣或正式目標頻率；獨立重讀核對原始 token、列號、時間與訊號。
`timing_20261130_03` 在來源雜湊階段遇 Excel 鎖定檔，保留 INCOMPLETE；入口新增排除 `~$` 鎖定檔及合成回歸。
`timing_20261130_04` 使用 `_02/selection.json` 同一來源與明示診斷窗；Vicon 時間軸／映射逐位元組回歸一致。
全部通道在本次局部窗通過，但完整有效範圍的時鐘仍未通過；完整缺失、精度、padding、失敗原因與局部原始列界限留在資料根目錄。
匯出精度可與格點殘差相容，不代表已證明硬體等間隔或已解決缺失；不授予完整時鐘／整套科學流程通過。
trigger 在保留的歷史規則及明列敏感度組合下有一致的唯一候選；門檻／持續長度與未來多事件選擇規則仍暫定。
本次合成測試、錯誤注入、來源 hash 與舊 trace 差異見 `verification/timing_cortex/VERIFY.md`、`CHECKS.json`。

後續已找到同一 CSV 的 HPF 原始候選，並按每通道名稱／DataIndex／payload 原始 index 核對完整儲存值；在字串捨入精度內一致。
各通道 fs 已有 native PerChannelSampleRate 字段依據；不再只依 CSV 端點估計，也沒有用手冊約數替代。
float64 nominal 時間與部分字串有差異；四種浮點運算假設全數保留，其中 float32 列號／float32 fs 除法與各通道有效時間字串相容。
這是同批資料探索後的表示法重現，不證明匯出軟體版本或硬體均勻取樣；沒有改寫時間欄或升格為完整時鐘通過。
內部與尾端空白時間欄、native 儲存零值、前後原始列均已另存；不能以零值判斷結束或自行裁短。
HPF trigger 字段、C3D analog 單位／縮放與 CAP 的 analog 來源鏈已保存；本次搜尋範圍內未取得足以確定接線／偵測參數的設定紀錄。
研究者回覆不確定當年軟體版本與 trigger 設備／接線／設定；保留未決，不新增方法核可。
本階段 49 項合成測試：48 項通過、1 項權限跳過；13 類新增錯誤注入均被 assertion 揭露。原 19 類證據保留。
獨立 scalar 重讀核對 HPF payload、CSV 原 token、binary32 假設、XML bytes 與來源／輸出 hash 通過；入口見 `verification/clock_export/verify_report.py`。
舊 timing_cortex VERIFY 的自動產生區塊修復為 UTF-8，僅改呈現；原 CHECKS 與 trace 未改。

1. 先讀 `verification/clock_export/SPEC.md`／`VERIFY.md`／`SOURCES.md` 與資料根目錄 `export_clock_20261130_01/REPORT.md`；同步局部窗仍以 `_04` 為證據。
2. 取得當年 exporter 版本／選項、可信重新匯出或原採集紀錄，判斷空白時間欄與 native 零值如何產生；不先選重建、插值或排除方法。
3. 取得 trigger 接線／型號／設定紀錄；HPF 名稱與一般廠商手冊不能證明實際電位、極性或延遲，也不能自行核可門檻與多事件規則。
4. 等待各任務正式主窗及中頻率窗；診斷窗不可升格。設備延遲與跨時鐘漂移仍未量測。
5. 分別驗證 MVC、濾波／校正、角微分座標／樣條、峰值窗格及統計，再接入新科學驅動程式。先完成每套完整單試次指標驗證，之後才擴至完整 12 人；原 Excel 保留。

## 最新交接：native_origin

- 起始 HEAD 與預期相符，工作目錄乾淨；未切換歷史分支。新實作獨立於同步及正式科學流程。
- 同一 selection 的完整 HPF payload 與 reader 輸出逐位元一致；新路徑獨立取得 descriptor、原 sample index 與 byte offset，沒有依 reader metadata 定位。
- 全部 missing 列、前後支撐列與各 data block 邊界均保存原 token、原始 CSV bytes、hex 與 index；內部及尾端範圍和各通道儲存範圍分列。
- 同一資料中有效時間下亦有 native 零值；零值不能辨識 missing 或錄製結束。沒有補時間、裁短或插值，也沒有從不同 fs 推定異常。
- CAP 引用的 CAL／marker 檔案取得 writer 字串與 analog／採集設定原文、行號及前後 hash；檔案格式版、writer、目前安裝版與當年 HPF/CSV 匯出版分開。
- 這是檔案來源鏈，未證明 CAL 是不可變的當年實際設定；trigger 接線、極性、門檻、持續時間、多事件規則與延遲仍未決。
- 官方工具的登錄、檔案版、hash、簽章及 GUI 嘗試已保存；僅讀到啟動畫面，後續程序不在，原因未知。未取得官方重新匯出，五項新舊匯出比較全部 NOT_RUN。
- 研究根目錄遞迴設定候選、指定研究文件文字、CAP 引用及 ZIP 名稱盤點已保存；未解析的 PDF 圖像／照片／工作簿／archives payload 不作不存在證據。
- `_01` 因原始時間欄重名而拒絕，保留 INCOMPLETE；`_02` 改以唯一訊號欄之前一欄定位，沿用同一試次，沒有挑選訊號品質。
- 新 M0：59 項，58 通過、1 項既有權限跳過；另有 3 項已知答案。12 類新增錯誤均由 assertion 揭露，errors 另列；舊證據保持不動。
- 獨立重讀核對 byte offsets、bits、原 CSV bytes／token、完整 zero/time 交叉表、missing runs、支撐列及 hash；舊 clock_export 完整 scalar 訊號／時間核對亦通過。
- 新驗收見 `verification/native_origin/SPEC.md`、`VERIFY.md`、`CHECKS.json`；實作正確性不升格為 exporter 算法、硬體時鐘或研究方法已確認。

下一步先讀本階段 SPEC／VERIFY 及真實報告 SUPPLEMENT／FINAL_HASHES；保留 `_04` 的局部同步適用範圍。
需要可運行的官方 HPF-to-CSV 入口，或同一 HPF 的既存官方重新匯出，附實際版本、全選項／操作紀錄與來源／輸出 hash。
再取得採集狀態／封包或裝置計數器／凍結設定及接線證據，分辨 zero／blank 的生成層。不要要求研究者憑記憶猜測。
一手 HPF index/event 格式及對應版本未取得前不解碼；正式窗、缺失處理、延遲／漂移與後續科學單元仍待確認。

## 最新交接：official_reexport

- 起始 HEAD 為預期 `d3fc62ba1b0fe75db1d9cfe8e0e3984d799cbf94`；首次檢查無既有工作區變更。沒有切換歷史分支或執行主科學流程。
- 先寫 `verification/official_reexport/SPEC.md`；舊 FINAL_HASHES、工具程式 hash 與同一 selection 的 HPF 新副本核對通過。真實證據仍只存研究目錄。
- 本次有時間戳的單次啟動可進入 main／Review，歷史「啟動畫面後程序消失」未重現；身分、session／desktop、cwd、runtime、捷徑、stdout／stderr 與精確事件時間窗均保存。
- 沒有提出歷史根因已修復的結論；目前 runtime 不缺、互動桌面可用只適用本次。沒有正面的授權錯誤證據，歷史原因保持未決。
- 官方 Import File 實際清單僅 DELSYS／SHPF；官方資料庫文件一致。沒有驗證可接受 legacy HPF 的入口；已核對安裝範圍沒有獨立 EMGworks File Utility。公開 DLL 不作支持入口。
- 沒有匯入、改副檔名、連接、採集或啟用授權；只正常關閉本次自行啟動的程序。正常關閉退出碼不是歷史啟動退出碼。
- 未取得官方重新匯出；時間原點、精度／token、blank／nonfinite、樣本數／identity、值與原 bytes 五項比較全部 NOT_RUN。選項保留 UNKNOWN_NOT_REACHED。
- CAP → CAL／marker 原文、writer、ctime／mtime、hash 及既有 backup 的逐行差異保存。它們是現存檔案證據，未證明哪份為不可變的當年錄製設定。
- 補做提案相關方法頁的本機視覺檢視；實體 PDF 頁碼與投影片編號分列。所查頁支持貼點／研究計畫／分析示意，未新增同試次接線或採集狀態證據；未讀圖片與未解析資料仍明列。
- pypdf 影像遮罩警告與 WinRT 呈現失敗輪次保留；成功的 Windows.Data.Pdf 呈現才用於指定視覺發現。沒有安裝軟體；不從擷取失敗判定文件沒有證據。
- 合成 M0、已知答案、錯誤注入與來源 hash 見新 CHECKS／VERIFY；初次 symlink mock 的短路徑比對 assertion 失敗留 PRECHECK，正規化 fixture 後重驗。errors／崩潰不當 assertion 通過。
- 獨立 native 原 bytes／CSV token 與舊 clock_export 完整 scalar／float32 表示法重讀，以及新舊封存核對，見真實 independent_verification 與 repo GUARDS；舊 CHECKS／trace 不覆寫。
- 注意：一份現存研究簡報與舊擷取 hash 不同，原完整 verifier 在文件 hash assertion 失敗；traceback 與舊／新 hash 保留。核心重驗以逐 bytes 相同的舊核心 manifest view 排除補充文件 guard，不能稱完整舊文件來源通過；本階段重新擷取文件前後 hash 另驗。未回復或覆寫他人文件。
- 實作、檔案、因果與研究方法四層保持分開；新來源不改同步、正式窗、EMG 重取樣或目標頻率，不解碼 event/index/ANB，不增加方法核可。

下一步：使用已授權且已有可用獨立 HPF 官方轉換工具的機器，或取得同一 HPF 的既存官方重新匯出，附完整版本／操作／選項與來源及輸出 hash。
若需安裝工具，必須另獲安裝授權；本次沒有安裝。取得當年採集狀態／封包或裝置 counter、凍結設定及接線紀錄，不能要求研究者猜測。
trigger 極性、門檻、持續時間、多事件規則、延遲／漂移、缺失處理與正式分析窗仍未決；完整 12 人分析仍未執行。

## 最新交接：mvc_reference

研究者新確認：所有既有轉換均使用 Delsys 官方工具。接受為來源事實；當年版本／選項、zero／blank 成因、硬體及研究方法仍未決。
受控重新匯出保留為匯出成因的補充比較，不再阻擋獨立科學單元。既有五項 NOT_RUN 不因這個來源確認改成 PASS。
續接起始 HEAD 為預期 `3e86dd6cc0dce62d72a11921422858e485000097`；原有 PROGRESS 變更與所有未追蹤檔案均保留，沒有執行歷史主程式。
同一 selection 的 MVC 參考表算術／精確通道對齊已完成實作驗收，不重算真實 iMVC。原 SPEC_CHECKS 與正式模組 mutation 分開保存；最終計數由 CHECKS、REGRESSION 及 VERIFY 腳本產生。
原 `_01` seal／工具 hash／來源 hash、size、mtime 續接核對通過；未通過 reference 的拒絕保持，未修表、猜分母或略過缺值。
獨立 XML／Decimal／pandas 逐格、公式/cache、範圍、摘要及候選 AST 核對在 `_04` 封存；invalid_denominator 的檔案層判讀與數值有效性分開，invalid_reference 不作通道錯配證據。
`_02` 保留 reader 尚未支援 shared formula 的 INCOMPLETE；`_03` 為補上受限共用公式後的成功封存；`_04` 再加入空公式／shared master 拒絕驗收。既有階段不追加或覆寫。
合成 trace／impact、VERIFY、UTF-8／隔離／新舊封存 guards 見 `verification/mvc_reference`；舊 CHECKS／trace 與同步程式未改。
本輪已 fetch 既有 KB 並讀 `origin/main a5cb69a`；MVC 概念未建立／judge 未取得，需求留 `verification/kb-drafts/KB-WRITES.md`，沒有擴寫限定其他研究專案的 KB 佇列。
本輪僅 commit 程式、合成證據與一般文件，不 push；歷史啟動交接仍保留於 [HANDOFF_20261201_MVC_REFERENCE.md](HANDOFF_20261201_MVC_REFERENCE.md)。

下一步先讀本單元 SPEC／VERIFY 與研究根目錄 `_04` 的 REPORT／independent_verification／FINAL_HASHES。取得實際通道／肌群 mapping、原 MVC 計算與公式/cache 的使用／重算來源證據後，再決定可否建立正式 reference。
MVC 試次、濾波／包絡／最大窗與方法判定未完成前，不接正式 iMVC；正式窗、EMG 重取樣與目標頻率均保持不變，完整十二人與統計仍未執行。

## 最新交接：mvc_reference_loading

起始 HEAD 與預期 `e5ed1807872a3646436b3f1b133f33e598a034b9` 一致；首次工作樹乾淨，後續變更均保留。沒有 CodeGraph 索引，未建立索引。
新驗收單元為 `verification/mvc_reference_loading`；先寫 SPEC，再建立指定 sheet／SHA-256 的嚴格讀取及有來源的精確對應介面。舊 mvc_reference 程式與全部驗收產物不變。
固定候選碼的讀取端使用未指定 sheet／engine 的 read_excel，再取最後列第三欄起，以 .values 做除法。這是靜態程式規則，不能自行推論所選資料曾錯配。
EMG_processing 在格式判斷前無條件覆蓋傳入路徑；因此同一 selection 的當年 processing_data 欄位／順序保持 unresolved。條件式欄序投影與實際執行證據分開。
歷史命名字典、逐通道原名／命名／MVC 欄／摘要 cell、來源定位及完整報告只在研究目錄新階段；候選版本仍未證明是當年產出版本。
當前 pandas 的預設 sheet 與 cache 路徑有安裝版來源證據；當年 engine、版本、實際載入檔案、sheet 與 cache 更新／使用仍未決。
新介面沿用 audit_reference／align_reference；缺規則、碰撞、重複名稱、缺來源及未證明處理順序都拒絕完成對應。formula/cache 診斷只引用舊 _04，formal_usable 永遠 False。
合成已知答案、正式模組 M0／mutation（repo 與 checks 的 assertion／errors／exit 分欄）、trace／impact、回歸及新舊封存核對見新 VERIFY、CHECKS、GUARDS。
現行研究階段為 `6.Reproducibility/mvc_reference_loading_20261201_03/`；本輪 `_01` 因獨立 verifier 誤將有效檔案候選也預期為 invalid_reference 而停止，INCOMPLETE 與 assertion 原狀保留。`_02` 為前版成功封存，亦保留。新 PRECHECK 保存原因及修正，未放寬正式邏輯。
既有所有階段（含 INCOMPLETE）保留。來源前後 hash／size／mtime、獨立 AST／原 XML／header 核對另存現行階段；有效檔案候選但處理順序未證明時為 mapping_unresolved，無效 reference 才是 invalid_reference。
新增 guard 曾因既有程式 CRLF／Git LF 的 raw-byte 判準失敗；已用原 Git filter 核對未變動內容，未重寫舊檔。舊證據與新 index／commit bytes 仍分別逐 bytes 核對。
KB 本輪 fetch 後 origin/main 仍為 a5cb69a；MVC 概念未建立／judge 未取得，學習需求沿用本機 KB-WRITES，未寫入限定其他專案的 KB 佇列。
實作、檔案、因果與方法判定分列；實際貼點／肌群、MVC 試次與處理定義、公式接受依據仍缺。Delsys 官方轉換來源已接受，舊五項 NOT_RUN 維持。
不接入真實 iMVC、不跑歷史主程式、完整十二人或統計；同步、正式窗、EMG 重取樣與目標頻率保持。驗收通過後只 commit，不 push。

下一步先讀新 SPEC／VERIFY 及研究階段 REPORT／claims／source_chains／independent_verification／FINAL_HASHES。取得可認證的實際產出版本與同試次處理來源、通道到電極紀錄及 MVC 計算／公式重算依據，再由研究者判斷方法。

## 最新交接：獨立科學計算單元

續接 HEAD adc7dca，首次工作樹乾淨；未 reset／切歷史分支，沒有 CodeGraph 索引，未建立索引。
先核對既有工具／證據／固定候選／鎖定環境與研究封存，再建立 COMPUTATION_INVENTORY 及十二份 SPEC；實作清單按依賴排序，各單元不超過四個相關函式（共同輸入 gates 另列）。
十二單元：filtering、mvc_preprocess、calibration、segment_frames、joint_rotation、kinematic_angles、normalization、peak_detection、peak_windows、spectral_metrics、window_summary、ellipse_metrics。
目前 repo 94 項、通過 93、既有權限跳過 1；獨立 checks 共 30 項，正式 mutation 35 類均有 assertion 揭露且無新 errors。執行數字由 SUMMARY／CHECKS／REGRESSION 產生。
部分 mutation 僅 checks 揭露，repo 欄為零的缺口保留於各 VERIFY；暫存 M0、兩欄 assertion／errors／exit 分開，errors／crash 不算 kill。
所有合成 trace／impact 均已執行；SPEC hash 不變。參考數值子集與其 mutation 另存 SPEC_CHECKS；executable checks／參考鑑別是在寫入實作後、首次正式執行前完成，同一 agent，不宣稱獨立 agent 盲實作。
SPEC_PRECHECK 保留浮點完全相等比原 SPEC 過嚴的參考 assertion；按既定容差修正 harness。CHECKS_PRECHECK 保留初版 cutoff 上移越過 Nyquist／窗加長越過支撐造成的 errors，未當 kill；最終採保持有效域的數值錯誤注入。
白名單 AST 純函式核對確認 candidate arm 退化、四點角忽略第四點、proximal-only offset 返回零及 Euler 輸出軸順序；moving 窗與座標往返亦有已知答案。這些是候選行為核對，不是正式修正方法核可。
方法全部暫定：上臂 cross_product_proposal、Euler 慣例、固定 height 選峰、秒窗、頻譜幅度／功率及 grid、橢圓 ratio／係數與群組權重均沒有研究預設。候選 adaptive15 selector／外層 pipeline 只做靜態來源盤點。
MVC 原路徑查明為原 fs 帶通→notch→abs→低通→歷史 Fourier resample→每試次單點 max→跨試次 max；RMS／moving 是別的分支。沒有重算真實 iMVC，沒有提升公式/cache 或通道 mapping 為正式 reference。
校正是叢集局部座標／虛擬肘與靜態旋轉 offset；沒有來源授權做 EMG 基線扣除或猜感測器係數。第六列參考姿勢不能自行升格正式值。
本輪只讀既有研究封存，沒有建立真實輸出或研究目錄操作紀錄；所有成功／INCOMPLETE 與舊 evidence 保持。start-1、analog index/fs、t_EMG=t_C3D-T、不重扣 first_frame、正式窗、EMG 重取樣與目標頻率均不變。
KB 已 fetch 並讀 origin/main a5cb69a；現有相關概念 judge=null，其他需求未建立，留 verification/kb-drafts，不擴寫限定其他專案的 KB queue。

下一步先讀 COMPUTATION_INVENTORY、十二份 SPEC／VERIFY 及 computation_inventory/SUMMARY／GUARDS。封存後不要重跑產生器覆寫 baseline；一般 checks 與 guards --verify 是唯讀，變更計算依 incremental mode 建立新證據。
真實逐通道 fs/cutoff 與訊號處理核對尚未執行：需同次來源／native fs、正式參數適用性及對應小範圍計算範圍；本輪合成值不是實際通道 fs。
完整單試次尚缺實際產出版本／模組解析、原 MVC 與校正姿勢來源、貼點／通道 mapping、正式 reference／公式策略、峰與頻譜方法／正式窗、完整時鐘與 missing 策略、延遲／漂移評估及重取樣決策。取得方法及來源後，須建立新驅動逐中間量驗收。
每套完整單試次驗收後才能擴至十二人與統計；本輪沒有這些執行。官方 Delsys 來源事實接受，舊五項 NOT_RUN 原狀保留，受控重新匯出不阻擋獨立單元。

## 最新交接：readiness 與可追溯整合入口

2026-12-01（Europe/Amsterdam）；起始 HEAD `ce558a873bb8554a8a90b549c1e05885f664365a`，首次工作樹乾淨；全部既有檔案、成功與 INCOMPLETE 保留。沒有 CodeGraph 索引，未建立索引。
本階段授權已涵蓋依驗收門檻推進完整單試次→十二人→統計／舊結果比對，不再沿用前階段「另獲範圍授權」限制；科學來源與方法門檻仍必須成立。
[READINESS](READINESS.md) 分列實作／檔案充分性／方法核可；十二筆來源身分均只有資料夾 provenance，未認證為研究對象，不能以來源數量宣稱十二人通過。
先寫 integration／aggregation／comparison SPEC，再建立 reproduction_* 新入口；沒有執行歷史主程式、頂端 I/O 或測試片段，也沒有修改既有科學單元。
介面涵蓋 preflight／dry-run、明示 selection 試次、cohort、封存指標彙整／統計／比對與 verify；正式 task adapter 尚未實作／驗收，回傳 ADAPTER_NOT_ACCEPTED，不以 manifest 自填 approved 提升 diagnostic_only 單元。
合成 recipe 組裝已驗單元，保存不同 fs、原時間、原索引、每步值、單位、分母來源與指標 lineage；另驗 hierarchy、exact-key comparison、封存與來源改動。合成空間圖僅驗數值呈現，不宣稱正式任務圖已完成。
執行數字由新 CHECKS／REGRESSION／VERIFY 產生；M0、repo／checks assertion、errors 與 exit 分列，扣除 M0 reds，crash 不算 kill。舊產生器與 trace 未重跑／覆寫。
真實資料階段 `6.Reproducibility/integration_20261201_01` 只做來源 hash 重驗、cohort manifest 與每筆門檻狀態；保留既有 selection，補足的 task 分支依來源完整性及 audit 路徑序，不依訊號結果選樣。
預期試次／條件沿用舊盤點的 provisional 表，與實際錄製來源分開，錄製編號／分期標籤不改寫；subjects、正式納入集合為空，不把來源候選升格實驗單位。
統計 SPEC 記錄固定候選 rm_anova／Bonferroni posthoc 的靜態線索；實際設計、納入／排除、有效試次、假設／對比、模型／假設檢查、效果量／CI／精度未具備，沒有自行補統計方法或對齊舊 p 值。
舊工作簿保持唯讀，公式/cache 診斷仍引用既有 MVC 階段；來源／窗／單位／定義與容差未認證，正式 pairs 為空，沒有真實數值差異或因果結論。
具體科學缺件仍為正式名冊與來源／別名 mapping、原 MVC／校正姿勢／通道貼點／公式策略、正式窗與 missing／延遲／漂移／重取樣、上臂軸／Euler、峰／頻譜／ellipse 定義與研究者方法判定。
KB 已 fetch，origin/main 仍 a5cb69a；相關 judge=null／未建立，學習需求留本 repo，不修改限定其他專案的 KB queue。Delsys 官方轉換來源接受，舊五項 NOT_RUN 不變。
新來源 revalidation 保留先前已知文件 drift；封存完整性與原來源一致性分開，不能稱全來源通過。真實差異位置與 hash 只在研究目錄。
下一位先讀 READINESS、三份新 SPEC／VERIFY、研究階段 REPORT／cohort_manifest／source_revalidation／independent_verification／FINAL_HASHES。取得缺件後增量實作正式 task adapter，逐中間量及全部輸出獨立驗收封存，才進全批／統計。
本輪只 commit，不 push；新 index／commit bytes 與記錄 hash 以 integration/guards.py 另驗。已封存產物不得直接重跑覆寫；修改另建增量證據。

本階段最終合成驗收（由 integration/finalize.py 產生）：repo 109 項、通過 108、既有跳過 1；新整合 15 項，獨立 checks 6 項，13 類 mutation 全由 assertion 揭露、無新增 errors。正式研究方法核可 NONE。

研究 `_01` 已封存，獨立 CSV／hash／身分／標籤／逐筆狀態核對通過；本輪所查現行 audit inputs、最新 loading source snapshots 與 selection outputs 一致。先前舊外部文件 drift 的歷史紀錄不因此改判。
另建 `integration_20261201_02/STATUS.json`，按每筆來源身分／task／condition 保存預期、實際來源角色與工作狀態，明示引用 `_01` seal，沒有向已封存 `_01` 追加。來源身分未認證為真人，完整單試次／十二人仍未通過；正式統計與舊結果數值比對未執行。
新 guard 初版錯把已提交且逐 bytes 相同的 CRLF trace 先過 Git clean filter，因而 assertion 拒絕；最小重現與三種 hash 留 GUARD_PRECHECK。修正為先驗 exact bytes，只有不同時才核對原 Git filter；沒有改舊 trace。原 PROGRESS 混合換行保留，新增行使用 LF；index／commit bytes 仍另驗。

## 最新範圍選擇：整段任務相對位置分散

2026-12-01；基線 6388cef，起始工作樹乾淨。研究者明確選擇每試次整段任務的相對位置分散，比較 I、B、HS、DA；新 verification/task_dispersion/SPEC.md 記原文及適用範圍。
正式任務起訖／實際 task 標籤、橢圓參數與主要指標、聚合／納入及統計方法仍未核可。已詢問實際任務與整段起訖依據，不沿用舊碼固定窗或由檔名猜任務。
這條動作標記支線不需 EMG／MVC／重取樣／峰窗；不把完整研究的其他缺件當成它的永久先決條件。自身來源／窗／時鐘單位／前處理／指標與方法仍要驗收。
本次僅增量規格與進度更新；舊 SPEC／VERIFY／CHECKS／trace 及全部研究封存保持。沒有修改計算、產生真實數值或執行統計，也沒有新增研究者 judge 核可。

研究者後續已確認實際任務為 LargeFlick 與 SmallFlick；文字補充見 verification/task_dispersion/TASK_SCOPE.md，取代「實際任務未確認」。兩任務分開整理 I／B／HS／DA，不混合軌跡；正式起訖與分開／聯合統計設計仍待確認。原 task_dispersion SPEC 與 DOCUMENT_CHECKS 不覆寫，新增 DOCUMENT_CHECKS_TASKS 保存本次文件差異。

研究者再確認兩任務固定時長均為 20 秒；最新增量決策見 verification/task_dispersion/WINDOW_DECISION.md，動作窗為正式任務起點 S 起的 [S,S+20)。Cortex start-1／實際 fm 與不重扣 first_frame 不變，其他來源正式起點未因本次回覆自動核可。
此決策解除兩任務窗長未知，不解除逐來源起點、橢圓／前處理與統計方法的待決；沒有修改計算或執行真實分析。DOCUMENT_CHECKS_WINDOW 保存相對 f6034f6 的文件差異，原科學證據與研究封存保持。

## 最新交接：task_dispersion 實作與歷史定義重現

起始 HEAD 89a4afa，工作樹乾淨；沒有 CodeGraph index，未建立索引。研究者新確認 Vicon data 起始即分析起點、十二個來源資料夾是不同受試者，並明確選擇歷史濾波／面積、試次等權平均、各任務重複量數 ANOVA／Bonferroni；新事實與範圍見 ANALYSIS_DECISION。
先寫 IMPLEMENTATION_SPEC／dispersion_statistics/SPEC，再建立獨立 motion reader／20秒窗／filter→relative XY→ellipse／繪圖與統計入口。沒有執行歷史主程式；EMG／MVC不再作此支線的gate，既有同步與五項NOT_RUN不改。
初版harness近零值atol=0及未關NPZ造成的 assertion／Windows鎖檔error留 IMPLEMENTATION_PRECHECK；按既定容差與context manager修正，不算科學缺陷或mutation kill。
初版真實preflight的Vicon欄名不認是reader缺少固定候選 vicon2cortex 映射，不是已證明缺標記；原封存保持，label_mapping_01 保存原runner／tests及增量M0／mutation／trace。新preflight明示引用舊seal，不改數學或調參貼舊值。
新回歸及mutation數字由SUMMARY／CHECKS／label_mapping_01/REGRESSION產生；errors與assertion／退出碼分欄，扣M0 reds，crash不算kill。舊計算單元／CHECKS／trace不改。
兩任務×兩系統四個來源規則選出的代表試次，已完成來源、原索引、BA／SOS與scalar covariance area獨立核對後才啟動全批。真實逐筆來源、輸出、圖及統計只在研究目錄 dispersion 階段。
候選程式runtime仍未知；20秒／新確認Vicon起點不等於候選舊窗，5.99 reported area與2.45圖半徑的幾何面積分列。歷史r不當正確軸比檢定。不同儀器原XY物理可比性與統計方法適用性仍屬明列限制，沒有代填KB judge。
所有舊成功／INCOMPLETE與先前source drift範圍保留；本支線通過不宣稱完整Asymmetry所有指標重現。驗收通過後只commit、不push；新source／artifact與index／commit bytes另核對。

最終交付為研究根目錄 `6.Reproducibility/dispersion_results_20261201_01/RESULTS.html` 與 run／independent／invalid_markers。LargeFlick 完整十二人集合已完成歷史定義統計，Decimal個體條件彙整、statsmodels raw ANOVA、SciPy與歷史PG配對核對通過；SmallFlick 有必要試次的20秒窗含原始標記無效／缺失，完整集合統計保持阻擋。
研究者回覆沒有核可的缺失／最低有效試次規則或完整重建來源，因此未剔除或補值，也未提供SmallFlick完整集合p值。已成功試次與失敗來源／原索引／validity證據全保留；四個代表試次與全批的metric及每步NPZ arrays一致。
原 `dispersion_execution_20261201_01` 父階段因完整工作皆須成功的獨立核對assertion而保留INCOMPLETE，其single／batch子封存保持。新results階段引用prior batch seal、逐bytes核對原父階段未變，分開核對成功試次與保留失敗工作，交付部分結果而非把INCOMPLETE改成功。
新回歸117項、既有跳過1項；獨立checks5項，原13類與reader增量2類mutation均由assertion揭露且無新errors，數字見SUMMARY／兩份CHECKS。科學與源頭限制保留，不把數值重現當整體方法judge或完整兩任務通過。


## I–M 四點與SmallFlick整合執行交接（2026-12-02）

本節更新本檔前面的提案/僅盤點狀態。新規格/實作與驗收在 `verification/finger_angle_score_execution`、`verification/finger_angle_statistics`；原finger_angle_score提案與舊SOURCE_EVIDENCE/REVIEW原樣保留。
入口 `tools/finger_angle_score_run.py preflight|run`；只寫研究目錄不存在的新階段。正式配對依subject/task alias/condition/capture key，儀器政策、score/capture/staging trial、Motion_File、原cell/公式/cache與四標記原index分欄保存。
20秒窗先截取，再四點座標低通，再I2−I1及R.M.Finger2−R.M.Finger1，用已驗angle_between；主要時間mean、次要時間SD。3D節段夾角不稱純外展角，保留先前口述指別不同；手指R.M.Finger2與滑鼠M2不混用。
研究預檢 `finger_angle_score_acceptance_20261202_01`（初版缺值狀態診斷）與 `_02`（現行正式配對及四標記預檢）均保留。缺分數及無效手指逐筆拒絕，不補值；有效配對規則於來源預檢後、角度–Score結果前固定，依使用者指示每人每條件至少一個有效配對、雙方相同試次等權平均，四條件完整才進模型。
研究分析 `finger_angle_score_analysis_20261202_01` 已完成兩儀器代表、全批與模型，但EMG通道decoder-surrogate序列化失敗，原狀保留INCOMPLETE；`_02` 以可逆JSON escapes重做EMG品質、逐bytes沿用角度/統計/圖並封存，沒有重算模型。獨立統計核對 `_03`；交付入口 `finger_angle_score_report_20261202_01/REPORT.html`。所有真實數值/識別/例外僅在研究根目錄，repo只留通用程式與合成證據。
主問題分開人內角度偏差及人間平均角度，受試者隨機截距、REML/BFGS、normal Wald95%CI；次要三關聯Bonferroni×3，條件六比較另×6。模型不可辨識/不收斂保留失敗，不自動改模型；小群組漸近CI、缺失非隨機、Score計分起訖/算法、貼點及非因果限制明列。
Heading按相同motion hash與窗連既封存primary。EMG已做逐試次儲存QC及介面；通道貼點、完整逐試次同步/延遲/漂移、正式RMS處理及可用MVC分母仍未決，不產正式平均RMS或%MVC，也不阻擋角度–Score。
新單元M0/mutation分開assertion/errors/exit，扣M0 reds，crash不算kill；前版harness失敗保留。原計算單元與舊產生器未改未重跑；UTF-8、資料隔離、來源、新舊seal與index/commit bytes另驗。以獨立index只commit本輪bytes，保留全部先前staged/unstaged，不push。
重新執行需新階段；先讀兩單元SPEC/VERIFY、現行研究REPORT與失敗清單，不改寫成功或INCOMPLETE封存。方法judge未提升，實作/檔案充分性/方法/因果分層，具體EMG與計分來源缺件見研究報告。


## 中指–無名指 M–R 定義更正與內部簡報（2026-12-02）

本節更新本專案當前研究量：研究者明確更正為R.M.Finger2−R.M.Finger1與R.R.Finger2−R.R.Finger1的3D夾角。舊I–M結果/程式/證據/成功與INCOMPLETE均保留歷史，不改名冒充M–R；看過舊結果後同資料再分析，不稱獨立驗證。
新單元 `verification/finger_mr_score` 的SPEC/分單元VERIFY/trace/impact/M0/mutation為本輪驗收；native mapping由固定2ec841e literal核對為RMD1/RMD2/RRG1/RRG2，逐錄製唯一解析，未猜RRD或回退I標記。
入口 `tools/finger_mr_score_run.py preflight|run|verify`；重新預檢全部MR四標記，不沿用IM有效性。原正式20秒start−1、截窗後濾波、向量角mean/timeSD、試次等權/同一有效Score集合及統計方法不變。
研究封存依序為 `finger_mr_score_preflight_20261202_01`、`finger_mr_score_analysis_20261202_01`、`finger_mr_score_verify_20261202_01`。固定來源代表獨立核對先於全批，全部成功試次原C3D/BA/scalar核對及代表/批次逐bytes一致；Decimal/REML profile/GLS/ANOVA/CI另驗。
內部簡報入口為研究root `6.Reproducibility/finger_mr_score_briefing_20261202_01/REPORT.html`：三張16:9繁中主圖、逐人及模型診斷附圖、300dpi PNG與向量PDF、speaker_notes與完整可追溯資料連結。一般95%、CM人內95%、Bonferroni家族同時95%CI清楚區分，不畫個別預測帶或依p值加挑選。
新cohort_sets從全部來源名冊列INCLUDED/EXCLUDED，整人缺Score也明列，修復舊排除JSON漏列；所有n由實際集合產生，沒有固定12群組文字。新報告取代舊定義的當前解讀，但不覆寫舊封存。
主/敏感度/次要保留REML/BFGS/Wald與三項/六項Bonferroni設定；失敗狀態照實，KB judge未提升。角度非純外展、Score起訖/算法、缺失、小群組CI、系統/貼點及非因果限制保留。
Heading按新有效配對集合連同source SHA/原窗之封存primary。EMG/MVC同來源儲存QC引用原封存，貼點、同步/延遲/漂移、正式RMS與分母仍未決，不產正式RMS/%MVC；不阻擋MR支線。
沿用既有分析環境與已安裝字型，不安裝更新、不執行歷史driver、不聯絡第三方。合成圖初版兩個工程失敗與最終成功版保留；真實數值/識別/例外/圖僅存研究root。
只commit本輪bytes、不push，原staged/unstaged保留；舊科學單元/證據未改未重跑產生器，來源、新舊seal、UTF-8、資料隔離、index與commit bytes另驗。重跑要新階段，先讀本節及本輪SPEC/VERIFY/研究REPORT。
