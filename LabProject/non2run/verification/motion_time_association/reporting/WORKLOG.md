# 呈現子單元工作紀錄

## 2026-12-10 · 設計freeze

- Input: root固定模型SPEC/config與新報告授權；原model/runtime/tests/spec/evidence全部保持不動。
- Read-only commands: Get-Content scientific-visualization/markdown-mermaid-writing skills；Get-Content舊robustness_report.py供輸出契約參考，不執行歷史driver。
- 新reporting/SPEC.md先固定baseline六圖、stress九圖、資料綁定、facts schema與synthetic驗收；PROVISIONAL/judge=null，沒有realfit或外部Score讀取。
- Next: implement單一reportmodule，純合成smoke在TemporaryDirectory產圖並驗links、nonblank及facts；向獨立validator提供schema。

## 2026-12-10T10:02:23Z · RUNNING · 接手（association_reporting）與純合成smoke
- 目的：前agent（Codex）token用罄；接手report module驗收。只擁有tests/test_motion_time_association_report.py、tools/motion_time_association_report.py（僅修真bug）及本目錄；不動io/sources/models/validate、root SPEC/config、EXECUTION_LOG及其他單元。
- 輸入SHA256：report.py 6150f266e47242fd554b235699b4df954ea9a07149f2ef2e256f4d8c426829c8；models.py 01e3c57d342b555d2d2e09c833e6aa4e1ec4d0da90a9f3e70fdd8665bd83660d；validate.py 7eb8acfd02478384f3c9f1f864b3b56792246a35d6bcde974d94866026f2d402；analysis_config.json 2454c1420f6dde12dcd7b7f1c208e2a868549109af774b8d86f5c779f994d011；root SPEC.md 8b2966898ac75b8cd82fa485b4f1628c69463195f91449ee794cf732b349f05d；reporting/SPEC.md 96c3d5a39062ac7679f143704c89630c2ee2f752327e1e772f0a2ec33c62edef。環境matplotlib3.10.8、Pillow13.0.0、numpy1.26.4、pandas2.3.3；pytest未安裝，改unittest。
- 命令（scratchpad，非repo）：.venv-analysis/Scripts/python.exe <scratch>/smoke.py：validation/inputs.cohort_case()→prepare_cohorts→fit_models→summarize_sensitivity→build_report(TemporaryDirectory)。結果：6480模型全NOT_ESTIMABLE（R1=INSUFFICIENT_PEOPLE_OR_CONDITIONS），15圖產出、exit0；fit約38秒、report約15秒。
- 命令：<scratch>/est.py：7人×4條件×2capture、僅LargeFlick之純公式合成列（filter cutoff_20兩人median=None、一筆baseline T50 median=None），完整producer鏈fit約67秒；LargeFlick有ESTIMATED與NOT_ESTIMABLE混合，其餘三任務空槽NOT_ESTIMABLE。
- 目視結果（FAIL，呈現層）：baseline與stress圖的兩行suptitle壓到第一列panel標題；2列baseline圖（hittcount）下方n/G表被裁切且與原因圖例重疊；stress最後一列notes與footnote重疊。原因：subplots_adjust用相對比例，未隨圖高換算絕對英吋。
- 下一步：寫unittest（含攔截savefig的資料綁定與文字重疊檢查）先重現，再最小修正版面；不改簽名、檔名或facts schema。

## 2026-12-10T10:20:00Z · FAIL→PASS · unittest驗收撰寫、重現與report.py版面修正
- 目的：依reporting/SPEC.md「驗收」建立純合成acceptance，並以測試先重現目視所見版面缺陷再修。
- 新增 tests/test_motion_time_association_report.py（33 tests）：兩組producer鏈fixture（all_nonestimable=validation/inputs.cohort_case；estimable=測試內公式7人LargeFlick列）；以替換Figure.savefig在存檔當下擷取Matplotlib artists（series y、vlines區段、n/G表格文字、panel標題、文字框）做資料綁定與文字重疊／裁切檢查。另有5個guard tests（缺格、重複、不可估beta/r=0、家族95、缺models.csv）。MTA_REPORT_TEST_CACHE僅供mutation runner重用producer pickle；一般執行一律重算。
- 新增 reporting/checks.py：手寫6480模型dict（非models模組產生），已知答案K0–K9：beta系列10..60與−1..−6、非對稱同時CI(−1.5,+2.5)須原樣繪出（抓「自行對稱重算CI」）、partial_r無區間、n/G與R碼、None為缺口非0、rule_grid T1 AVAILABLE 16設定中14可估之min=−0.25／median=0.175／max=0.5、baseline r=0.25、同ID設定8、facts手算計數、15圖facet數、presentation_oracle。
- 命令（PYTHONPATH="tools;verification/motion_time_association/validation"，MTA_REPORT_TEST_CACHE=<scratch>/cache）：python -m unittest tests.test_motion_time_association_report。
  - 第1次（report.py 6150f266…）：33 tests，failures=11、errors=1。errors為測試bug（ESTIMATED模型無reason鍵，測試改model.get）；1 failure為我對fixture假設錯（T50缺median使該錄製在COMMON各T都被排除，T50時COMMON=AVAILABLE；改在T1驗AVAILABLE−COMMON={synthetic_0_B_1}）；10 failures為hittcount圖（2列baseline、4列stress）suptitle壓panel標題、n/G表裁切、footnote重疊。
  - 加入同axes xlabel／tick對表格／notes重疊檢查後第2次：failures=30，全部15圖×2 fixtures皆xlabel壓n/G表（baseline）或最後列notes壓xlabel（stress）；其餘測試PASS。
- report.py修正（僅版面，簽名／檔名／facts schema不變）：(1) n/G表bbox由[0,−.43,1,.27]下移至[0,−.52,1,.27]，避開x軸標籤；(2) baseline與stress以圖高換算絕對英吋邊界：suptitle y=1−0.12/H、top=1−1.05/H、baseline bottom=1.85/H、stress bottom=1.0/H、footnote y=0.15/H；(3) stress notes由axes比例−0.28改為annotate於x軸下方32pt（va=top），不隨panel高度漂移。理由：原相對比例在列數少的圖使文字重疊／裁切，屬呈現錯誤，非數值變更。
- 修正後第3次：Ran 33 tests，OK（約100秒，含cache）。checks.py：10/10 PASS、exit0。目視確認baseline_hittcount_beta與stress_filter_hittcount版面無重疊。
- report.py SHA256：6150f266e47242fd554b235699b4df954ea9a07149f2ef2e256f4d8c426829c8 → cb2c4988e134fa35c0c25bfcf6a8f3e48409c7e4a8624eb8514d7020aaf7109d。
- 限制：重疊檢查以Matplotlib window extent近似（Agg、預設DPI），不檢圖例與資料點互相遮蔽；圖為呈現層工程驗收，不升級方法judge。
- 下一步：M0＋16 scratch mutants（reporting/mutation.py → evidence_01/RESULTS.json）；無cache全新unittest重跑；全association測試。

## 2026-12-10T10:30:00Z · PASS · 無cache全新unittest與M0＋16 scratch mutants
- 輸入SHA256：report.py cb2c4988e134fa35c0c25bfcf6a8f3e48409c7e4a8624eb8514d7020aaf7109d（最終）；tests/test_motion_time_association_report.py 262122bbe54849ea21ad51c7f37dcafa93a2ffbfba0bc9e59c20d45ef5229c15；reporting/checks.py c842e3e50fae8065f65fc8ccee506bd7242c8cd09b5071590fb374a964ac8d5c；config／models.py同首筆。
- 命令（未設MTA_REPORT_TEST_CACHE，10:18:28–10:25:08Z）：PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -m unittest discover -s tests -p "test_motion_time_association_report.py" -v。結果：Ran 33 tests in 394.6s，OK，exit0。
- 命令（10:18:27–10:29:47Z）：.venv-analysis/Scripts/python.exe verification/motion_time_association/reporting/mutation.py verification/motion_time_association/reporting/evidence_01。做法：每個mutant複製tools/、該測試、validation/inputs.py、analysis_config.json、checks.py到TemporaryDirectory，只改scratch report.py；production檔未動。M0先生成producer pickle，mutants以6 workers平行唯讀重用。兩欄獨立：unittest與checks.py；欄內assertion_failures>0且errors==0才算kill，crash／exit碼不算。
- 結果：status PASS；M0 unittest 33/0 failures/0 errors/exit0、checks 10/10 exit0。16/16 mutants被unittest欄assertion kill（errors皆0）：ci_95_instead_of_simultaneous、none_effect_plotted_as_zero、partial_r_gets_interval、common_available_swapped、stress_none_counted_as_zero_r、stress_range_uses_beta、stress_wrong_rule_grid_baseline、facts_count_only_estimated、report_facts_diverges、n_and_G_swapped_in_table、nonestimable_effect_guard_removed、links_not_filtered_to_existing、stress_source_table_misnamed、last_threshold_dropped、count_table_layout_regression、reason_codes_omitted_from_cells。
- checks.py欄誠實紀錄：facts_count_only_estimated（K7 KeyError，errors1）與last_threshold_dropped（K4 KeyError，errors1）在checks欄有error，該欄不計kill（unittest欄已以assertion kill）；nonestimable_effect_guard_removed與count_table_layout_regression在checks欄存活（手算checks不含guard與版面檢查，屬設計範圍外）。
- 輸出：evidence_01/RESULTS.json（source_sha256=cb2c4988…，與最終production一致）與logs/<mutant>.txt，共約0.8MB。未存合成圖樣本（15圖PNG+SVG約4.5MB，超過約2MB上限；可由tests／checks.py重生）。
- 限制：mutants為人工挑選的合理錯誤，不代表全部錯誤空間；圖形與facts為呈現層工程驗收，方法仍PROVISIONAL、judge=null；無真實資料。
- 下一步：全association測試discover（含並行agent新檔）。

## 2026-12-10T10:33:40Z · PASS（本單元）／他單元1 failure · 全association測試與交接
- 命令（10:30:00–10:33:19Z，無cache）：cd UNIT && PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -m unittest discover -s tests -p "test_motion_time_association_*.py"。當時可見7檔：engineering、io、models、report、run、sources、validation（engineering/io/run為並行agent新檔）。
- 結果：Ran 114 tests，FAILED (failures=1, skipped=1, expected failures=2)，exit1。唯一failure為並行association_entry之tests/test_motion_time_association_run.py::EntryWiring.test_R6_analyze_wiring_with_stub_models_and_report（CLI analyze回2≠0）；該測試以mock替換build_report，不呼叫本模組，判定與report.py無關，由entry agent處理。本單元33 tests全PASS。
- 介面備註給entry：tools/motion_time_association_run.py第83行呼叫build_report(out, fitted['models'], fitted['diagnostics'], prepared, sensitivity, manifest, c)符合凍結簽名；build_report要求呼叫前out內已有models.csv與sensitivity.csv（否則MISSING_REPORT_SOURCE_TABLE），且models須為完整6480固定格。
- 最終SHA256：report.py cb2c4988e134fa35c0c25bfcf6a8f3e48409c7e4a8624eb8514d7020aaf7109d（=evidence_01/RESULTS.json source_sha256）；config與root SPEC未變（2454c142…、8b296689…）。
- 本單元檔案：tests/test_motion_time_association_report.py、reporting/checks.py、reporting/mutation.py、reporting/evidence_01/（RESULTS.json＋logs）、本WORKLOG；report.py僅版面修正。未動其他模組、root檔或他單元目錄；無真實資料、無commit/push、無安裝。
- 限制：呈現層工程驗收；方法PROVISIONAL、researcher judge=null、最終保留判定留白。build_report未使用manifest參數（SPEC未要求輸出），保持原狀。
- Next：root於private研究階段以真實sealed輸出呼叫；如再改report.py須重跑mutation.py產新evidence並更新SHA。
