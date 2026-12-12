# 模型子單元工作紀錄

## 2026-12-10 · 設計前檢視

- Parent授權範圍：新純計算模組、合成測試與本驗證子目錄；freeze之前僅設計與合成inputs。未執行真實關聯、未讀真實Score、未安裝或更新、未改舊code/spec/證據。
- 已讀：performance_four_tasks/SPEC.md與analysis_config.json、performance_motion.py、angle_emg_score.py、performance_motion/numerics_01/SPEC.md、motion_time_structure.py、motion_time_robustness/summaries/SPEC.md及summaries.py；確認兩個候選指標沿全域mask、無移動median=None。
- 發現：舊fit_association的metric參數可通用，但家族8/12硬編；舊finite_rows會轉numeric string；舊diagnostic可供partial-r但本身未輸出r。新包裝必須明確處理這三點。
- 新介面／schema與可鑑別checks提案見SPEC_PROPOSAL.md；已向parent回報家族與型別風險；等上層freeze及獨立reference/checks。
- 基線commit與兩個kernel SHA記於提案；此時尚無production、tests或計算結果，不能宣稱工程PASS。
- 新增inputs.py僅含人工公式合成錄製：四任務／六T、跨T缺median、端點各自缺失、缺B、少於六人與filter軸資料。預期值不放inputs；接口暫定且尚未作production關聯計算。

## 2026-12-10T08:42:06.7642630Z · frozen primitive implementation
- Input: root SPEC/config freeze; primitive acceptance validation/checks.py (9 known-answer cases). Production module and own synthetic tests added; old kernels untouched.
- Command: .venv-analysis/Scripts/python.exe validation/checks.py motion_time_association_models with PYTHONPATH=tools. Result: 9 PASS, assertion_failures=[], errors=[], exit=0.
- Command: .venv-analysis/Scripts/python.exe -m unittest discover -s tests -p test_motion_time_association_models.py -v. Result: 6 tests PASS, exit=0; existing kernel pandas FutureWarning retained (no calculation failure).
- Limit: prepare_cohorts not implemented until independent expanded scratch gate; no real-data fit executed. Next: primitive M0/mutants, trace/impact, then cohorts when authorized.

## 2026-12-10T08:50:29.0351451Z · cohort gate and complete module
- Input: root SPEC/config and independent cohort scratch gate received from association_verify (reference not delivered). Added prepare_cohorts, fit_models, summarize_sensitivity with fixed6480 slots and exact cohort audit; no alternative real models.
- Command: PYTHONPATH=tools;validation .venv-analysis python -c check_numerics(fit_model),check_cohorts(prepare_cohorts). Result: numeric9 and cohort9 PASS, exit0.
- Command: unittest discover test_motion_time_association_models.py -v. Result: own9 PASS; internal numeric dtype conversion after strict validation eliminates legacy pandas downcast warnings; old kernel untouched.
- Command: models/engineering.py. First complete round M0 PASS; 11 mutants assertion-killed; common_only_first_scenario caused downstream ValueError (errors1, exit1), NOT counted kill. Preserved mutation_round_01.json. Added a pre-fit hand-enumerated common-ID assertion in the same repo test, without changing production; full M0+12 rerun active.
- Commands: trace.py run target fit_model on trace_inputs.py; trace.py render selected locals; models/impact.py. Results: 4 trace cases, synthetic impact JSON generated, no real observations.
- Root confirmed summary schema remains scenario-vs-axis-baseline at sameT; full6T table handled by root report, no new model branch. Next: final M0/mutants report, generated VERIFY and frozen hashes.

## 2026-12-10T08:51:37.0072771Z · final production mutation acceptance
- Command: .venv-analysis/Scripts/python.exe models/engineering.py (complete rerun after stronger pre-fit IDs assertion). Result: M0 both columns exit0/errors0; 12/12 mutants killed by assertions with errors0, mutant exits1 in killing column. No crash counted kill. Full generated stdout/stderr in mutation_results.json; first rejected run retained separately.
- Command: Get-FileHash runtime module and two old helpers. Frozen runtime SHA256 01e3c57d342b555d2d2e09c833e6aa4e1ec4d0da90a9f3e70fdd8665bd83660d; old helpers match initial recorded SHA values.
- Command: models/write_verify.py --trace-tool <installed sci-code-verify scripts/trace.py>. Purpose: execute known checks/repo tests and embed generated trace/mutation/hash evidence; currently running. No production/source changes after freeze.

## 2026-12-10T08:51:47.9435315Z · handoff ready
- write_verify.py completed exit0/statusPASS: numeric9, cohort9, repo9tests, production M0+12mutants12/12 assertion kills/errors0; VERIFY.md and verification_results.json generated from executed evidence.
- Final runtime SHA unchanged01e3c57d342b555d2d2e09c833e6aa4e1ec4d0da90a9f3e70fdd8665bd83660d; config matches root frozen2454c1420f6dde12dcd7b7f1c208e2a868549109af774b8d86f5c779f994d011.
- Method remainsPROVISIONAL, judge=null; no true-data fits or source modifications performed. Parent may start its authorized preflight/frozen research stage and independent validator. Remaining limitation: this unit has synthetic engineering evidence, not independent speed/event truth or research method approval.

## 2026-12-11T10:12Z–10:21Z · PASS · D018重產驗證證據（association_d018_io_models）
- 原因：D018事後修訂covariance容差；root改SPEC.md（8b296689…f05d→d0ef59d0e5ddaa5d490ac8a2dbf2632fb460f13fecf86692588fb6b3beabef06）與analysis_config.json（2454c142…d011→0e0247f0c22c8f4f69efe68c3006c53fd1c72c0681d21796cbb3158a72b36872）；verification_results.json `hashes`綁這兩檔故過期。models.py、performance_motion.py、angle_emg_score.py、models test皆未改（01e3c57d…、939ea457…、e794ae5b…、3574262f…）。
- 歷史保存（新目錄models/history/）：`verification_results_before_D018.json`（a59c501f…e3d28b577，原樣）、`VERIFY_before_D018.md`（2bf2fe14…d09b9c8bd，原樣）、`mutation_results_before_D018.json`：原檔02bf2a4a2aa4a2562603ba3fe097ecd8cc69963445fa6cd007b43a145c2eba70含使用者temp路徑，複本只把路徑換成`<TEMP>`等標籤（ae92b06d605adac343f9bfa3070808ddf9dc26aaed73e69d031918369511059d），逐字原檔在commit 6a8690b。
- 腳本：engineering.py（21ee278e…→542319e0e15c92c896e5d386571cb92ca45e978ea1c8d7299cbd91d3d8cd79b4）加入與entry/io相同的path scrub（長＋8.3＋跳脫＋截斷`磁碟:\Users\<段>`）與寫出前privacy check；write_verify.py（d299dfac…→22f676fe839889dccb1c5620097efe06803a9e1983fa82f035627a4706f6e537）對repo_tests輸出scrub並在寫verification_results/VERIFY前privacy check。突變定義與判準未改。
- 10:13:11–10:14:15Z `.venv-analysis/Scripts/python.exe -B verification/motion_time_association/models/engineering.py`：exit0；M0兩欄exit0/errors0；12/12突變assertion kill、0 errors（各列數字與D018前相同）。mutation_results.json 02bf2a4a…→9a415eb160355b7c2d02d8695eae9c0b5814fa284acf5eadde24a46a140fe43f。
- 10:14:19–10:14:25Z `.venv-analysis/Scripts/python.exe -B verification/motion_time_association/models/write_verify.py --trace-tool <sci-code-verify skill scripts/trace.py>`：exit0，status PASS，numeric9、cohort9、repo 9 tests OK，controlled_mutants=12=total。verification_results.json a59c501f…→644482511bb74a2e9221edd55dda03ef39575e8579082e694e96ff1f03f4969c；VERIFY.md→80b204b8147593ed3435fca01eddb2a90a414e29cbd428c907f718312de85a70（只差測試耗時與SPEC/config兩個hash）。
- 核對：hashes六檔全與現檔相符；engineering `_rows_pass`=12等於controlled_mutants；隱私grep（使用者名稱、其8.3 stem、users\、users/，不分大小寫）於verification_results.json、mutation_results.json、VERIFY.md、history/ 0命中。
- unit_evidence（唯讀）：models部分PASS_CURRENT_SOURCE_SHA、mutants12；整體呼叫因`UNIT_SOURCE_CHANGED:validation:tools/motion_time_association_io.py`拋出（validation round_05綁舊io.py，下一agent處理）；sources PASS_CURRENT_SOURCE_SHA、16。
- 限制：方法仍PROVISIONAL、judge=null；validation/checks.py:68之covariance容差仍是舊固定atol=1e-8（只用於合成oracle比對，M0通過），是否同步D018規則交validation擁有者決定。
