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
