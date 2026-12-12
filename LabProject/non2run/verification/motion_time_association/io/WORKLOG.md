# IO子單元工作紀錄

擁有者：association_io_records（接手前一agent未完成工作）。範圍：新增`tests/test_motion_time_association_io.py`與本目錄`io/`；不改`tools/motion_time_association_io.py`、root SPEC/config、EXECUTION_LOG.jsonl、HANDOFF/TASKS/DECISIONS及其他子單元。只用純合成輸入，無真實資料、ID或數值；不安裝依賴、不commit/push。

| UTC | 目的 | 命令／行動 | 輸入版本 | 輸出 | 狀態 | 限制／下一步 |
|---|---|---|---|---|---|---|
| 2026-12-10 09:58–10:00 | 讀規則與待測模組 | 讀README/HANDOFF/TASKS/SPEC/DECISIONS/WORKLOG_ROOT、io.py、reproduction_io.py、motion_time_robustness_io.py、test_motion_time_robustness_io.py、sources/mutation.py、models/engineering.py；sha256sum | io.py 60a5c20d…0348；config 2454c142…d011（=FROZEN）；SPEC 8b296689…f05d | 無寫入 | PASS | 既有33個association tests全PASS（10.4s） |
| 2026-12-10 10:00 | 先寫已知答案 | 寫`io/SPEC.md`（C1–C7、J1–J2、A1–A7、S1–S3、N1–N2、R1、E1–E4） | 同上 | io/SPEC.md | PASS | 撰寫tests前固定；E4在寫tests前修正為「未seal時sha()先拋FileNotFoundError」 |
| 2026-12-10 10:01–10:03 | 實作tests | 寫`tests/test_motion_time_association_io.py`；`python -B -m unittest tests.test_motion_time_association_io -v` | io.py 60a5c20d… | 25 tests：24 ok＋1 expected failure | PASS | S2b以`expectedFailure`標示契約差異（見下「發現」） |
| 2026-12-10 10:03–10:04 | dry run（非證據） | `python -B io/mutation.py <scratchpad>/io_dryrun_01` | 同上 | 只在scratchpad | NEEDS_REVIEW：31/33 clean kill；`numpy_scalar_passthrough`(2 assertion＋5 errors)、`audit_hash_unsorted`(2＋3 errors) | errors來自tamper測試用io.audit寫numpy fixture，與該測試目的無關；不計kill |
| 2026-12-10 10:04–10:05 | 去除fixture耦合 | A2–A5改用測試獨立以定義hash寫的原生值journal；新增A0；A1首寫TypeError判為numpy契約失敗；SPEC加修訂註記 | 同上 | test 26 tests；SPEC修訂段 | PASS：26 tests，25 ok＋1 expected failure | 預期答案未改 |
| 2026-12-10 10:06:15–10:07:36 | 正式突變證據 | `.venv-analysis/Scripts/python.exe -B verification/motion_time_association/io/mutation.py verification/motion_time_association/io/evidence_01` | io.py source_sha256=60a5c20d9ce5ffa06f3b661c27b3e5f307668bba38ff347a1b701a9ee8aa0348；test_sha256=2563382402656dc180d2f77bbd3ebd81414817c4553d3aa412d1f21f18ea073d | `io/evidence_01/RESULTS.json`＋每突變log | PASS：M0 26 tests／0 assertion／0 errors／exit0（1 expected failure）；33/33突變assertion kill，0個帶errors，0存活 | scratch複本(tools＋本test＋HERE非evidence)；production未改；子程序已驗證載入的是scratch中的io.py |
| 2026-12-10 10:07–10:10 | 他單元現況重驗（唯讀） | sources/mutation.py與validation/engineering.py輸出到scratchpad，`-B`不寫pycache | 見sources/validation WORKLOG追記 | 只在scratchpad | PASS（兩者） | 詳見各自WORKLOG追記 |

## 突變一覽（evidence_01）

config：entry_exemption_removed、whole_input_exempted、policy_equality_skipped、promotion_guard_dropped、measurement_flag_unchecked、frozen_spec_sha_skipped；jsonable：nonfinite_allowed、ndarray_passthrough、numpy_scalar_passthrough、path_native_separator；audit：audit_digest_unchecked、audit_previous_unchecked、audit_seq_unchecked、audit_hash_unsorted、audit_previous_not_linked、private_id_guard_removed、private_id_guard_any_path、private_id_guard_after_write；manifest／sources：manifest_keeps_scratch_pipeline_py、manifest_keeps_evidence_py、manifest_drops_shared_dep、manifest_drops_baseline_json、check_sources_skips_baseline、check_sources_skips_tested；snapshot：unchanged_sha_only、unchanged_size_mtime_only；replay：replay_no_quote_escape、replay_output_into_out、replay_none_option_written；engineering：engineering_accepts_any_status、engineering_accepts_empty_sources、engineering_skips_source_check、engineering_skips_archive_verify。kill規則：assertion failures>0且errors=0且exit≠0。

## 發現（交root決定，本單元未改production）

1. **SPEC*.md排除規則與.py不一致**（S2b，expectedFailure）：`source_manifest()`對.py排除evidence_/pipeline_/scratch_段，但SPEC*.md只排除evidence_。Repro：合成樹中建`HERE/scratch_03/SPEC.md`與`HERE/pipeline_03/SPEC.md`，patch UNIT/HERE/CONFIG後呼叫`source_manifest()`，兩者都被列入。影響：暫存目錄的SPEC會被pin，事後刪除時check_sources失敗（fail-closed，非放行）。
2. **升級防線在真實凍結config上不可達**（C5/C6）：judgement/authorization也屬凍結政策，等值檢查先拋`EXPLORATORY_POLICY_CHANGED`，所以真實路徑永遠不會出`METHOD_PROMOTION_OR_UNAUTHORIZED_SCOPE`；仍會拒絕，只是代碼不同。C6以patch的合成凍結config證明第二道防線本身有效。
3. **check_engineering的seal是自證**：以archive自己的FINAL_HASHES.json計算expected seal，只驗內部一致；同時改run.json與FINAL_HASHES.json不會被此函式發現（需呼叫端提供外部固定seal）。未seal archive（無FINAL_HASHES.json）時拋FileNotFoundError而非ValueError代碼。
4. config缺`input`鍵時會拋KeyError而非ValueError（fail-closed）；未列為測試。

下一步：root決定第1–3項是否修正；若修改io.py，須重跑本test與`io/mutation.py`到新的`io/evidence_02`（不覆寫evidence_01）並比對source_sha256。

| UTC | 目的 | 命令／行動 | 輸入版本 | 輸出 | 狀態 | 限制／下一步 |
|---|---|---|---|---|---|---|
| 2026-12-10 10:15:49–10:23:08 | 全部association tests | `cd UNIT && PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -B -m unittest discover -s tests -p "test_motion_time_association_*.py"`（另一次10:15:59起之重跑結果相同） | io.py 60a5c20d…；含其他agent同時進行中的report/run tests | 只在session scratchpad log | PASS：102 tests，OK（skipped=1、expected failures=2；其中1個為本單元S2b） | 耗時約433s，主要來自其他單元新tests；第一次背景執行的輸出未被擷取，不作為證據 |
| 2026-12-10 10:24 | 收尾核對 | 確認HERE下無scratch_/pipeline_殘留；config/SPEC/io.py SHA未變；未寫EXECUTION_LOG | 同上 | 無 | PASS | 交root：發現1–3項決定 |

## 2026-12-10T15:59Z–16:46Z · PASS · D016 BASELINE守門縮小（association_baseline_guard）

| UTC | 目的 | 命令／行動 | 輸入版本 | 輸出 | 狀態 | 限制／下一步 |
|---|---|---|---|---|---|---|
| 15:59–16:02 | 讀規則 | HANDOFF、DECISIONS（D010/D015/D016）、TASKS、EXECUTION_LOG末3行（seq10 USER_DECISION_NARROW_BASELINE_GUARD）；確認BASELINE 1370檔中目前只有README/PROGRESS/READINESS/NAVIGATION_HANDOFF四份與base不同 | io.py 60a5c20d…0348；test 2563382…073d | 無寫入 | PASS | — |
| 16:02 | TDD先寫測試 | test新增常數NAVIGATION、OTHER_GUARDED；synthetic_tree的合成BASELINE加入5份導航文件、CORTEX_TIMING_DECISIONS.md、docs/README.md；新增S4–S7（io/SPEC.md §5） | 同上 | tests檔 | — | 不改預期舊答案 |
| 16:02:12 | 紅燈紀錄 | io＋engineering兩test檔（舊production） | io.py 60a5c20d…、engineering.py 95d9788e… | session scratchpad tdd_red.log | FAIL（預期）：52 tests、19 failures、1 error；新測試全紅，S6／E6-other（回歸防護）綠 | 之後S7改為「改BASELINE後重取manifest」（BASELINE.json本身在manifest內），故16:03:49再以SHA驗證重建的舊io.py/engineering.py（60a5c20d…／95d9788e…，皆相符）跑最終版D016測試：11 tests、20 subtest failures、0 errors，S7失敗原因為ACCEPTED_BUT_EXPECTED BASELINE_EXCLUSION_NOT_IN_BASELINE |
| 16:03 | 實作 | io.py新增常數`BASELINE_UNGUARDED_NAVIGATION`（5項，引D016）；check_sources先確認5項皆在BASELINE（否則`BASELINE_EXCLUSION_NOT_IN_BASELINE:<name>`），比對時略過這5項，回傳5列{path,present,unchanged_from_base} | — | io.py c671b4e36526cef65d0852254f9819fcf643c473619b7bde26a09dabac210d7e | PASS：io test 30 tests OK（expected failure 1＝S2b，D010不修） | BASELINE.json未改（5d60fd96…，與engineering_02記錄相同） |
| 16:05:34–16:07:07 | 突變第2輪 | `.venv-analysis/Scripts/python.exe -B verification/motion_time_association/io/mutation.py verification/motion_time_association/io/evidence_02`；mutation.py新增8個d016突變 | io.py c671b4e3…；test a03b281a…3556218 | io/evidence_02（RESULTS cdd21eb8…） | NEEDS_REVIEW：40/41 assertion kill；`d016_presence_unchecked`由本agent寫錯（刪整行致for迴圈無本體，IndentationError），不算kill | 本agent突變撰寫失誤，非程式缺陷；保留不改 |
| 16:07:23–16:09:00 | 突變第3輪 | 同上輸出`io/evidence_03`；該突變改為把raise換成pass | 同上；mutation.py d2e0d963…bd84a | io/evidence_03（RESULTS b313363b…a9ea6） | PASS：M0 30 tests、0 assertion、0 errors、exit0（expected failure 1）；41/41 assertion kill，0帶errors，0存活。D016八個：exclusion_dropped(6)、widened_top_level_md(1, CORTEX)、by_basename(1, docs/README.md)、constant_widened(3)、constant_narrowed(3)、presence_unchecked(5)、report_always_unchanged(5)、report_absent(1) | log含使用者temp路徑（與evidence_01相同慣例），無job_ID |
| 16:35:20–16:38:34 | 全association suite | `PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -B -m unittest discover -s tests -p "test_motion_time_association_*.py"` | 上列最終SHA | scratchpad full_suite.log | PASS：129 tests OK（skipped=1 R9；expected failures=1 io S2b） | 期間無他支線改到manifest內檔 |

D016後io證據以evidence_03為現行；evidence_01（舊SHA）與evidence_02（NEEDS_REVIEW）保留為歷史。真實樹check_sources接受，回報README/PROGRESS/READINESS/NAVIGATION_HANDOFF為unchanged_from_base=false、ARCHIVE_NAVIGATION為true。

## 2026-12-11T10:04Z–10:21Z · PASS（evidence_05）／evidence_04 NEEDS_REVIEW · D018 config SHA更新（association_d018_io_models）

範圍：只改`FROZEN_CONFIG_SHA256`常數＋本目錄mutation.py的log scrub；不改方法/模型/cohort邏輯；root SPEC/config由root先改（D018、EXECUTION_LOG seq17）。純合成，無真實資料或ID。

| UTC | 目的 | 命令／行動 | 輸入版本 | 輸出 | 狀態 | 限制／下一步 |
|---|---|---|---|---|---|---|
| 10:04 | 綁新凍結config | io.py `FROZEN_CONFIG_SHA256` 2454c142…d011→0e0247f0c22c8f4f69efe68c3006c53fd1c72c0681d21796cbb3158a72b36872（行尾註記D018）；`configuration()`載入真實config | config 0e0247f0…；SPEC d0ef59d0…bef06 | io.py c671b4e3…d7b7f→d56e04b28ef6e9bd20c8fffc0e823b7059ba5f5cefc072edf50c6ba2cb9c8c6a | PASS：無錯，engineering_tolerance含covariance_scale_rtol／covariance_rule | 突變anchor皆未受影響（`frozen_spec_sha_skipped`錨在`if sha(CONFIG)!=…`行，未改） |
| 10:04 | 掃其他硬編碼 | grep tools/tests/HERE/*.py（排除evidence_*、engineering_*）中舊config/SPEC SHA與舊容差 | — | 無需修改的範圍內檔案 | PASS | 範圍外、交下一agent：`validation/checks.py:68`與`validation/engineering.py:45`仍以covariance `rtol=1e-9, atol=1e-8`（後者為validate.py突變anchor） |
| 10:05 | io test | `PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -B -m unittest discover -s tests -p test_motion_time_association_io.py` | io.py d56e04b2…；test a03b281a…556218（未改） | — | PASS：30 tests OK（expected failure 1＝S2b） | models test 9 OK |
| 10:05 | log隱私scrub | mutation.py加入entry/mutation.py同法scrub（長＋8.3短＋跳脫形式；scratch/TMP/UNIT/TEMP/HOME）＋寫出前privacy check，失敗則該log改REDACTED且round NEEDS_REVIEW；RESULTS加`privacy_check` | mutation.py d2e0d963…bd84a→4f3aebe1…798c9c | — | — | — |
| 10:06:02–10:08:34 | 突變第4輪 | `.venv-analysis/Scripts/python.exe -B verification/motion_time_association/io/mutation.py verification/motion_time_association/io/evidence_04` | io.py d56e04b2…；test a03b281a…；mutation.py 4f3aebe1… | io/evidence_04（RESULTS db3e558708dbb702067a3a3928096bc3c022c76a79443de6e925b24fa86f7854） | **NEEDS_REVIEW**：計數上PASS（M0 30 tests/0 assertion/0 errors/exit0；41/41 assertion kill），但事後grep發現replay_none_option_written.txt、replay_no_quote_escape.txt兩行含unittest diff截斷（`[N chars]`）的8.3使用者路徑片段，完整形式比對與腳本內privacy check皆漏抓，RESULTS的privacy_check=PASS不正確 | 保留為歷史：只把這兩檔中的使用者路徑片段就地換成`<HOME>`（原SHA 4b2e39b1…61d0、e35e89ef…bc8e6記於`evidence_04/NEEDS_REVIEW.json`），RESULTS.json與其他檔byte未改 |
| 10:09 | 強化scrub | 加`USER_PREFIX`（磁碟:\\Users\\<段>通用替換，處理截斷）；privacy check加8.3 stem與任何`users\`/`users/`段 | mutation.py→42f3cfce4790038965291d8c317e7e55e838b39a6fcea9583219a3f1b08b2107 | — | PASS：對evidence_04所有log重跑scrub後0洩漏 | — |
| 10:09:50–10:12:18 | 突變第5輪 | 同上輸出`io/evidence_05` | io.py d56e04b2…；test a03b281a…；mutation.py 42f3cfce… | io/evidence_05（RESULTS 8dc66b58184086199ba906946dc2f70510e4ea4656263fa37dbde95e9dbc216a） | PASS：M0 30 tests、0 assertion、0 errors、exit0（expected failure 1）；41/41 assertion kill、0帶errors、0存活；privacy_check PASS | 不需改任何突變anchor |
| 10:12 | 隱私grep | 不分大小寫grep（使用者名稱、其8.3 stem、users\、users/） io/evidence_04、io/evidence_05 | — | — | PASS：0檔命中 | evidence_01–03仍含舊慣例的使用者temp路徑（歷史，未動） |
| 10:14:41–10:20:12 | 全association suite | `PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -B -m unittest discover -s tests -p "test_motion_time_association_*.py"`（log只在session scratchpad） | 上列最終SHA | — | 預期FAIL：130 tests、failures=7、skipped=1、expected failures=1、0 errors | 7個failure全在test_motion_time_association_engineering.EvidenceBinding（E3_current_evidence_accepted_and_sha_bound、E3_sources_latest_current_pass_round_binds×3 subtests、E3_stale_validation_history_never_gates、E3_survivor_or_crash_is_not_a_kill×2 subtests），唯一原因`UNIT_SOURCE_CHANGED:validation:tools/motion_time_association_io.py`（validation round_05綁舊io.py）；待下一agent重做validation round與entry證據 |

D018後io證據以evidence_05為現行；evidence_04為NEEDS_REVIEW歷史（隱私），evidence_01–03不變。
