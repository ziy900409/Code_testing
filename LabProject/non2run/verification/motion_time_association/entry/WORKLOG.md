# 根入口與工程聚合工作紀錄（association_entry）

只記通用程式與純合成證據；真實資料、路徑、ID與數值不進本檔。每筆append，不回改前筆。

## 2026-12-10T10:04Z · RUNNING · 接手與事前規格

- 目的：前agent（Codex）token用罄，接手root CLI入口與工程聚合。只擁有run.py、engineering.py、兩個tests及entry/。
- 讀（read-only）：HANDOFF、README、SPEC（可執行合約）、analysis_config、DECISIONS、TASKS、EXECUTION_LOG seq1–5；io/sources/models/validate/report；robustness run/engineering/io及tests；reproduction_io；sources/inputs.py、validation/inputs.py與validator_checks.py；各單元mutation／engineering腳本與證據。
- 輸入SHA256：io 60a5c20d9ce5ffa06f3b661c27b3e5f307668bba38ff347a1b701a9ee8aa0348；sources a61d14930b01590bffab0c04a3b8b9a6087c28bc5dea28f9a3ec85879c17c137；models 01e3c57d342b555d2d2e09c833e6aa4e1ec4d0da90a9f3e70fdd8665bd83660d；validate 7eb8acfd02478384f3c9f1f864b3b56792246a35d6bcde974d94866026f2d402；report 6150f266e47242fd554b235699b4df954ea9a07149f2ef2e256f4d8c426829c8（association_reporting可能修改）；robustness_io 12bef06558596cdd62e4ca2e7cd958786dc7909e6e498cfcc7bddb42cf372fad；reproduction_io 8c7c7323bfd05746f12aee19be1f330ea3a9558faf8dc82247a0411e5deb7149；root SPEC 8b2966898ac75b8cd82fa485b4f1628c69463195f91449ee794cf732b349f05d；config 2454c1420f6dde12dcd7b7f1c208e2a868549109af774b8d86f5c779f994d011。
- 證據SHA綁定盤點：models verification_results.json hashes 6檔皆等於現檔；sources evidence_03 source_sha256等於現檔；validation三份mutation結果未記source SHA，只能核結構並fresh重跑M0。
- 合成原型（scratchpad，非repo）：`.venv-analysis/Scripts/python.exe <scratch>/entry/proto.py .`，sources單錄製fixture：source_preflight 0.46秒、162列；prepare_cohorts 6480格；fit_models 37.8秒（全NOT_ESTIMABLE、0 diagnostics）；summarize 6240列。
- 疑點（未改他人檔）：sources.fresh_pairing以`validate_recordings(pd.DataFrame(scores))`後`to_dict('records')`配對；pandas在混合數值／None欄位會把None轉NaN（已以`pd.DataFrame([dict(a=1.0),dict(a=None)])`確認得nan）。真實四任務資料中GridShot/SmallTrack無hittcount、或任一缺失Score，將使rows出現NaN。待多錄製fixture重現後記結果。
- 輸出：entry/SPEC.md（介面、已知答案R1–R10／E1–E5、突變計畫）。
- 下一步：寫entry/inputs.py多錄製合成DAG、run.py，再以e2e量測時間。

## 2026-12-10T10:25Z · PASS（單任務）／FAIL（混合endpoint，他單元） · 多錄製合成DAG與入口e2e

- 目的：以真CLI subprocess驗preflight→analyze→validate整鏈，量測時間，並重現NaN疑點。
- 新檔：entry/inputs.py（6人×4條件LargeFlick Vicon、1筆原不可估母錄製、synthetic_lf_3_B在T50 median=None且fraction=1、synthetic_lf_2_I的filter padlen_21為unsupported分支；選項gridshot加1筆Cortex GridShot（無hittcount欄）、missing_score空白1格Score）；tools/motion_time_association_run.py初版。
- 修正（本單元）：首輪preflight因data root resolve成長檔名、output仍為8.3短名而PATH_OUTSIDE_ROOT；改為output也resolve後重跑。
- 命令：`.venv-analysis/Scripts/python.exe <scratch>/entry/e2e.py . 0 0`（TemporaryDirectory；臨時工程fixture只在temp）。結果：preflight exit0 13.4秒；analyze exit0 156.5秒（rows4050、6480模型、ESTIMATED1377、baseline ESTIMATED51、diagnostics32907、sensitivity6240）；validate exit0 37.5秒，PASS_MOTION_TIME_ASSOCIATION_POSTSEAL，6486 checks、0 failures／0 errors；三archive共約246MB、4857檔；總212秒。
- 命令：`<scratch>/entry/e2e.py . 1 1`（混合任務＋缺Score）。結果：preflight exit2，failure.txt為`NONFINITE_OUTPUT_NOT_A_NULL_REASON`（io.jsonable拒NaN），INCOMPLETE保留。
- 定位（`<scratch>/entry/nanprobe.py`）：sources.py（SHA a61d1493…）第252行`validate_recordings(pd.DataFrame(scores))`後第257行`pair_staging_scores(sf.to_dict('records'),...)`，pandas把混合欄的None轉成float NaN；經第463行寫入rows。gridshot-only：pairs.score.hittcount、matched.hittcount各1、rows.hittcount 162；missing_score-only：同樣在Score；兩者皆有則兩欄。真實四任務必有SmallTrack/GridShot無hittcount，故真實preflight必然在此中止（即使跳過寫檔，models._number也會拒NaN）。
- 狀態：本單元入口PASS；混合endpoint為sources單元BLOCKING缺陷，本單元不修改sources.py，回報root。
- 下一步：寫engineering.py（smoke含單任務與混合endpoint兩情境，後者在修正前使工程維持非PASS）、tests、mutation。

## 2026-12-10T10:17Z · PASS（快速tests）／RUNNING（突變） · 入口、工程聚合與tests

- 更正：上一筆標題「10:25Z」為未查時鐘的估計值，誤植；實際寫於約10:12Z（本筆以`date -u`實測10:17Z）。原筆不回改。
- 新檔SHA256：run.py 8c96b819ff0be5bdaf9e7345e9da31f6ddc1fc527aaf5bd4a0fb6a1949fbc27f；engineering.py 83da81fa539e2f977de4a598ef092479ea73d1337d15058e381ffca6d0e70df1；test_run 904ebf96cc879916ecd7120e3f156ae25996727a2039318ad462427bdf359e0c；test_engineering 6efe5d1dcee50898fe9892a210883ba57c2cb480bd9a26375b4415a17558fa9b；entry/inputs.py 53dd83b9bffa15f21cd24054f52d682e4d15c1f0937298b4cdc5dd6e2f8ce77c；entry/mutation.py 0770983a1548d162e35312a0d7df8f985a158b436905344b29ab0a51e27422f0；entry/SPEC.md e07142641a5a90ad69d3e09ac864e91da2208ab9a203ada65f0975cd013c9524。report.py已被association_reporting改為cb2c4988e134fa35c0c25bfcf6a8f3e48409c7e4a8624eb8514d7020aaf7109d（介面未變；本單元未改）。
- 實作偏離／補充：(1) preflight在check_engineering前先`verify_archive(engineering)`：首輪R3顯示io.check_engineering對未seal archive先hash FINAL_HASHES而得FileNotFoundError（仍拒絕，但理由不明），加此行後failure.txt明確為INCOMPLETE_ARCHIVE。(2) engineering另跑validation/engineering.py到temp作fresh validator mutants（scratch實測43秒；M0 14 PASS、12/12 assertion kill、0 errors），使validation證據綁定現行validate.py SHA。(3) checked_run不把unittest摘要中的`expected failures=`算作assertion failure（R10文件化缺陷需要）。
- 命令：`PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -B -m unittest tests/test_motion_time_association_run.py -v`。首輪：9 ran、1 FAIL（R3，如上(1)）、1 skipped（R9 opt-in）、1 expected failure（R10）。修正後：10 ran、OK（skipped=1、expected failures=1），23.6秒。
- 命令：同上換`tests/test_motion_time_association_engineering.py -v`：12 ran、OK，3.1秒。
- 決策（待root確認）：R9完整e2e（約4分鐘）預設skip，設`MOTION_TIME_ASSOCIATION_E2E=1`才跑；engineering smoke必跑同一`synthetic_chain`。R10以expectedFailure記錄sources NaN缺陷；sources修正後會成為unexpected success使suite失敗，屆時須移除decorator。
- 下一步：`entry/mutation.py`產生evidence_01/RESULTS.json；跑全部association tests；scratchpad試跑engineering（非正式）。

## 2026-12-10T10:33Z · NEEDS_REVIEW（突變第1輪）＋PASS（全association tests）

- 命令：`.venv-analysis/Scripts/python.exe -B verification/motion_time_association/entry/mutation.py verification/motion_time_association/entry/evidence_01/RESULTS.json`（10:17:40Z–10:32:16Z）。每mutant寫入temp檔、以標準模組名載入新subprocess，跑test_run＋test_engineering快速tests；production檔未改，前後SHA相同。
- 結果：M0 22 tests、0 assertion／0 errors、exit0（expected failure 1＝R10、skipped 1＝R9）。18 mutants中17個assertion kill（errors皆0、exit1）。存活1：analyze_ignores_preflight_seal（把analyze開頭verify_archive(pre,seal)改成不驗seal）——R5仍得exit2＋SEAL_HASH_MISMATCH，因analyze結尾的第二次verify_archive(pre,seal)在擬合後拒絕；行為仍安全但R5沒有鑑別「先驗seal再計算」。M0含e2e（MOTION_TIME_ASSOCIATION_E2E=1，R9真CLI鏈）：22 tests、0/0、exit0。狀態NEEDS_REVIEW，保留為歷史。
- 命令：`PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -m unittest discover -s tests -p "test_motion_time_association_*.py"`（10:18:10Z–10:25:39Z，與突變並行）：114 tests、OK（skipped=1為R9；expected failures=2，其一R10，另一屬他單元tests）。
- 修正（本單元）：R5加斷言「拒絕時models.json不得存在、traceback來自preflight_input」；engineering.entry_evidence改為綁定最新evidence_NN輪（舊輪保留為歷史），新增E3測試及mutant entry_uses_first_round。23 entry tests OK（12.99秒）。
- 下一步：突變第2輪寫evidence_02/RESULTS.json。

## 2026-12-10T10:49Z · FAIL（突變第2輪，本單元操作失誤）

- 命令：同mutation.py，輸出evidence_02/RESULTS.json（10:33:10Z–10:48:13Z）。19 mutants（新增entry_uses_first_round）。
- 結果：狀態NEEDS_REVIEW。(1) 快速M0：23 tests、1 assertion failure（R6 analyze exit2）。原因：本單元在M0開始後約8秒（10:33:21Z）append了entry/SPEC.md的增補節；SPEC*.md屬io.source_manifest()，R6的check_engineering正確拒絕TESTED_SOURCE_CHANGED。屬本單元執行中改檔的操作失誤，非程式缺陷；M0含e2e（之後執行）23 tests、0/0、exit0。(2) analyze_ignores_preflight_seal：本輪assertion kill（R5新斷言有效）。(3) entry_uses_first_round：errors=1、assertions=0——E3測試以未攔截的ValueError失敗，依判準不算kill。(4) 其餘17個assertion kill、errors0。
- 修正：E3最新輪測試改為捕捉ValueError並self.fail（應被接受的行為被拒，屬斷言失敗而非crash）。
- 下一步：第3輪（evidence_03）執行期間不碰任何檔案。

## 2026-12-10T11:08Z（補記，寫於2026-12-10T13:12Z）· PASS（突變第3輪）／READY（工程試跑，非正式）

- 突變第3輪：mutation.py → evidence_03/RESULTS.json（10:49:07Z–11:02:21Z，執行期間未改任何檔）。M0 23 tests、0/0、exit0（expected failure1、skipped1）；19/19 assertion kill、mutants errors 0；M0含e2e 23 tests、0/0、exit0。狀態PASS。之後因下述engineering.py改動，此輪SHA已過期，僅為歷史。
- 工程試跑（非正式、只在scratchpad，不交root使用）：`.venv-analysis/Scripts/python.exe -B tools/motion_time_association_run.py engineering --output <scratch>/entry/engineering_trial_01`（11:02:32Z–11:08:27Z）。結果exit1、已seal、READY_FOR_SYNTHETIC_INTEGRATION；blockers=['SMOKE_MIXED_ENDPOINT_MISSINGNESS:preflight:ValueError: NONFINITE_OUTPUT_NOT_A_NULL_REASON']。fresh：models/sources/validation/io/report皆PASS_FRESH；fresh validator mutants對validate.py 7eb8acfd…為11/11 kill；evidence：models、sources、entry PASS_CURRENT_SOURCE_SHA；sources 51筆manifest。smoke：single_task_estimable四步皆通過（validate PASS）；mixed_endpoint_missingness在preflight exit2（即sources NaN缺陷）。

## 2026-12-10T13:12Z · RUNNING · 接coordinator回報後修正

- 來源：coordinator轉述association_reporting與association_io_records結果（兩者已完成、不再改檔）。report.py最終SHA cb2c4988e134fa35c0c25bfcf6a8f3e48409c7e4a8624eb8514d7020aaf7109d；io.py未改（60a5c20d…）。
- (1) reporting的全suite在R6得「2 != 0」。判讀：與本單元第2輪突變M0相同機制——R6的check_engineering比對setUpClass當下的source_manifest，若其間有人改到manifest內檔（.py或SPEC*.md；當時三個agent並行改檔），analyze正確以TESTED_SOURCE_CHANGED拒絕。本單元10:18–10:25Z的全suite（114 tests）R6通過。處置：不放寬gate；R4/R5/R6的assertEqual附上該stage failure.txt尾段，日後失敗可自明；並在無他人改檔時重跑全suite確認。
- (2) io_records指出validation/validator_mutation_round_02.json過期（其後validate.py、validator_checks.py、validation/engineering.py及測試皆變更，且無SHA／utc）。處置：engineering.unit_evidence不再以validation三份歷史檔作gate（狀態HISTORICAL_NOT_GATING、owner_action=WRITE_VALIDATOR_MUTATION_ROUND_03_WITH_SOURCE_SHA）；validation只由fresh checks／repo tests及fresh validator mutants把關。tests：E3改為「歷史檔改壞也不gate」及「fresh validator rows crash不算kill」兩項；刪除以validation歷史檔為對象的兩個survivor子案。SPEC.md第6節增補。
- (3) sources evidence_03與現行sources.py SHA相符（與本單元盤點一致）；evidence_02不符，本單元本就只綁evidence_03。
- 命令：entry兩個test檔25 tests OK（33.0秒，skipped1、expected failure1）。
- 進行中：全association suite（無並行改檔）→ 突變第4輪evidence_04（依序執行）。

## 2026-12-10T13:41Z · PASS（本單元）／BLOCKED（工程PASS待sources修正） · 收尾

- 全association suite（無並行改檔）：`PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -m unittest discover -s tests -p "test_motion_time_association_*.py"`（13:12:09Z–13:21:02Z）：117 tests、OK（skipped=1為R9 opt-in；expected failures=2：本單元R10 sources NaN，及io單元S2b SPEC*.md排除規則差異）。R6通過，佐證先前R6失敗為並行改檔所致。
- 突變第4輪：mutation.py → evidence_04/RESULTS.json（13:21:02Z–13:41:00Z）。M0 25 tests、0/0、exit0；19/19 assertion kill、mutants errors 0；M0含e2e 25 tests、0/0、exit0。狀態PASS；綁定SHA：run.py 8c96b819ff0be5bdaf9e7345e9da31f6ddc1fc527aaf5bd4a0fb6a1949fbc27f、engineering.py 1cf1d30c10dc5404388409b7bd774f7571b15fe888840705d7be59bbb249cf73、test_run 0912aa0b9f30c52a4727bb4b9228f06594f12b546b27267a9302c6e98d2e96f7、test_engineering ea8463eb8f4d66f84dd11cecdf99aff7e125ed1ee4c2b1135d2be56c8eb4b63b。evidence_01–03保留為歷史（01 NEEDS_REVIEW survivor、02 本單元並行改檔失誤、03 PASS但SHA已過期）。四份RESULTS均無job_ID或使用者路徑（scrub為<UNIT>/<TMP>/<HOME>）。
- 清理：移除tests匯入entry/inputs.py產生的entry/__pycache__。
- 工程狀態：目前可得最高為READY_FOR_SYNTHETIC_INTEGRATION，唯一blocker＝sources混合endpoint NaN（sources.py第252/257行）。sources修正後：R10會轉unexpected success，須移除其expectedFailure；entry檔若未改，evidence_04仍有效；root再跑正式engineering。
- 限制：工程PASS只代表入口接線與合成鏈；method PROVISIONAL、researcher judge=null、independent_measurement_validated=False不變。未執行真實資料、未產生正式工程archive、未改他單元檔、未commit。

## 2026-12-10T14:48Z · PASS · sources修正後最終整合

- 輸入（root已核）：sources.py 75101b104c80b8ab70e49369ed252a301115cf1d29fc858d8874b9b0fc6ca02a（fresh_pairing改以sf.index選原score dict，None→NaN消失）及其evidence_04（PASS、13/13、0 errors、另記test_sha256 ec3a10ab…）；validation validator_mutation_round_03.json（PASS、utc、12檔source_sha256：validate 7eb8acfd…、validator_checks 9948b584…、validation/engineering 3d50d5ed…、sources 75101b10…等，11/11 kill）。
- 變更：(1) R10移除expectedFailure，改為回歸測試並加斷言GridShot hittcount=None/NOT_AVAILABLE_COLUMN、空白Score=None/MISSING_OR_NONNUMERIC。(2) engineering新增sources_evidence（最新一輪PASS且source_sha256＝現檔、有test_sha256時亦須相符）與validation_evidence（最新帶SHA dict的round為gate，所有SHA、status、M0／kill與repo_tests errors皆核；round_01/02與spec／cohort_spec為HISTORICAL_NOT_GATING），fresh validator mutants照跑。(3) tests：E3改綁evidence_04與round_03，新增「validation逐檔SHA」「sources最新可用輪」兩測試，validation round_03的crash／repo error／status改壞皆拒。(4) mutation.py更新sources錨點並新增4個mutant（共23）。SPEC第7節增補。
- 最終SHA256：run.py 8c96b819ff0be5bdaf9e7345e9da31f6ddc1fc527aaf5bd4a0fb6a1949fbc27f；engineering.py 95d9788ef32f82d48abd2d17373ce85bfd6607614266e2e6c3587119ed597d6f；test_run 9ba40f4d99d9b552ea907d1d1db0b609e81e06b0d6c7c9728e11ea70cc5ec1b6；test_engineering 682d1809c64517d42a2ecaad6c449de94ec5378e53103113aa63a769ec4a548c；mutation.py 7266376696ee40aa4774c31cca2259dd6db08bad205e64c5353f65020d2cc987。
- 全suite（13:56:18Z–14:03:46Z）：120 tests OK（skipped=1為R9；expected failures=1為io S2b）。
- R9（MOTION_TIME_ASSOCIATION_E2E=1，14:03:46Z–14:08:01Z）：1 test OK，249秒。
- 突變第5輪 evidence_05（14:08:01Z–14:28:15Z）：PASS；M0 27 tests 0/0 exit0；23/23 assertion kill、mutants errors 0；M0含e2e 27 tests 0/0 exit0；綁定SHA與現檔相符；無job_ID或使用者路徑。
- 工程試跑（只在scratchpad engineering_trial_02，非正式；14:28:26Z–14:47:33Z）：exit0，PASS_MOTION_TIME_ASSOCIATION_ENGINEERING，blockers[]，seal fd68b2cf66d58a3ac5caad770d36c82df5ef090f82fae910a84a6b5afcf321f7，io.check_engineering接受。fresh models/sources/validation/io/report PASS；evidence models/sources(evidence_04)/validation(round_03)/entry(evidence_05)皆PASS_CURRENT_SOURCE_SHA；兩smoke情境皆四步通過，validate PASS（6486 checks、0 failures）。
- 下一步：root在無並行改檔下自行產生正式工程archive；本單元未產生、未commit。方法PROVISIONAL、judge=null不變。

## 2026-12-10T16:46Z · PASS · D016 BASELINE守門縮小（association_baseline_guard）

- 授權：DECISIONS D016、EXECUTION_LOG seq10。只排除5份導航文件，其餘1365檔照舊逐byte；BASELINE.json不改（5d60fd96…）。
- TDD：test新增BaselineGuardD016（5項，見SPEC §8），原E6合成BASELINE加入5項。紅燈：16:02:12兩test檔在舊程式下52 tests、19 failures、1 error；16:03:49以SHA驗證重建的舊engineering.py（95d9788e…）跑最終D016測試：E6新測試全為assertion failure、0 errors，E6-other綠（回歸防護）。
- 實作：`baseline_guard()`改用`io.BASELINE_UNGUARDED_NAVIGATION`；缺項→`BASELINE_EXCLUSION_NOT_IN_BASELINE`；回傳新增guarded_files、exclusion_decision='D016'、unguarded_navigation（5列path/present/unchanged_from_base/base_sha256/current_sha256）。
- validation round_04取代round_03（io.py改變）：EvidenceBinding改綁round_04、history含round_03。
- 突變第6輪 evidence_06（16:10:40Z–16:22:30Z）：NEEDS_REVIEW；27/28 kill。`evidence_rounds_oldest_first`有6 assertion但2 errors：round_04出現後oldest-first會選到過期round_03，而E3「應接受」的兩測試未攔截ValueError。屬測試缺口，非程式缺陷；保留不改。修正：test_E3_current_evidence_accepted_and_sha_bound與test_E3_stale_validation_history_never_gates改為捕捉ValueError並self.fail（scratch重驗：8 assertion、0 errors）。因改test，中止當時已開始的全suite（未完成，不作證據），依序重跑。
- 突變第7輪 evidence_07（16:23:35Z–16:35:20Z）：PASS；M0 32 tests 0/0 exit0（skipped1）；28/28 assertion kill、mutants errors 0；M0含e2e 32 tests 0/0 exit0。新增D016五個：baseline_navigation_always_unchanged(6)、baseline_navigation_report_dropped(7)、baseline_exclusion_dropped(6)、baseline_exclusion_widened_top_level_md(1)、baseline_exclusion_presence_unchecked(5)。RESULTS 3e3fd719…1177，無job_ID或使用者路徑。SPEC §8所寫「evidence_06」實際以evidence_07為現行。
- 綁定SHA：run.py 8c96b819ff0be5bdaf9e7345e9da31f6ddc1fc527aaf5bd4a0fb6a1949fbc27f；engineering.py c666a7883343d4f349cc734885d459b122a695b7bea789ae7ef337bcc9d144cd；test_run 9ba40f4d99d9b552ea907d1d1db0b609e81e06b0d6c7c9728e11ea70cc5ec1b6；test_engineering 80c7183a4a4d0e13844cbf353c867da998fe56007aa151522c71e597ad60b2a7；mutation.py b17e551667f2ddd4f7a0ea678142dfc1933158b3845e764bee482947bc7dd8e2。
- 全suite（16:35:20Z–16:38:34Z）：129 tests OK（skipped=1 R9；expected failures=1 io S2b）。
- 工程試跑（只在UNIT外session scratchpad engineering_trial_03，非正式；16:38:34Z–16:45:43Z）：exit0，PASS_MOTION_TIME_ASSOCIATION_ENGINEERING，blockers[]，seal 5e0d07bcc34c64b437478287b78d1007b12e5742a73ce977ba85acd3a4c5df10，io.check_engineering接受。baseline_guard：files 1370、guarded 1365、D016；README/PROGRESS/READINESS/NAVIGATION_HANDOFF unchanged_from_base=false，ARCHIVE_NAVIGATION=true。evidence：models、sources、validation(round_04)、entry(evidence_07)皆PASS_CURRENT_SOURCE_SHA；兩smoke情境PASS_SYNTHETIC_CHAIN。執行期間無TESTED_SOURCE_CHANGED／PRIOR_SOURCE_OR_EVIDENCE_CHANGED。
- 下一步：root在UNIT外產生正式工程archive，封存後再移入（D015）。方法PROVISIONAL、judge=null不變；未commit。

## 2026-12-11T08:30Z · BLOCKED · sources evidence_05重新釘選（validation證據過期，非本單元可修）

- 輸入：sources.py 1a410f104042afb46e1f04c02257cc032a9ccb941dd8864e7231c5ea8d72ffac（`_passed_checks`接受`errors: []`）及sources evidence_05（PASS、16 mutants）。
- 變更（只限tests/test_motion_time_association_engineering.py的EvidenceBinding）：setUp複製sources evidence (3, 4, 5)；current-evidence測試改期望evidence_05、mutants 16；survivor/crash測試改竄改evidence_05；「最新current PASS輪」測試以evidence_05造假evidence_06，NEEDS_REVIEW與錯SHA期望evidence_05、PASS+現SHA期望evidence_06。斷言數與強度不變；未改tools/*.py。
- test_engineering SHA256：80c7183a4a4d0e13844cbf353c867da998fe56007aa151522c71e597ad60b2a7 → ec13e4f47f553c0529ec8a5b04be596c4f2412e4c9a7d1fb916d1393fc59d2b2。
- 命令：`PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -B -m unittest tests.test_motion_time_association_engineering -v`（08:29:25Z–08:29:29Z）：22 tests、FAILED (failures=7)，7個全為`UNIT_SOURCE_CHANGED:validation:tools/motion_time_association_sources.py`（current-evidence、stale-history、latest-sources三子案、survivor/crash兩個validation子案）；sources相關斷言本身未再出現UNIT_SOURCE_CHANGED:sources。
- 原因：validation/validator_mutation_round_04.json的source_sha256含sources.py 75101b10…（舊檔），現檔為1a410f10…；其餘11檔SHA相符。engineering.validation_evidence正確拒絕。真實樹唯讀確認：unit_evidence()→ValueError UNIT_SOURCE_CHANGED:validation:tools/motion_time_association_sources.py；sources_evidence()→PASS_CURRENT_SOURCE_SHA、evidence_05、16 mutants；entry_evidence()→UNIT_SOURCE_CHANGED:entry:tests/test_motion_time_association_engineering.py（evidence_07綁舊test SHA，預期中，待新一輪）。
- 處置：不放寬gate、不改測試強度；未執行entry突變（M0必失敗，只會白耗evidence_08），evidence_08未建立，下一次嘗試仍用evidence_08；未跑全suite。evidence_01–07未動。
- 待辦（validation owner）：在sources.py 1a410f10…下產生validator_mutation_round_05.json（PASS、帶SHA）。之後本單元：EvidenceBinding改綁round_05（copy清單加round_05、current期望round_05、survivor/crash竄改round_05、history集合加round_04；bound_files/mutants依round_05實值），重跑engineering測試→entry突變evidence_08→全suite→唯讀確認。
- 限制：方法PROVISIONAL、judge=null不變；未commit、未改root檔或他單元檔。

## 2026-12-11T08:54Z · UNBLOCKED/continued · PASS（突變第8輪evidence_08）

- 解阻：root產生validation/validator_mutation_round_05.json（utc 2026-12-11T08:30:43Z、PASS、12檔source_sha256全與現檔相符、11 mutants；檔SHA256 0fe7c0548231fb19127f7467d4a4b49307a302d00d37b26324154bbd09b9c8bd）。真實樹validation_evidence：round_05、bound_files 12、mutants 11（實值讀自檔），history＝round_01–04＋spec／cohort_spec。
- 變更（只限EvidenceBinding）：setUp的validation來源改round_05、複製清單加round_05；current-evidence期望round_05、(bound_files, mutants)=(12, 11)、history集合加round_04；survivor/crash三個validation子案改竄改round_05。連同上節sources evidence_05重新釘選；斷言數與強度不變；未改tools/*.py、未改mutation.py。
- test_engineering SHA256：80c7183a4a4d0e13844cbf353c867da998fe56007aa151522c71e597ad60b2a7（evidence_07綁定）→ ec13e4f4…（上節中間態）→ 6e53f890e7478b67573be31f9a237a76771dad87a13343c5033bfcbfe106c262（最終）。
- engineering測試（08:31:45Z–08:31:49Z）：`PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -B -m unittest tests.test_motion_time_association_engineering -v`：22 tests OK。
- 突變第8輪（08:31:55Z–08:48:13Z，期間未改任何檔）：`.venv-analysis/Scripts/python.exe -B verification/motion_time_association/entry/mutation.py verification/motion_time_association/entry/evidence_08/RESULTS.json`，exit0。PASS；M0 32 tests、0 assertion／0 errors、exit0（skipped1＝R9）；28/28 assertion kill、mutants errors 0；M0含e2e 32 tests、0/0、exit0、skipped0。RESULTS SHA256：（新檔）→ 82e5d2a1f232cafa01b665169cdba8b63927823c56a3cc9d96cb794808316f7d。
- 綁定SHA（與現檔相符）：run.py 8c96b819ff0be5bdaf9e7345e9da31f6ddc1fc527aaf5bd4a0fb6a1949fbc27f；engineering.py c666a7883343d4f349cc734885d459b122a695b7bea789ae7ef337bcc9d144cd；test_run 9ba40f4d99d9b552ea907d1d1db0b609e81e06b0d6c7c9728e11ea70cc5ec1b6；test_engineering 6e53f890e7478b67573be31f9a237a76771dad87a13343c5033bfcbfe106c262。
- 全association suite（08:48:38Z–08:53:30Z）：`PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -m unittest discover -s tests -p "test_motion_time_association_*.py"`：Ran 130 tests、OK (skipped=1 R9, expected failures=1 io S2b)。log在session scratchpad（不入repo）。
- 真實樹唯讀確認：unit_evidence() models PASS_CURRENT_SOURCE_SHA（12）、sources PASS_CURRENT_SOURCE_SHA（evidence_05、16）、validation PASS_CURRENT_SOURCE_SHA（round_05、11）；entry_evidence() PASS_CURRENT_SOURCE_SHA、ready True、evidence_08、28。
- NEEDS_REVIEW（隱私）：evidence_08與evidence_07的mutant baseline_exclusion_dropped之log_tail含未scrub的Windows 8.3短檔名TEMP路徑（`C:\Users\<短使用者名>~1…\AppData\Local\Temp\association_engineering_baseline_…`）；mutation.py的scrub只換長路徑形式。先前「無使用者路徑」之記載對evidence_07不成立。未事後改證據；建議entry owner另行授權修scrub（含短路徑形式）後以evidence_09重產，commit前決定。
- 限制：方法PROVISIONAL、judge=null不變；未產生正式工程archive、未commit、未改root檔或他單元檔。

## 2026-12-11T09:27Z · PASS（突變第9輪evidence_09）· 隱私scrub修正（root授權）

- 授權：coordinator（root）核准修entry/mutation.py的scrub並重產；只改mutation.py、tests不動、未改tools/*.py或root檔。
- 缺陷：mutation.py原scrub只以字面字串替換TMP/UNIT/HOME/%TEMP%；本機%TEMP%為8.3短路徑形式，且traceback內的路徑為repr跳脫（反斜線加倍），故未被替換。
- 修正（mutation.py b17e5516…→d5ace40d4aba2faaf731e5f03bd25561649b36f7788c490378e74d6471cf8f1e）：path_forms()於執行時以GetShortPathNameW／GetLongPathNameW取得每個根（TMP、UNIT、tempfile.gettempdir()、%TEMP%、HOME）的長／短形式，每種再取原樣、repr加倍反斜線、正斜線三寫法；scrub依長度遞減、不分大小寫替換。新增自檢privacy_leaks()：寫檔前對最終RESULTS文字（casefold）檢查HOME／TEMP／本輪TMP各形式及使用者名（getpass、HOME末段長短名）；若有命中→不寫洩漏內容（log_tail改<REDACTED_PRIVACY_CHECK_FAILED>）、status改NEEDS_REVIEW、privacy_check=FAILED；redact後仍命中則中止不寫檔。程式內未硬編任何使用者名。合成驗證：8種長／短／跳脫／大寫路徑樣本皆scrub為<TMP>/<TEMP>/<HOME>/<UNIT>且自檢無命中；未scrub的短路徑與使用者名可被自檢抓到；對evidence_08的log_tail於記憶體中重新scrub後自檢無命中（evidence_08檔未改）。
- 突變第9輪（08:55:24Z–09:22:47Z，期間未改任何檔）：`.venv-analysis/Scripts/python.exe -B verification/motion_time_association/entry/mutation.py verification/motion_time_association/entry/evidence_09/RESULTS.json`，exit0。PASS、privacy_check PASS；M0 32 tests 0/0 exit0（skipped1＝R9）；28/28 assertion kill、mutants errors 0；M0含e2e 32 tests 0/0 exit0。RESULTS SHA256（新檔）f60edd3b2793e01beed36331bf08b649ee19be53574681c25ccda164c95dde23。綁定SHA與現檔相符：run.py 8c96b819…fbc27f、engineering.py c666a788…9d144cd、test_run 9ba40f4d…2e96f7、test_engineering 6e53f890e7478b67573be31f9a237a76771dad87a13343c5033bfcbfe106c262。baseline_exclusion_dropped的路徑現為<TEMP>。
- 隱私grep（不分大小寫，使用者名兩種寫法及Users後接反斜線或正斜線）：evidence_09整個目錄0命中。
- engineering測試（09:22:58Z–09:23:03Z）：22 tests OK。全association suite（09:23:07Z–09:26:41Z）：Ran 130 tests、OK (skipped=1 R9, expected failures=1 io S2b)，log在session scratchpad。
- 真實樹唯讀：unit_evidence() models（12）、sources（evidence_05、16）、validation（round_05、11）皆PASS_CURRENT_SOURCE_SHA；entry_evidence() PASS_CURRENT_SOURCE_SHA、ready True、綁evidence_09、28。
- 歷史標記：evidence_08＝NEEDS_REVIEW（privacy），測試結果本身PASS但log_tail含短路徑形式使用者名；保留不改，已由evidence_09取代。evidence_07同缺陷，且已於本機commit 6a8690b，由root向使用者回報。evidence_06亦有同型命中。
- 更正（新註記，不改舊文）：2026-12-10T13:41Z節「四份RESULTS均無job_ID或使用者路徑」及16:46Z節evidence_07「無job_ID或使用者路徑」之記載不成立——evidence_06／07／08的RESULTS各含使用者名短路徑；本日08:30Z節的路徑描述為佔位字串，不含真實使用者名。
- 他單元唯讀grep（未改任何檔，數字為含命中之檔數）：sources 63（evidence_01–05多個mutant .txt）、io 118（evidence_01–03 .txt）、reporting 16（evidence_01/logs）、models 2（mutation_results.json、mutation_round_01.json）、validation 0、engineering_01/02/03各2/3/3、entry 4（evidence_06/07/08 RESULTS＋本WORKLOG的佔位字串）。git已追蹤檔中含使用者名者193個。交root處理。
- 限制：方法PROVISIONAL、judge=null不變；未commit、未改root檔或他單元檔。

## 2026-12-11T11:32Z · PASS（突變第11輪evidence_11；第10輪evidence_10為NEEDS_REVIEW）· D018後重新釘選

- 背景：D018修訂covariance容差；validation單元產生round_06（PASS、12綁定檔、14 mutants、round_06.json SHA256 8e836e800b038ebadd0ba5bc2c08876822ee153b4ef8342b8bf70bba2fc08e7c；詳validation/WORKLOG.md 10:28 UTC節）。
- 變更（只限EvidenceBinding；tools/*.py與mutation.py未改）：setUp改讀round_06並複製round_06；current-evidence期望round_06、(bound_files, mutants)同時斷言＝常數(12, 14)且＝round_06檔實值；history集合加round_05；survivor/crash三個validation子案改竄改round_06。models期望mutants 12、sources evidence_05/16經真實樹確認仍成立，不變。斷言強度不減（validation計數由單一常數改為常數＋檔案雙重比對）。
- test_engineering SHA256：6e53f890e7478b67573be31f9a237a76771dad87a13343c5033bfcbfe106c262→8c6ab9ee972530b311caccab8733cd8f7a8158aa25d54367ea33db5938e30573。engineering測試：22 tests OK。
- 第10輪（10:29:50Z–10:57:07Z）：`.venv-analysis/Scripts/python.exe -B verification/motion_time_association/entry/mutation.py verification/motion_time_association/entry/evidence_10/RESULTS.json`，exit1、status NEEDS_REVIEW（privacy_check PASS、28/28 kill、mutant errors 0、M0含e2e 32/0/0）。原因：M0一項assertion失敗（test_R6_analyze_wiring_with_stub_models_and_report：`TESTED_SOURCE_CHANGED:verification/motion_time_association/validation/SPEC.md`）——本人於M0執行中追加validation/SPEC.md §8，而io.source_manifest雜湊所有SPEC*.md；屬執行中改檔的競態，非程式缺陷。evidence_10保留不改作歷史（RESULTS SHA256 ea31173095fc9890d3244624c0e282fd7f0510c174af6b8aa013c38476094398）。
- 第11輪（10:57:28Z–11:24:08Z，期間未改任何檔）：同命令輸出evidence_11/RESULTS.json，exit0。PASS、privacy_check PASS；M0 32 tests 0/0 exit0（skipped1＝R9）；28/28 assertion kill、mutants errors 0；M0含e2e 32 tests 0/0 exit0。RESULTS SHA256 319de8ec9678d1a362a155f8fec990a289540653c48ef81f5594faef0017b8e0。綁定SHA與現檔相符：run.py 8c96b819…fbc27f、engineering.py c666a788…9d144cd、test_run 9ba40f4d…c5ec1b6、test_engineering 8c6ab9ee…e30573。
- 全association suite（11:24:19Z–11:32:02Z）：`PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -m unittest discover -s tests -p "test_motion_time_association_*.py"`：Ran 138 tests、OK (skipped=1 R9, expected failures=1 io S2b)（130＋validation新增8）。log在session scratchpad，不入repo。
- 真實樹唯讀：unit_evidence() models PASS_CURRENT_SOURCE_SHA（12）、sources（evidence_05、16）、validation（round_06、bound 12、14）；entry_evidence() PASS_CURRENT_SOURCE_SHA、ready True、evidence_11、28。
- 隱私grep（不分大小寫，使用者名兩寫法、Users後接反斜線或正斜線）：evidence_10、evidence_11、round_06、本節皆0命中。
- 限制：方法PROVISIONAL、judge=null不變；未commit、未改root檔或他單元檔；正式engineering_05等後續由root執行。
