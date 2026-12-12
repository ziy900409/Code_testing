# 獨立驗收工作紀錄

| 步驟／目的 | 命令／來源 | 輸出 | 狀態 | 下一步 |
|---|---|---|---|---|
| 讀方法與舊契約 | Get-Content sci-code-verify/SKILL.md、performance_four_tasks/SPEC.md、analysis_config.json、performance_motion.py、angle_emg_score.py、numerics_01/SPEC.md | 設計沿人內FE、CR1、t(G−1)、G≥6、固定容差；方法PROVISIONAL | PASS | 固定新adapter／cohort介面 |
| 檢索根目錄 | Test-Path .codegraph；rg --files | 根無.codegraph；初次四任務路徑省略LabProject/non2run而不存在，隨後定位成功 | RESOLVED | 不讀不存在路徑 |
| 純synthetic判準 | inputs.py、checks.py、SPEC.md | 手算斜率／partial r、條件混雜、獨立statsmodels完整covariance與退化閘門 | PREPARED | scratch M0與mutants |
| scratch M0／mutants首輪 | .venv-analysis/Scripts/python.exe <scratch>/mutations.py validation/checks.py validation/spec_mutation_results.json | 9個程序均ModuleNotFoundError；PYTHONPATH未傳入下一個shell | ENVIRONMENT_ERROR，0 kill | 設PYTHONPATH後重跑全部 |
| scratch M0／mutants有效輪 | 同上，顯式PYTHONPATH指向scratch | M0：9 PASS／0 assertions／0 errors／exit0；8合理突變：各1 assertion／0 errors／exit1；見spec_mutation_results.json | PASS，8/8 assertion kill | production後同錯誤類型重驗；增加cohort/source判準 |
| 介面風險交接 | validation/checks.py與models/SPEC_PROPOSAL.md比較 | 建議加fit_model primitive或薄adapter；COMMON_6T名稱待root固定 | PENDING_CONTRACT | 固定cohort及effect-only接口 |
| 2026-12-10 08:53 UTC；凍結契約 | root SPEC/config SHA2454c1420f6dde12dcd7b7f1c208e2a868549109af774b8d86f5c779f994d011 | 公開fit_model與prepare_cohorts契約固定，partial_r容差1e−9 | FIXED_BEFORE_REAL_FIT | 擴已知集合判準 |
| 2026-12-10 08:53 UTC；集合／來源scratch鑑別 | <scratch>/cohort_mutations.py；validation/cohort_checks.py、inputs.py | M0 13 PASS；5集合＋3來源fault全部assertion kill，0 errors；cohort_spec_mutation_results.json | PASS；只分享inputs/checks，不分享reference | 通知model/source可production |
| 2026-12-10 08:53 UTC；production獨立判準 | .venv-analysis/Scripts/python.exe validation/checks.py motion_time_association_models | 9數值判準PASS；未讀真實模型 | PASS | 接獨立postseal驗收 |
| 2026-12-10 08:53 UTC；測試runner | python -m pytest tests/test_motion_time_association_validation.py | ModuleNotFoundError: pytest；沒有安裝依賴 | ENVIRONMENT_ERROR，未算科學失敗 | 改既有unittest |
| 2026-12-10 08:53 UTC；獨立production驗收tests | python -m unittest discover -s tests -p test_motion_time_association_validation.py -v | 初6測試PASS；新增IO時7PASS/1assertion：只看newmanifest漏BASELINE已保護依賴 | INTERPRETATION_FALSE_RED | 納入newmanifest OR BASELINE保護並實跑check_sources |
| 2026-12-10 08:53 UTC；IO修正檢核 | 同unittest命令 | 8/8 PASS；方法提升拒絕、audit tamper拒絕、local依賴完整保護 | PASS | 加validator壞report判準及repo mutation欄 |
| 2026-12-10 08:53 UTC；validator首輪鑑別 | python validation/engineering.py validation/validator_mutation_round_01.json | M0 11PASS；8/8fault assertion kill/errors0；本輪只有core checks，repo_tests標註尚未執行獨立程序 | PASS_CORE_ONLY | 第2輪加入實際repo unittest獨立欄 |

## 追記（retrospective，由接手agent association_io_records於2026-12-10 10:16 UTC依檔案證據整理，非當時即時紀錄）

上表止於validator首輪；本段不改寫上方任何行，只依現存檔案補記。兩輪validator JSON都**沒有utc欄、也沒有source_sha256**，以下時間為檔案mtime（UTC），版本對應只能由mtime推斷，不能視為hash證明。全部證據為純合成。

| UTC（來源） | 檔案證據 | 內容摘要 | 狀態 | SHA／覆蓋判斷 |
|---|---|---|---|---|
| 08:50:55（mtime） | validation/io_checks.py | 凍結gate／方法／judge／measurement升級拒絕、audit tamper拒絕、全部transitive local依賴已pin（由test_io_boundary_chain_and_dependencies呼叫） | 存在 | 現行SHA256=ba0defe6d6b7b9ed331b211ed9db838c8e43889b45623e90dc12664e6bfd3ae6（本身未被任何evidence記錄） |
| 08:52:33（mtime） | validation/validator_mutation_round_01.json | M0 11 core checks PASS；8/8突變assertion kill，0 errors；repo_tests欄只是字串標籤、未實際執行（即上表PASS_CORE_ONLY） | PASS_CORE_ONLY | 未記SHA |
| 08:53:51（mtime） | validation/validator_mutation_round_02.json | M0 11 core checks＋repo unittest 9 tests／0 assertion／0 errors／exit0；8/8突變core assertion kill、0 errors，repo tests各1–2 assertion／0 errors／exit1。`formula_cache_as_score`與`GridShot_uses_capture`的assertion訊息為空字串（bare assert），可追溯性較弱 | PASS（以檔內數字） | **未記SHA；且現行validate.py mtime 08:55:01、validator_checks.py 08:56:00、engineering.py 08:56:01、test 08:56:02皆晚於round 02，現行engineering.py有11個突變（新增skip_sensitivity_delta、skip_report_total、skip_report_links）、repo test現為10個 → round 02不覆蓋現行程式（STALE）** |
| 08:54:18（mtime） | validation/SPEC.md | §6只泛述「validator突變與壞report均保留assertions/errors/exit」；**未提及round 01/02或其檔名**，也未記round 2加入repo unittest欄 | 記錄缺口 | — |
| 2026-12-10T10:08–10:10（本次） | 接手唯讀重驗：`.venv-analysis/Scripts/python.exe -B verification/motion_time_association/validation/engineering.py <scratchpad>/validation_recheck.json` | M0 14 core checks PASS＋repo 10 tests／0／0／exit0；11/11突變core assertion kill、0 errors，各突變repo tests 1–2 assertion／0 errors／exit1 | PASS（現行程式） | 現行validate.py SHA256=7eb8acfd02478384f3c9f1f864b3b56792246a35d6bcde974d94866026f2d402；validator_checks.py=7c32d38ba889cdb64a5d4432ce4a76f4a6397e4812d9ba53ba95fa14a7f68a68；engineering.py=189847c0b88e773206971f3e0895229db8792b1996fd3ce0fc726484616c63fe；test=e37090c9f44efc8a49f5b36a857fc3ff20fed5bf1abbcc83b63630b42545a54f。輸出只在session scratchpad，未寫入本目錄；`-B`未產生pycache |

下一步（交validation owner或root）：若需正式證據，另存新檔`validator_mutation_round_03.json`（不覆寫01/02），並在結果內加入utc、validate.py／test／engineering.py SHA；SPEC.md補列各輪檔名與範圍；bare assert改為帶代碼訊息。

## 2026-12-10 13:46 UTC · validator突變round_03（SHA綁定；接手agent association_verify）

| 項目 | 內容 |
|---|---|
| 狀態 | PASS（synthetic only） |
| 目的 | round_02過期且無utc/SHA；產生綁定現行程式SHA的round_03作現行證據，round_01/02保留為歷史 |
| 程式變更 | (1) engineering.py：執行前後計算BOUND_FILES SHA256；新增`--evidence PATH`寫出{utc,status,data,python,source_sha256,source_sha256_after,summary,results}；位置參數仍寫原row list（entry工具`fresh_validator_mutations`以`rows[0]['mutant']`、`rows[1:]`解析，不可改格式）；exit 0改為status==PASS（原core準則外再要求repo M0全過、repo欄0 error、執行中SHA不變）。kill定義不變：crash/error不算kill，core與repo分欄。(2) validator_checks.py：四個bare assert補代碼訊息（`VALIDATOR_FORMULA_CACHE_USED_AS_SCORE`、`VALIDATOR_GRIDSHOT_RECAPTURE_NOT_PAIRED_BY_STAGING`、`VALIDATOR_ACCEPTED_DUPLICATE_SCORE_KEY`、`VALIDATOR_REJECTED_CORRECT_NORMALIZATION`）；條件不變，未放寬 |
| 試跑 | `.venv-analysis/Scripts/python.exe -B verification/motion_time_association/validation/engineering.py <scratchpad>/rows_trial.json --evidence <scratchpad>/round_trial.json` → PASS，exit0，47.8s；assertion訊息無空字串；rows list經entry `_rows_pass`回11（相容） |
| 正式命令 | `.venv-analysis/Scripts/python.exe -B verification/motion_time_association/validation/engineering.py <scratchpad>/rows_round_03.json --evidence verification/motion_time_association/validation/validator_mutation_round_03.json`（cwd=UNIT）→ exit0，utc 2026-12-10T13:45:55+00:00，Python 3.12.10 |
| 結果·core欄 | M0：14 PASS／0 assertion／0 error／exit0；11/11突變assertion kill，0 error（beta、covariance、membership、STRESS_INFERENCE、formula cache、GridShot、value、pointer、SENSITIVITY_DELTA、REPORT_COUNT、REPORT_LINK，訊息皆非空） |
| 結果·repo欄 | M0：unittest 10 tests／0／0／exit0；11/11突變以assertion失敗（formula_cache、GridShot各2，其餘各1），0 error |
| SHA256（執行前＝執行後） | validate.py 7eb8acfd02478384f3c9f1f864b3b56792246a35d6bcde974d94866026f2d402；reproduction_io.py 8c7c7323bfd05746f12aee19be1f330ea3a9558faf8dc82247a0411e5deb7149；validator_checks.py 9948b5848cf333b15c6f44c2b2bbdc58e872eb3368f605a639108347821aad11；io_checks.py ba0defe6d6b7b9ed331b211ed9db838c8e43889b45623e90dc12664e6bfd3ae6；inputs.py 78230cf1dbec82eeead12be0a8f329955afed62e8c48e3f2a775cb7012de4853；checks.py 5ca068d215941dc457358065b084a158921a560a169836e9a7c55f1555850c30；cohort_checks.py 2714bb472a78fd698fe0b9352fb4e39834eed4ada79adc16e0a3c6be8ee0547e；engineering.py 3d50d5ed0890acd41fc50fac942078d07719cc58ef70531c5667953546059ac2；test_motion_time_association_validation.py e37090c9f44efc8a49f5b36a857fc3ff20fed5bf1abbcc83b63630b42545a54f；models.py 01e3c57d342b555d2d2e09c833e6aa4e1ec4d0da90a9f3e70fdd8665bd83660d；sources.py 75101b104c80b8ab70e49369ed252a301115cf1d29fc858d8874b9b0fc6ca02a；io.py 60a5c20d9ce5ffa06f3b661c27b3e5f307668bba38ff347a1b701a9ee8aa0348；round_03.json本身 801f97044e9f9f6bc3f330993f8cf83e4654041a6c16e9dd10409ba9b574e649 |
| 旁證 | `python -B -m unittest discover -s tests -p test_motion_time_association_validation.py` → 10 OK。`…-p test_motion_time_association_engineering.py` → 15 tests中2 fail＋2 error，全為`UNIT_SOURCE_CHANGED:sources`（association_sources並行修改sources.py：本輪開始前a61d1493…，round_03時75101b10…；sources/evidence_03尚未更新），與validation或本次變更無關 |
| 限制 | 只驗validator能否以assertion拒絕這11類已知錯誤，非完備；全合成，未讀實資料、未解析C3D；方法項仍PROVISIONAL、status.judge=null。sources.py仍在並行修改中，round_03只對上列sources SHA有效，sources再變更即需重跑（repo欄normalization測試與check_validator都import sources） |
| 下一步 | association_sources定稿後以同一正式命令另寫round_04（不覆寫round_03），比對SHA；entry工具若要以檔案證據gate validation，可改讀round_03的source_sha256（屬entry owner，不在本單元修改） |

## 2026-12-10 16:04 UTC · validator突變round_04（D016後io.py變更；association_baseline_guard）

| 項目 | 內容 |
|---|---|
| 狀態 | PASS（synthetic only） |
| 原因 | D016修改tools/motion_time_association_io.py（60a5c20d…→c671b4e36526cef65d0852254f9819fcf643c473619b7bde26a09dabac210d7e），round_03綁定的io.py SHA失效；validation單元其他檔未改 |
| 命令 | cwd=UNIT：`.venv-analysis/Scripts/python.exe -B verification/motion_time_association/validation/engineering.py <scratchpad>/rows_round_04.json --evidence verification/motion_time_association/validation/validator_mutation_round_04.json` → exit0，utc 2026-12-10T16:04:02+00:00，約22秒 |
| 結果 | core：M0 14 PASS／0／0；11/11 assertion kill、0 error。repo：M0 10 tests／0／0／exit0；11/11以assertion失敗、0 error。執行前後SHA相同 |
| SHA | 與round_03相比只有io.py不同；round_04.json本身 b378a12085a5120b364edfe4ca04aa7e7b79c8e8b2ab5383f83d7e976016e3cb |
| 選取 | engineering.validation_evidence()自動取round_04為gate，round_03列入historical_not_gating（已實測；工程試跑evidence.json亦指向round_04） |
| 限制 | 僅驗validator拒絕11類已知錯誤；方法PROVISIONAL、judge=null不變；round_03保留不改 |

## 2026-12-11 08:30 UTC · validator突變round_05（sources.py `_passed_checks` 接受 `errors: []` 後；root執行）

| 項目 | 內容 |
|---|---|
| 原因 | 真實preflight_01以`UPSTREAM_CHECKS_NOT_PASS`失敗（EXECUTION_LOG seq12）；sources.py修正後SHA 75101b10…→1a410f104042afb46e1f04c02257cc032a9ccb941dd8864e7231c5ea8d72ffac，round_04不再覆蓋現檔 |
| 命令 | cwd=UNIT：`.venv-analysis/Scripts/python.exe -B verification/motion_time_association/validation/engineering.py <scratchpad>/rows_round_05.json --evidence verification/motion_time_association/validation/validator_mutation_round_05.json` → exit0，utc 2026-12-11T08:30:43+00:00 |
| 結果 | PASS；11 mutants，core與repo皆M0 clean、11/11 assertion kill、0 errors；sources_unchanged_during_run=true |
| SHA | 與round_04相比只有tools/motion_time_association_sources.py不同；round_05.json本身 0fe7c0548231fb19127f7467d4a4b49307a302d00d37b26324154bbd09b9c8bd |
| 歷史 | round_01–04保留不改；round_04轉為historical_not_gating |
| 限制 | 純合成；未讀真實資料 |

## 2026-12-11 10:28 UTC · validator突變round_06（D018 covariance修訂；validation＋entry owner）

| 項目 | 內容 |
|---|---|
| 狀態 | PASS（synthetic only） |
| 原因 | D018（使用者授權之事後修訂）：compare_model的covariance比較由固定`assert_allclose(rtol=1e-9, atol=1e-8)`改為逐元素\|A_ij−B_ij\|≤1e−9·\|B_ij\|＋max(1e−8, 1e−9·max\|B\|)，B＝獨立oracle。另io.py已由他agent改為d56e04b2…，round_05不再覆蓋現檔 |
| 實作 | validate.py新增`assert_covariance_close`：形狀須完全相同、A/B任一NaN/inf即拒、違反時以AssertionError報最大\|A−B\|/bound比值、位置、超限元素數與max\|B\|。三常數硬編為`COVARIANCE_RTOL, COVARIANCE_ATOL, COVARIANCE_SCALE_RTOL = 1e-9, 1e-8, 1e-9`（註明D018；compare_model無config參數，不改其簽名），repo測試另斷言與analysis_config.json engineering_tolerance三值相等。compare_model其餘比較（beta、partial_r、係數、SE、p、Bonferroni p、CI、同時CI rtol=atol=1e−9；ID／計數精確）及validator其他部分未改 |
| RED | 新增repo測試：(a)大尺度近0元素雜訊0.3應接受、(a')最大元素差1.5需entry＋scale兩項、(f)小尺度5e−9在1e−8 floor內應接受、(b)單元素+1e−7·max\|B\|拒、(c)max\|B\|＝0.5加2e−8拒、(d)NaN/inf拒、(e)形狀不符拒、常數＝config。修正前：Ran 17、FAILED (failures=2)：(a)與(a')皆為AssertionError，traceback指向validate.py第318行舊`assert_allclose(... rtol=1e-9, atol=1e-8)`（"Mismatched elements: 90 / 100, Max absolute difference: 0.3"），原因正確；其餘新增反例舊規則亦拒、floor案舊規則亦接受 |
| GREEN | 修正後：Ran 18 tests OK |
| 核心欄 | validator_checks.check_validator新增3項（經compare_model）：accept_covariance_D018_scale_and_entry_terms、accept_covariance_D018_floor、reject_covariance_D018_excess_floor_nonfinite_shape；check數11→14（repo測試同步改14） |
| 突變 | engineering.py：skip_covariance_comparison錨點改為新呼叫行；錨點套用由`assert old in code`收緊為`code.count(old)==1`（既有10錨點皆恰1次，已確認）；新增covariance_old_fixed_atol（還原固定atol）、covariance_drop_floor、covariance_drop_entry_term。「max改取A」變體未納入：A≈B時近乎等價，無有意義已知答案能殺，屬等價突變 |
| 隱私 | engineering.py自round_06起對assertion／error文字做路徑scrub（TMP、UNIT、TEMP、HOME長／短／跳脫形式，同entry/mutation.py），寫檔前自檢使用者名／HOME／TEMP形式；命中則redact並status=NEEDS_REVIEW_PRIVACY，仍命中則中止；evidence新增`privacy_check`欄。位置參數rows list格式不變 |
| checks.py | 未改（5ca068d2…）。理由：check_numerics驗production fit_model對獨立statsmodels，屬models單元的FRESH checks（models/engineering.py亦複製執行），非validator（validate.py）容差合約；舊規則嚴格強於D018（舊bound≤新bound），合成資料下仍通過，保留不放寬即不影響models證據一致性。交root決定是否另行對齊 |
| 試跑 | `…engineering.py <scratchpad>/rows_trial_d018.json --evidence <scratchpad>/round_trial_d018.json` → PASS、14/14、privacy PASS；並以暫存副本逐一確認：old_fixed_atol由(a)、(a')與check數測試殺；drop_floor由floor案殺；drop_entry_term由(a')殺，皆0 error |
| 正式命令 | cwd=UNIT：`.venv-analysis/Scripts/python.exe -B verification/motion_time_association/validation/engineering.py <scratchpad>/rows_round_06.json --evidence verification/motion_time_association/validation/validator_mutation_round_06.json` → exit0，utc 2026-12-11T10:28:17+00:00，約60秒 |
| 結果 | PASS、privacy_check PASS；core：M0 17 PASS／0／0；14/14 assertion kill、0 error。repo：M0 18 tests／0／0／exit0；14/14以assertion失敗、0 error；empty_assertion_messages＝[]；執行前後SHA相同 |
| SHA（前→後） | validate.py 7eb8acfd…→e62fe3a47ad0c1f1f32ece08a4d0eb814cc15f358812f436f8eac38255b66e37；validator_checks.py 9948b584…→a6dddfc121641cf6e0157de886a40e19dc467bd5b5b293a89359418e9d6bf7fb；engineering.py 3d50d5ed…→3e9efb1d12ea34c63ebb8e34765f0657a705f164b34a755a5f4d98611ca0ea9d；test_validation e37090c9…→f696f40409f1e4b7c33bb5add2e4aadd718c9bc947ad962476c25602225a6396；io.py（他agent）c671b4e3…→d56e04b28ef6e9bd20c8fffc0e823b7059ba5f5cefc072edf50c6ba2cb9c8c6a；其餘綁定檔不變（checks.py 5ca068d2…、sources.py 1a410f10…、models.py 01e3c57d…）。round_06.json本身8e836e800b038ebadd0ba5bc2c08876822ee153b4ef8342b8bf70bba2fc08e7c |
| 選取 | 真實樹unit_evidence()：validation PASS_CURRENT_SOURCE_SHA、round_06、bound_files 12、mutants 14；round_01–05＋spec／cohort_spec列historical_not_gating |
| 其他 | validation/SPEC.md §8追加一列D018已知答案（append only） |
| 限制 | 僅驗validator以assertion拒絕／接受這些合成covariance案；未讀真實資料；方法PROVISIONAL、judge=null不變；round_01–05保留不改 |
