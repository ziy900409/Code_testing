# 根入口與工程聚合 · 事前規格（association_entry）

2026-12-10T10:04Z；擁有者association_entry。只新增`tools/motion_time_association_run.py`、`tools/motion_time_association_engineering.py`、`tests/test_motion_time_association_run.py`、`tests/test_motion_time_association_engineering.py`及本目錄。root SPEC/config、io/sources/models/validate/report、EXECUTION_LOG與他單元目錄不改。本檔先於production；後續偏離只能append到WORKLOG，不回改下列已知答案。

工程PASS只代表入口接線、封存與合成鏈可重現；method PROVISIONAL、researcher judge=null、independent_measurement_validated=False不因此改變。真實資料、真實ID與數值只由root在研究根新6.Reproducibility階段執行。

## 1. CLI介面

`python -B tools/motion_time_association_run.py <mode> --data-root R --config C --output O [options]`，與`motion_time_association_io.replay()`產生的RUN.ps1一致。每次先`io.configuration(C)`（凍結SPEC/config hash及探索界線）；除engineering外，O須在`R/6.Reproducibility`下且尚不存在（`archive_dir`）。例外時寫`failure.txt`、保留`INCOMPLETE`、印`INCOMPLETE_SEE_NEW_STAGE`並回2；成功則`io.finish`（analysis_config.json、archive內EXECUTION_LOG.jsonl、code凍結、RUN.ps1、run.json、FINAL_HASHES）。

| mode | 必要選項 | 新archive固定檔 | 成功狀態 | exit |
|---|---|---|---|---|
| engineering | （無data root） | units.json、evidence.json、smoke.json、version.json、RUN.ps1、run.json、FINAL_HASHES.json | PASS_MOTION_TIME_ASSOCIATION_ENGINEERING；任一工程閘未完成則READY_FOR_SYNTHETIC_INTEGRATION | PASS 0；非PASS 1 |
| preflight | --engineering（已seal且io.check_engineering通過） | engineering/（凍結副本）、source_manifest.json、recordings.json/.csv、rows.json/.csv、references.json | PASS_MOTION_TIME_ASSOCIATION_PREFLIGHT | 0；例外2 |
| analyze | --preflight、--preflight-seal | rows.json、cohorts.json、cohort_audit.json、models.json/.csv、diagnostics.json、sensitivity.json/.csv、references.json，及build_report衍生檔 | MOTION_TIME_ASSOCIATION_ANALYSIS_COMPLETE | 0；例外2 |
| validate | --report、--report-seal | checks.json（由validate模組） | PASS_／FAIL_MOTION_TIME_ASSOCIATION_POSTSEAL | PASS 0；FAIL仍seal但回1；例外2 |

- preflight：`source_manifest.json`=source_preflight回傳去掉rows與recordings後的完整dict（含references、score_cells、staging_cells、identity_mapping、pairing_jobs、inputs_before、inputs_after、coverage等，即validate讀的鍵）；`recordings.json`=補capture_trial後母集合；`rows.json`=normalize後長表；`references.json`=manifest references。run.json含engineering原路徑、凍結路徑、run/seal SHA、coverage及界線欄。
- analyze：先verify preflight seal＋狀態＋`analysis_config.json`與本次c相等，再以`io.check_engineering(preflight/engineering)`確認現行程式仍等於工程manifest，`sources.verify_unchanged`重驗輸入bytes與全部seal；`prepare_cohorts→fit_models→summarize_sensitivity`；models/sensitivity先寫json+csv，再`build_report(out,models,diagnostics,cohorts,sensitivity,manifest,c)`；結束再驗一次輸入與preflight seal。`references.json`第一列為唯一`role=preflight`（path、seal_sha256），其後是manifest references。
- validate：`motion_time_association_validate.validate(root,out,args,c)`，不自行判讀或改寫其checks。
- delivery mode本輪不提供：root SPEC只列交付內容，未固定delivery stage契約或validator；由analyze報告＋validate封存構成，待root決定。

所有run.json界線欄：method_status=PROVISIONAL、researcher_status_judge=None、retention_final_judgement=None、independent_measurement_validated=False、independent_reference_status=NOT_ESTABLISHED、score_gate=USER_AUTHORIZED_EXPLORATORY_ONLY。

封存體積決策（待root確認）：cohorts.json每cell保留key、mother/pre_model/recording/excluded/subject IDs與n_rows，不重複存rows（可由rows.json依job×axis×scenario×T精確重建，validate亦自rows.json獨立重建）；diagnostics只寫JSON（validate所需），不另寫CSV。

## 2. 工程聚合介面

`engineering(output)->int`；`checked_run(command,cwd,env)`→{tests,assertion_failures,errors,exit_code,log}，解析unittest摘要或checks JSON；`acceptable(result,mutant)`：M0需tests>0、errors0、assertions0、exit0；mutant需tests>0、errors0、assertions>0、exit1。crash／import錯誤永不算kill。

1. `io.source_manifest()`前後各一次，必須相同（執行中來源不得變）；`io.check_sources`與BASELINE 1370檔guard。
2. 各單元fresh重跑（subprocess，PYTHONPATH=tools;validation）：models repo tests＋`validation/checks.py motion_time_association_models`；sources repo tests＋`sources/checks.py`；validation repo tests；存在時io與report repo tests。工程自身與run e2e tests不在此重跑（避免遞迴；e2e由smoke涵蓋）。
3. 既有證據：models `verification_results.json` hashes須等於現檔、`mutation_results.json` M0乾淨且12 mutants皆assertion kill；sources `evidence_03/RESULTS.json` source_sha256等於現檔；validation三份mutation結果沒有記source SHA→只核結構（M0乾淨、mutants全kill、errors0），標`NO_SOURCE_SHA_RECORDED_FRESH_M0_ONLY`；entry `evidence_01/RESULTS.json`的run/engineering SHA須等於現檔。
4. 合成smoke：TemporaryDirectory中以`entry/inputs.py`建立完整sealed合成DAG（6人×4條件LargeFlick Vicon＋一筆原不可估母錄製、一筆T50 median=None、一個filter unsupported分支），臨時工程fixture只供本smoke（`synthetic_fixture_for_smoke_only=True`，永不寫出temp），以真CLI subprocess跑preflight→analyze→validate，皆exit0、validate為PASS；另以錯seal的analyze確認exit2＋failure.txt。
5. 全部通過才PASS，run.json含非空sources；否則READY_FOR_SYNTHETIC_INTEGRATION並在blockers列出原因，不偽造PASS。

## 3. 已知答案（tests）

| ID | 測試 | 已知答案 |
|---|---|---|
| R1 | CLI缺必要選項 | preflight缺--engineering、analyze缺seal、validate缺report、非engineering缺--data-root：SystemExit 2 |
| R2 | output不在6.Reproducibility | 拒絕（PRIVATE_OUTPUT_OUTSIDE_REPRODUCIBILITY），不建立目錄 |
| R3 | engineering archive非PASS／未seal | preflight回2，新archive留INCOMPLETE與failure.txt含ENGINEERING_NOT_ACCEPTED／INCOMPLETE_ARCHIVE |
| R4 | preflight合成M0（sources單錄製fixture） | 回0；seal可驗；source_manifest含validate所需6鍵；rows 162列＝1錄製×162設定；recordings capture_trial=2；run界線欄固定 |
| R5 | analyze錯preflight seal | 回2＋failure.txt含SEAL_HASH_MISMATCH |
| R6 | analyze接線（快速stub模型與報告） | references恰一preflight且path/seal相符；models/sensitivity json+csv在build_report前存在；cohorts無rows欄；狀態與界線欄固定 |
| R7 | preflight archive config不同 | analyze回2（PREFLIGHT_CONFIG_OR_STATUS_CONFLICT） |
| R8 | validate FAIL | 仍seal、run.json為FAIL、exit1 |
| R9 | 完整e2e（entry/inputs多錄製） | preflight/analyze/validate皆0；6480模型；LargeFlick Score baseline AVAILABLE有ESTIMATED；validate PASS且0 failures；RUN.ps1指向凍結code |
| R10 | 混合任務endpoint缺值（GridShot無hittcount） | 預期失敗記錄：已知sources pandas NaN問題（見WORKLOG）；修正後應轉為unexpected success提示 |
| E1 | checked_run解析 | unittest OK→tests N/0/0/exit0；FAILED(failures=1)→assertion1；import錯→errors≥1；checks JSON行→依list長度 |
| E2 | acceptable | M0與mutant判準如上；errors>0或tests=0永不接受 |
| E3 | 證據SHA綁定 | 篡改sources RESULTS source_sha256或models hashes→UNIT_SOURCE_CHANGED；mutant未kill→UNIT_EVIDENCE_NOT_PASS |
| E4 | 工程狀態 | 任一閘未完成→READY_FOR_SYNTHETIC_INTEGRATION＋blockers，回1；全過→PASS且sources非空，seal可驗 |
| E5 | 來源中途改變 | manifest前後不同→ENGINEERING_SOURCES_CHANGED_DURING_RUN，不PASS |

## 4. 突變鑑別（scratch副本，不改production）

`entry/mutation.py`把UNIT必要檔複製到temp，逐一替換run.py／engineering.py唯一錨點，跑本單元快速tests（不含R9 e2e；M0另跑全部）。分assertion failures／errors／exit；只有errors=0、assertions>0、exit1才是kill。預定突變：略過engineering gate、analyze不驗preflight seal、references漏preflight、analysis提升method狀態、例外不寫failure、validate FAIL回0、cohorts存rows、acceptable把crash當kill、證據不比SHA、smoke失敗仍PASS。結果存`evidence_01/RESULTS.json`。

## 5. 增補（2026-12-10，第1輪突變後；前文不改）

- 突變結果按輪次存`entry/evidence_NN/RESULTS.json`；engineering只以最新一輪綁定現行run/engineering/tests SHA，舊輪保留為歷史紀錄。
- R5追加已知答案：錯seal時須在任何計算前拒絕（新archive無models.json，traceback出自preflight_input）。analyze結尾的第二次seal驗證只是縱深防護，不代替前置閘。

## 6. 增補（2026-12-10，接io_records回報；前文不改）

- validation單元的既有mutation結果（validator_mutation_round_02、spec／cohort_spec_mutation_results）未記source SHA或utc，且round_02後validate.py、validator_checks、validation/engineering.py與測試皆已變更：只記為HISTORICAL_NOT_GATING，不作現行validate.py的證據。validation只由fresh checks／repo tests及fresh validator mutants（validation/engineering.py寫到temp）把關；建議owner另寫帶SHA的round_03。
- 新已知答案：E3歷史validation檔即使被改壞也不影響gate；fresh validator rows中errors>0的mutant、未kill的mutant或不乾淨M0皆UNIT_EVIDENCE_NOT_PASS。

## 7. 增補（2026-12-10，sources修正後最終整合；前文不改）

- sources證據：取最新一輪`sources/evidence_NN/RESULTS.json`中status=PASS、source_sha256等於現行sources.py（若記test_sha256亦須等於現行測試）者綁定；較新但FAIL或SHA過期的輪次略過，舊輪列為history；全不符→UNIT_SOURCE_CHANGED:sources。
- validation證據：最新且帶source_sha256 dict的`validator_mutation_round_NN.json`為gate（現為round_03）：status=PASS、所記每個檔SHA等於現檔、M0乾淨且mutants皆assertion kill、repo_tests errors皆0、M0 repo exit0。round_01/02與spec／cohort_spec結果為HISTORICAL_NOT_GATING。fresh checks／repo tests與fresh validator mutants照跑。
- R10由expectedFailure改為回歸測試：混合任務＋空白Score的preflight須exit0，GridShot列hittcount=None且NOT_AVAILABLE_COLUMN，空白Score列Score=None且MISSING_OR_NONNUMERIC。

## 8. 增補（2026-12-10T16:10Z，D016縮小BASELINE守門；association_baseline_guard；前文不改）

- `baseline_guard()`改用`io.BASELINE_UNGUARDED_NAVIGATION`（同一常數，不另立清單）：先確認5項都在BASELINE.json，否則`BASELINE_EXCLUSION_NOT_IN_BASELINE:<names>`；其餘條目照舊逐byte比對，不符即`HISTORICAL_BASELINE_CHANGED:<names>`。
- 回傳值（工程run.json的baseline_guard）新增：`guarded_files`（=files−5）、`exclusion_decision='D016'`、`unguarded_navigation`＝依常數順序5列{path,present,unchanged_from_base,base_sha256,current_sha256}。status仍為PASS_HISTORICAL_BYTES_UNCHANGED，意指受保護的其餘檔案。
- 已知答案（BaselineGuardD016，合成BASELINE）：常數等於D016清單；樹未改時5列皆unchanged；逐一改導航文件→接受且只有該列false；刪除→present=false；改tools/historical.py、CORTEX_TIMING_DECISIONS.md、docs/README.md→拒絕；BASELINE缺任一導航條目→拒絕（KeyError視為斷言失敗）。原E6的合成BASELINE同步加入5項。
- validation gate改綁round_04（io.py SHA改變，round_03成歷史）；E3改期待round_04，history含round_03。
- 突變第6輪evidence_06新增5個：回報恆為unchanged、移除回報、移除排除、擴大為頂層.md、不檢查存在。
