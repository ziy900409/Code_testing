# 來源單元工作紀錄

通用設計與合成工程證據才可記於本檔。真實資料、路徑、識別碼、例外與數值只進研究根的新私有階段。狀態：設計中，尚未實作、未計算新關聯。

| UTC | 目的 | 讀／寫 | 命令／行動 | 狀態 | 下一步 |
|---|---|---|---|---|---|
| 2026-12-10 08:33 UTC | 建立來源介面提案 | 讀既有四任務 HANDOFF/SPEC/config、motion-time robustness config、來源與 IO 程式；寫本目錄 | read-only schema/interface review；建立 SPEC_PROPOSAL.md | DESIGN_ONLY；無新關聯；無 production | 待上層 SPEC 固定、獨立 checks gate |
| 2026-12-10 08:33 UTC | 核對舊來源工具行為 | 讀 performance_motion、cortex_staging_exploration、asymmetry_exploration | rg 定位；Get-Content 函式；核對 capture 及 formula policy | DESIGN_ONLY；沿既驗 helper；不直接呼叫舊 coverage preflight | 上層固定 manifest/scenario 合約 |
| 2026-12-10 08:33 UTC | 補UTC時間 | 只讀本機時鐘 | PowerShell Get-Date -AsUTC 不支援；改用 clock.curr_time | 前命令 exit1，後命令成功；與科學驗證無關 | 後續用 clock.curr_time |

## 追記（retrospective，由接手agent association_io_records於2026-12-10 10:14 UTC依檔案證據整理，非當時即時紀錄）

上方「狀態：設計中，尚未實作」已落後於實際檔案；本段不改寫上方任何行，只依現存檔案補記。時間取自RESULTS.json內`utc`欄或檔案mtime（UTC），不是前一agent即時寫下的紀錄；前一agent的命令輸出與中間判斷沒有留存，無法補造。全部證據為純合成，未含真實ID或數值。

| UTC（來源） | 檔案證據 | 內容摘要 | 狀態 | 備註 |
|---|---|---|---|---|
| 08:42:31（mtime） | sources/SPEC.md | 來源單元事前規格（以root frozen SPEC/config為準、方法PROVISIONAL、只驗來源／配對／展開） | 存在 | 晚於SPEC_PROPOSAL.md(08:34:58) |
| 08:48:04／08:54:09／08:55:02（mtime） | sources/checks.py、inputs.py、mutation.py | 獨立checks、合成輸入、scratch突變腳本（目前FAULTS=12個，對應evidence_03） | 存在 | mutation.py目前SHA256=65c03a4202404875af06ad0066dbf74c79e9f0e72ecbcb0bbfbd3aa507c27831；各evidence未記腳本SHA |
| 08:54:09／08:54:10（mtime） | tools/motion_time_association_sources.py、tests/test_motion_time_association_sources.py | production模組與14個unittest | 存在 | 現行sources.py SHA256=a61d14930b01590bffab0c04a3b8b9a6087c28bc5dea28f9a3ec85879c17c137 |
| 2026-12-10T08:50:57（RESULTS utc） | sources/evidence_01/RESULTS.json | M0：13 tests／0 assertion／0 errors／exit0；11突變中9個assertion kill；`gridshot_staging_replaces_motion_capture`為1 assertion＋1 error（error：SOURCE_ROW_METADATA_CONFLICT），`marker_baseline_steals_pair`為0 assertion＋2 errors（MISSING_COMPUTABLE_SOURCE_ROW等），兩者不計kill | NEEDS_REVIEW | **未記source_sha256**，無法判定覆蓋哪一版；已被後續輪取代 |
| 2026-12-10T08:53:15（RESULTS utc） | sources/evidence_02/RESULTS.json | M0：13 tests／0／0／exit0；11/11突變assertion kill，0 errors。與01相比，上述兩個未乾淨kill的突變被改名重新定義為`gridshot_score_trial_overwrites_motion_capture`、`marker_baseline_final_value_contaminated`（非同一突變重跑；變更理由無紀錄） | PASS | 記錄source_sha256=65812167f46a37537547682611a695e4c5072d493733631af643340183fbcd6f，**≠現行a61d1493…，MISMATCH：本證據不再覆蓋現行程式** |
| 2026-12-10T08:57:34（RESULTS utc） | sources/evidence_03/RESULTS.json | M0：14 tests／0／0／exit0；12/12突變assertion kill，0 errors（新增`ignore_legacy_audit_summary_flag`） | PASS | 記錄source_sha256=a61d14930b01590bffab0c04a3b8b9a6087c28bc5dea28f9a3ec85879c17c137，**=現行，MATCH** |
| 2026-12-10T10:07:59–10:10:11（本次） | 接手唯讀重驗：`.venv-analysis/Scripts/python.exe -B verification/motion_time_association/sources/mutation.py <scratchpad>/sources_recheck` | M0：14 tests／0／0／exit0；12/12 assertion kill，0 errors；source_sha256=a61d1493…（MATCH） | PASS | 輸出只在session scratchpad，未寫入本目錄或evidence_*；`-B`未產生pycache |

限制：evidence_03的test檔SHA未被記錄；現行test檔SHA256=0a27da2cb1e9e9b2287a0dc8749aff077189356a9ec1f78bb452d308aa7ba2fb（mtime 08:54:10，早於evidence_03）。下一步：由source owner或root確認evidence_01→02突變改名的理由；後續突變輪建議同時記錄test與mutation腳本SHA。

## 混合端點缺失 NaN 缺陷修正（接手agent association_sources重新指派，2026-12-10 13:45–UTC，即時紀錄）

缺陷（root已重現）：`fresh_pairing()`把`validate_recordings(pd.DataFrame(scores))`的frame以`sf.to_dict('records')`送入配對；Score／accuracy／hittcount欄混有None與數值時pandas轉成NaN，pairs[].score、matched及該錄製每一normalized row皆帶NaN。真實資料中SmallTrack/GridShot無hittcount欄，preflight必在io.jsonable以`NONFINITE_OUTPUT_NOT_A_NULL_REASON`失敗，違反root SPEC「None是合法缺失；輸入拒NaN」。舊單元fixture只有一筆錄製（單列欄全None→object dtype），因此未曾觸發。

| UTC | 目的 | 讀／寫 | 命令／行動 | 輸入／輸出SHA256 | 狀態 | 限制／下一步 |
|---|---|---|---|---|---|---|
| 13:45:34 | TDD：先加失敗回歸測試 | 寫`sources/inputs.py`（`build(..., mixed=False)`選用參數：加Vicon LargeFlick錄製，Score空格、有hittcount欄；GridShot照舊無hittcount欄；預設輸出不變）、`tests/test_motion_time_association_sources.py`新增`test_mixed_endpoint_missingness_stays_none_never_nan` | `.venv-analysis/Scripts/python.exe -B -m unittest tests.test_motion_time_association_sources -v` | sources.py=a61d1493…c137（修正前）；test=ec3a10ab7d12670591952db4e0e36280cb273f04623cd2dfeb4aa5d9a87c7a2d；inputs.py 95886313…3af5→1ae00087f849d6b49b27f41c9ec43f1a70e5632d1afb4df2e4bd7ebd37e916df | 15 tests，FAIL 1（assertion，非error）：`(328, ['$.pairs[0].score.hittcount', '$.pairs[1].score.Score', '$.matched.synthetic_recording.hittcount', '$.matched.synthetic_flick_recording.Score']) != (0, [])`；328=2 pairs+2 matched+324 rows，正是預期缺陷 | 測試以`source_preflight`端到端檢查pairs／matched／rows／scores無NaN，並逐筆核對值、型別float與`_status` |
| 13:45:59 | 最小修正 | 寫`tools/motion_time_association_sources.py` | `validate_recordings`只作key驗證／重複隔離／audit；frame以明確`RangeIndex`建立，依保留位置`sf.index`取回**原始**score dict（deepcopy）送`pair_staging_scores`；位置須唯一、在範圍內且KEY(subject,task,condition,capture_trial)與frame逐一相等，否則`SCORE_QUARANTINE_POSITION_CONFLICT`。不做NaN→None事後映射（會誤收真NaN）。`PAIRING_DIFFERS_FROM_VERIFIED_CAPTURE_POLICY` gate不變；新增`from angle_emg_score import KEY` | sources.py→75101b104c80b8ab70e49369ed252a301115cf1d29fc858d8874b9b0fc6ca02a | 同命令：15 tests OK | `_fingerprint`不含端點，已驗配對不變（既有GridShot staging測試仍PASS） |
| 13:46 | SPEC已知答案 | 寫`sources/SPEC.md`（表末追加一列，既有列未改） | Edit | SPEC.md→c4c25e7ed81e340e9bbf2288d57078628601732742a23c37fbca4e25e195aeee | 完成 | — |
| 13:46:23–13:48:02 | 新突變輪 | 寫`sources/mutation.py`（新增突變`score_pandas_roundtrip_none_becomes_nan`：`unique_scores = sf.to_dict('records')`重現pandas往返；RESULTS另記`test_sha256`與`mutation_script_sha256`）；寫`sources/evidence_04/` | `.venv-analysis/Scripts/python.exe -B verification/motion_time_association/sources/mutation.py verification/motion_time_association/sources/evidence_04`（輸出目錄即argv[1]，`exist_ok=False`）exit0 | mutation.py 65c03a42…7831→4b9c279a18bcd9c8d0d49d7aceb25c0fd61ab8319e7c52fc4937538060565b78；RESULTS.json=6f3176c118ed660eb527ca5b71d3947ef4990ba1fc00a642fd39016d836d5f08；內記source_sha256=75101b10…a02a（**=現行，MATCH**）、test_sha256=ec3a10ab…a7a2d | PASS：M0 15 tests／0 assertion／0 errors／exit0；13/13突變assertion kill、0 errors（12既有＋新突變；新突變由新測試以同一328-NaN assertion擊殺） | evidence_01–03不再覆蓋現行sources.py |

範圍外記錄：舊`tools/performance_motion_sources.py`（已commit之舊分析）有同樣`score_frame.to_dict('records')`模式；其下游以`finite_rows`容忍NaN，且舊`angle_emg_score_run.save()`在dump前以`clean()`把非有限float轉None，故舊`source_manifest.json['scores']`為None，與本單元`FRESH_ENDPOINT_DIFFERS_FROM_VERIFIED_SOURCE`的None比較一致。本輪不修改該舊檔。

| UTC | 目的 | 命令 | 結果 | 狀態 | 下一步 |
|---|---|---|---|---|---|
| 13:48:11–13:52:52 | 全關聯套件回歸 | `cd UNIT && PYTHONPATH="tools;verification/motion_time_association/validation" .venv-analysis/Scripts/python.exe -m unittest discover -s tests -p "test_motion_time_association_*.py"`（輸出只在session scratchpad） | Ran 118，exit1：failures=2、errors=2、skipped=1、expected failures=1、unexpected successes=1。(a) R10 `test_R10_mixed_task_endpoint_missingness_preflight` unexpected success——預期，表示本修正使entry混合端點preflight通過；(b) `test_motion_time_association_engineering.EvidenceBinding`三個E3測試（current_evidence_accepted、stale_validation_history_never_gates為error；survivor_or_crash_is_not_a_kill兩個subTest為failure）全因`UNIT_SOURCE_CHANGED:sources` | NEEDS_ROOT（gate正確運作，非新缺陷） | `tools/motion_time_association_engineering.py:165–171`與其測試第70/106/107行硬寫`sources/evidence_03/RESULTS.json`並比對其source_sha256；sources.py改版後evidence_03依設計失效。需由engineering owner改指`sources/evidence_04/RESULTS.json`（source_sha256=75101b10…a02a，PASS 13/13），並由entry owner移除R10 decorator；兩者皆不在本agent可改範圍，未動 |
