# 新階段交接入口

狀態：REAL_VALIDATION_PASS_AFTER_D018（2026-12-11；使用者授權事後修訂covariance容差（D018）後整條鏈重做：engineering_05 PASS → preflight_03 PASS → analysis_02 COMPLETE → validation_02 PASS 6486/6486，皆在研究root；EXECUTION_LOG seq17–22）。方法仍PROVISIONAL、研究者judge留白、探索性。

## 交接沿革

前root（Codex）於EXECUTION_LOG seq4後因token耗盡中止。新root（Claude Code）於seq5接手，依使用者指示以sub-agent完成repo內1–4項；細節見TASKS「交接後分工」、DECISIONS D010–D016與各子單元WORKLOG。

## 目前已完成（純合成，皆有SHA綁定證據；下列為當時輪次，現行證據以「工程封存」engineering_03一節為準）

- 入口tools/motion_time_association_run.py（engineering/preflight/analyze/validate；無delivery，D011）與工程聚合_engineering.py；entry/evidence_05：23/23 assertion kills。
- sources修正None→NaN（D013），sources/evidence_04：13/13；validation round_03：11/11（D014）；io/evidence_01：33/33；reporting/evidence_01：unittest欄16/16，report.py僅版面修正。
- root獨立全測試：120 tests OK（skipped=1為opt-in R9；expected failure=1為io S2b，D010）。

## 工程封存

- engineering_01：FAIL，輸出位於UNIT/verification內致巢狀INCOMPLETE被freeze複製（D015）。操作規則：工程封存先在UNIT外產生、封存後再移入；任何CLI階段執行時UNIT/verification下不得有未封存archive。
- engineering_02：FAIL，執行中他支線修改BASELINE保護的共用導航文件（seq9）。使用者選擇縮小保護範圍（D016）：排除README/PROGRESS/READINESS/NAVIGATION_HANDOFF/ARCHIVE_NAVIGATION五檔，其餘1365檔照舊逐byte守門，五檔狀態逐一列入run.json。
- **engineering_03：PASS_MOTION_TIME_ASSOCIATION_ENGINEERING**，blockers=[]，51檔source pinned；現行證據：models verification_results、sources evidence_04、validation round_04、io evidence_03、reporting evidence_01、entry evidence_07（io evidence_02、entry evidence_06為NEEDS_REVIEW歷史）。全測試129 OK（skipped=1 R9 opt-in；expected failure=1 io S2b）。

## 真實資料階段（2026-12-11，D017）

- preflight_20261211_01：FAIL（INCOMPLETE保留），`_passed_checks`不接受上游`errors: []`。修正與重做證據見D017；engineering_04 PASS（seal 67839e09a2634a3f6ff95d48e239dcd24f908def9b3c5f3d05f55ecfc95d8446）取代engineering_03。
- preflight_20261211_02：PASS（seal 055ccb0445c61ae1c8b7d258a0c759430b7d414dd05017ba6da24027451e92f2）。
- analysis_20261211_01：COMPLETE（seal 45a32163ae7b16b42551af6073f3dff058d83bb058176e827913e08bc0a3775c），模型總數符合固定設計。
- validation_20261211_01：FAIL（seal c88cb3d61deea2396ab996ea27f514e1ffe832726b83d8ccba937180c3444157），50/6486全在baseline Score模型的covariance矩陣逐元素比較（凍結atol=1e−8）。root唯讀診斷：整體相對誤差≤2.6e−13，未過元素為理論≈0項；以oracle covariance代入後其餘報告量（beta、partial_r、SE、p、Bonferroni p、CI、同時CI）全部在凍結容差內通過。詳見seq16。

- 使用者選(b)（seq17, D018）：covariance改為 |A−B| ≤ 1e−9·|B_ij| + max(1e−8, 1e−9·max|B|)；SPEC第41行修訂並附修訂紀錄、config新增covariance_scale_rtol。validation_01 FAIL封存保留為歷史。

## D018重做鏈（2026-12-11）

- 證據重做（sub-agent）：io/evidence_05 41/41（evidence_04 NEEDS_REVIEW：隱私，已就地遮蔽）；models verification_results PASS、mutation 12/12（舊版存models/history/*_before_D018）；validation round_06 14/14（新增3突變，validate.py新增assert_covariance_close）；entry/evidence_11 28/28（evidence_10 NEEDS_REVIEW：執行中改validation/SPEC.md致source變動）。validation/checks.py刻意維持較嚴的舊規則（models單元對statsmodels的檢查，不影響validator）。
- 全測試：138 tests OK（skipped=1 R9 opt-in；expected failure=1 io S2b）。
- **engineering_05：PASS**（seal f34ce852b61259b12c81ce49b6d0f9eae4c642ac1823c2c0f063b6214dfc79a9），UNIT外產生後移入、新位置check_engineering通過；取代engineering_04。
- preflight_20261211_03：PASS（seal fd72d1a6de9b1bbdcf1b20eb3dd8439812539a1e9e6c0ec0f9a7448997e42acc）。
- analysis_20261211_02：COMPLETE（seal e070d67883c68efa53a96cddcbfe856c1d320244214e075a2e436745d9f2f097）；models/effects/sensitivity/stress_ranges/cohort_changes五表與analysis_01逐byte相同（D018只動validator/config）。
- **validation_20261211_02：PASS_MOTION_TIME_ASSOCIATION_POSTSEAL**（seal 88c637c4698c25d60523191e1d81db7cee750693368edbd106266eb1b79b5b49），6486 checks、0 failures、0 errors。

## 下一步（需使用者）

1. 未commit：本單元D017+D018全部修改、engineering_04/05、各新evidence與紀錄；需使用者指示才commit，且須與他支線（docs/、gridshot_jasa_*、README/PROGRESS/READINESS）分開。
2. 多數evidence log與engineering archive（含engineering_03/04/05的RUN.ps1、version.json、smoke.json，屬封存內容不可改）含本機使用者路徑（repo既有慣例；研究root的真實路徑/ID/數值未出現）；若要push到他人可見處，需先決定清理方式。
3. 研究者判讀（judge）仍留白；結果僅屬探索性，D018為已揭露之事後修訂。

## 規則（不變）

config SHA256=0e0247f0c22c8f4f69efe68c3006c53fd1c72c0681d21796cbb3158a72b36872（D018後；舊值2454c142…見DECISIONS）。不得從日期或檔名猜上游版本。真實path/ID/數值／例外只在研究root新階段。任何尚未PASS的步驟要保留狀態和下一步，不能用敘述補造已完成的證據。本文件可更新當前摘要；事件歷史只append到EXECUTION_LOG.jsonl，各agent在自己的WORKLOG留細節。研究者judge留白、不新增或更換候選、不依Score/r/p選參數。不自動commit/push。
