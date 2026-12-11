# 新階段交接入口

狀態：ENGINEERING_PASS_READY_FOR_REAL_PREFLIGHT（engineering_03，seal e7162dcf86262f716606021e10b872db40b99f0af42933ffd8b3cdeee1c9d0cd）；SPEC/config已固定且未改，新真實資料關聯尚未擬合。既有robustness已完成並commit；本輪由新授權另開探索性規格，不變更舊判定。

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

## 下一步（需使用者）

1. 提供研究root路徑後執行：preflight --engineering verification/motion_time_association/engineering_03 → analyze --preflight/--preflight-seal → validate --report/--report-seal（輸出皆在<root>/6.Reproducibility新階段）。任何pinned的.py/SPEC*.md改動都會使engineering_03失效，須重做工程封存。
2. 執行期間請確保其他工作流程不改本單元pinned檔案與1365個受守門舊檔。
3. 尚未commit；工作樹另含他支線（GridShot JASA、docs/）未commit修改，commit時須分開。

## 規則（不變）

config SHA256=2454c1420f6dde12dcd7b7f1c208e2a868549109af774b8d86f5c779f994d011。不得從日期或檔名猜上游版本。真實path/ID/數值／例外只在研究root新階段。任何尚未PASS的步驟要保留狀態和下一步，不能用敘述補造已完成的證據。本文件可更新當前摘要；事件歷史只append到EXECUTION_LOG.jsonl，各agent在自己的WORKLOG留細節。研究者judge留白、不新增或更換候選、不依Score/r/p選參數。不自動commit/push。
