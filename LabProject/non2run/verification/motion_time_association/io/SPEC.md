# IO子單元 · 已知答案規格（先於tests撰寫）

2026-12-10 10:00 UTC由接手agent association_io_records撰寫；對象`tools/motion_time_association_io.py`（撰寫時SHA256=60a5c20d9ce5ffa06f3b661c27b3e5f307668bba38ff347a1b701a9ee8aa0348）。本檔只定義工程已知答案，不涉科學方法核可；method PROVISIONAL、researcher judge=null不變。

## 1. 範圍與界線

- 只用純合成輸入：TemporaryDirectory內的config副本、journal、檔案樹及小型sealed archive；不讀真實資料、ID或數值。
- 絕不修改正式`analysis_config.json`、`SPEC.md`、`EXECUTION_LOG.jsonl`、production工具；突變只在scratch複本。
- 需要改變`UNIT`/`HERE`/`CONFIG`/`FROZEN_CONFIG_SHA256`時，以`unittest.mock.patch.object`暫時指向TemporaryDirectory中的合成樹，結束即還原。
- 只有「真實HERE下不存在的路徑」用於私有ID防護的原生路徑判斷；該路徑在拒絕前不建立任何檔案或目錄，測試後再確認不存在。

## 2. 已知答案表

| ID | 函式 | 合成輸入 | 預期（已知答案） | 理由 |
|---|---|---|---|---|
| C1 | configuration | 正式凍結config路徑 | 回傳值==load(正式config) | 凍結合約本身 |
| C2 | configuration | 正式config以不同JSON排版（無indent）寫入temp | 接受；語意相同即可 | 比對的是解析後物件，不是bytes |
| C3 | configuration | 只改`input.entry`(path/seal) | 接受；回傳值保留新entry | 合成來源DAG可固定自己的entry |
| C4 | configuration | 改thresholds、families.Score、刪一個filter axis、改`input.score_grain`、加頂層鍵 | 每項ValueError `EXPLORATORY_POLICY_CHANGED` | entry以外任何政策變更 |
| C5 | configuration | 真實凍結config上把method_status改VALIDATED、judge非null、score_gate改、independent_measurement_validated=true | 每項ValueError；因judgement/authorization也屬凍結政策，代碼先命中`EXPLORATORY_POLICY_CHANGED` | 程式順序：等值檢查在升級檢查之前 |
| C6 | configuration | patch成「本身含升級旗標」的合成凍結config＋相符SPEC/SHA（防禦縱深） | 每項ValueError `METHOD_PROMOTION_OR_UNAUTHORIZED_SCOPE` | 第二道防線須獨立有效 |
| C7 | configuration | patch HERE/CONFIG到temp副本後改SPEC一個byte、或改config排版 | ValueError `FROZEN_POLICY_SOURCE_CHANGED_REQUIRE_NEW_VERSION` | 凍結來源SHA |
| J1 | jsonable | {np.int64(3), np.float32(0.5), np.array([[1,2],[3,4]]), Path('x/y'), (1,np.bool_(True)), 鍵5, None} | {'a':3,'b':0.5,'c':[[1,2],[3,4]],'d':'x/y','e':[1,True],'5':None}；型別為原生int/float/list/bool/str | 嚴格JSON輸出 |
| J2 | jsonable | nan、inf、np.float64(nan)、np.array([1,inf])、巢狀{'a':[{'b':-inf}]} | ValueError `NONFINITE_OUTPUT_NOT_A_NULL_REASON` | 不以NaN代替None理由 |
| A1 | audit | 空temp journal連續寫2筆，details含中文與numpy值 | seq=1,2；previous=None,hash1；event_sha256=sha256(json.dumps(row去event_sha256, sort_keys=True, ensure_ascii=False).encode('utf-8'))，由測試獨立重算 | hash chain定義 |
| A2 | audit | 改第1列status、不改hash | `AUDIT_HISTORY_CHANGED`，journal bytes不變 | digest檢查 |
| A3 | audit | 改第1列並重算其hash | `AUDIT_HISTORY_CHANGED`（第2列previous不符） | previous鏈 |
| A4 | audit | 改最後一列seq並重算其hash | `AUDIT_HISTORY_CHANGED` | seq檢查 |
| A5 | audit | details含nan | ValueError（jsonable），journal不新增 | 嚴格JSON |
| A6 | audit | patch HERE=temp；journal在其下，details含`job_`+20 hex | `PRIVATE_RECORDING_IN_PUBLIC_JOURNAL`，檔案不建立；同ID寫到HERE外的journal則接受 | 公開journal不放錄製ID |
| A7 | audit | 真實HERE下不存在子目錄中的journal路徑＋20 hex ID | `PRIVATE_RECORDING_IN_PUBLIC_JOURNAL`；路徑仍不存在 | 原生路徑判斷，零寫入 |
| S1 | source_manifest | 真實樹 | 含io工具、本test、analysis_config.json、BASELINE.json、SPEC.md、8個列名shared deps；任何key都沒有evidence_/pipeline_/scratch_段；值==sha(檔) | 版本固定清單 |
| S2 | source_manifest | patch後合成樹：子單元.py與SPEC.md分別放在一般、evidence_*、pipeline_*、scratch_*目錄 | .py：只收一般目錄；SPEC*.md：只收一般目錄（root brief要求三種前綴都排除） | 暫存／證據非runtime來源 |
| S3 | check_sources | 合成樹＋合成BASELINE | 不變→通過；改受測檔→`TESTED_SOURCE_CHANGED:<name>`；改BASELINE保護檔→`PRIOR_SOURCE_OR_EVIDENCE_CHANGED:<name>`；manifest名含`..`→ValueError | 來源前後hash |
| N1 | snapshot_names | temp檔bytes=b'abc' | sha256=ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad、size=3、mtime_ns=stat值；同一檔大小寫不同的兩名稱共用快照 | 已知SHA |
| N2 | unchanged | 不變／同長度改bytes並還原mtime／只改mtime | 通過／`SOURCE_BYTES_OR_METADATA_CHANGED`／同 | bytes與metadata都受保護 |
| R1 | replay | out與root含單引號、option含底線與一個None | RUN.ps1全文=逐字已知字串：單引號加倍、`--data-root`、`--config`、`--opt-name`、None略過、`--output '<out>_REPLAY_NEW_NAME'`；再寫一次FileExistsError | PowerShell單引號字串規則；不覆寫 |
| E1 | check_engineering | 合成sealed archive，status PASS、sources指向合成樹 | 回傳run | 正常路徑 |
| E2 | check_engineering | status非PASS、sources空、缺sources | `ENGINEERING_NOT_ACCEPTED` | 只收正式PASS |
| E3 | check_engineering | PASS但source digest不符 | `TESTED_SOURCE_CHANGED:` | 封存後來源變更 |
| E4 | check_engineering | seal後改run.json；seal後重現INCOMPLETE（模擬seal中斷）；完全未seal（無FINAL_HASHES.json） | `OUTPUT_HASH_MISMATCH`；`INCOMPLETE_ARCHIVE`；拒絕（引數先算sha，實際為FileNotFoundError，fail-closed但非ValueError代碼） | archive完整性 |

修訂（10:1x UTC，scratchpad dry run後、正式evidence_01前）：A2–A5的起始journal改由測試以A1定義的hash獨立寫成（原生值、不經io.audit），並新增A0「獨立fixture可被接受並續寫seq=3、previous=最後hash」。原因：dry run中`numpy_scalar_passthrough`與`audit_hash_unsorted`兩突變在fixture建立階段就crash，造成與該測試目的無關的errors；修訂只移除耦合，不改任何預期答案。A1首次寫入若出現TypeError即判為「numpy未轉成JSON」的契約失敗。

## 3. 突變判準

M0及每個合理突變各在scratch複本（tools＋本test＋HERE非evidence檔）中以獨立子程序執行；分欄記tests、assertion failures、errors、exit。只有「assertion failures>0且errors=0且exit≠0」算kill；crash／import error不算kill。結果存`evidence_01/RESULTS.json`並記io.py `source_sha256`。

## 4. 已知限制

- `check_engineering`以archive自身FINAL_HASHES.json計算expected seal，因此只驗內部一致；同時改run.json與FINAL_HASHES.json的偽造不在此函式防護範圍（需外部固定seal）。
- audit不偵測「刪除最後一列」的截斷；這是append-only單寫者設計的已知界線，不列為已知答案。

## 5. D016增補（2026-12-10T16:10Z，association_baseline_guard；前文不改）

依DECISIONS D016，`check_sources()`的BASELINE逐byte比對排除常數`BASELINE_UNGUARDED_NAVIGATION`所列5份共用導航文件（明確清單、無萬用字元），並回傳這5份的目前狀態；BASELINE.json不改。io.py SHA256由60a5c20d…0348改為c671b4e36526cef65d0852254f9819fcf643c473619b7bde26a09dabac210d7e，evidence_01只作歷史。

| ID | 函式 | 合成輸入 | 預期（已知答案） | 理由 |
|---|---|---|---|---|
| S4 | 常數 | — | `BASELINE_UNGUARDED_NAVIGATION`==LabProject/non2run/下README.md、PROGRESS.md、READINESS.md、NAVIGATION_HANDOFF.md、ARCHIVE_NAVIGATION.md，順序固定 | 清單擴大或縮小都要被發現 |
| S5 | check_sources | 合成BASELINE含5份導航文件＋protected.txt、CORTEX_TIMING_DECISIONS.md、docs/README.md；逐一改一份導航文件；再刪除一份 | 接受；回傳依常數順序5列{path,present,unchanged_from_base}，只有被改那份unchanged_from_base=False；刪除那份present=False、unchanged=False | 他支線可合法修改，但狀態必須回報 |
| S6 | check_sources | 改protected.txt、CORTEX_TIMING_DECISIONS.md（另一份頂層.md）、docs/README.md（同名但不在頂層） | 各為`PRIOR_SOURCE_OR_EVIDENCE_CHANGED:<name>` | 其餘1365檔照舊逐byte比對 |
| S7 | check_sources | BASELINE逐一缺一個導航條目（改BASELINE後重取manifest） | `BASELINE_EXCLUSION_NOT_IN_BASELINE:<name>`；KeyError視為斷言失敗 | 防止拼錯造成「什麼都沒排除」卻無人察覺 |

突變結果存新目錄（evidence_02起，不覆寫）；新增D016突變：移除排除、擴大為所有頂層.md、只比檔名、常數多加CORTEX、常數少一項、不檢查存在、回報恆為未變、不回報。
