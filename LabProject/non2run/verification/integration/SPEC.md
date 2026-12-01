# 可追溯驅動 · 事前規格

2026-12-01；起始 HEAD ce558a8；候選固定 2ec841e6373529f807b6a1c1b56a57ead5189eef。
先固定此 SPEC，再實作。整合重用既有已驗算術，不新增正式方法／預設；相關 KB judge 依 READINESS 全部未取得。

## 介面與狀態

`reproduction_driver.py preflight|trial|cohort|summarize|statistics|compare|verify`：明示 --data-root、--manifest、--output；trial 必須 --job。
preflight／--dry-run 只驗 manifest、來源／設定 hashes 與 gates，不讀訊號進行科學運算。
manifest 固定 schema_version、candidate、expected_subject_count、source_identities、subjects、selection、jobs、readiness、method、inclusion_rule；禁止由檔名建立 subjects。
job 保留唯一 job_id、source_identity、system、task／condition、capture_trial、staging_trial、來源清單及未決；身分來源／別名不合併。
job 狀態為 SUCCESS_SYNTHETIC、REJECTED、MISSING_SOURCE、CALCULATION_FAILED、METHOD_UNRESOLVED、NOT_EXECUTED；真實成功須另經完整 adapter 驗收。
現有 formal_usable=False 單元不能透過 manifest 的 approved=True 提升；正式 adapter 未驗收時明示 ADAPTER_NOT_ACCEPTED。
本輪完成可獨立進行的介面／合成組裝，正式 C3D／CSV task adapter 因方法缺件保持未實作；不得將此稱完整單試次重現。

## 來源、封存與失敗

每次執行保存 HEAD、工具 hashes、Git 工作樹差異 hash、Python／套件／lock hash、輸入前後 sha256／size／mtime、manifest bytes 與 method／units／windows／inclusion。
來源與目的 resolve 後限制於研究根目錄且與 repo 分離；拒絕 link／reparse path、既存目錄、--overwrite、未知欄操作與路徑逸出。
唯一新階段 mkdir(exist_ok=False)；建立 INCOMPLETE，結果完整時封存後移除本次 marker。計算拒絕可正常封存，但不能被標為科學成功。
run status 分為 PREFLIGHT_ONLY、BLOCKED、PARTIAL、SUCCESS_SYNTHETIC、FAILED；退出碼 0 僅完整所要求工作成功或 preflight 記錄完成，3 表已封存阻擋／部分，1 為 INCOMPLETE，2 為未開始。
FINAL_HASHES 列全部產物（自身除外）；verify 檢查精確成員集合、hash、來源／工具變動與 INCOMPLETE。seal hash 由呼叫者／下一階段另固定，不宣稱防惡意重簽。
重試只能新階段，manifest retry_of 保存舊階段 seal sha；不追加／覆寫舊成功或 INCOMPLETE。
單筆失敗後其餘獨立工作仍執行，總數等於明示 jobs；重複 job／重複來源配置拒絕，不以空檔／零值代表成功。
真實例外／命令與 paths 只寫研究階段，console 僅一般狀態。啟動前錯誤亦不得外洩原例外。

## 合成組裝與已知答案

synthetic 入口只接受內建虛構 fixture，不能把任意研究資料標成 synthetic 寫入 repo；只寫 verification/integration 下不存在的新階段。
合成 recipe：明示每通道 fs／原時間／單位 → filtering → rectify → 同步半開窗原索引 → exact-name MVC 比例 → summary／peak seconds／spectrum；另組裝 calibration／frames／rotation／Euler／ellipse。
所有合成參數均為假設，無研究預設；不同 fs／非零原點、重排分母、不同個體來源必須分開。
保存 raw、每步值、原 indices、時間、欄名、單位、分母鏈與 metric lineage；必要圖表驗證另保存 SVG 數值，不能代替真實 task 圖。
| 判準 | 事前期待／答案來源 |
|---|---|
| 明示參數傳遞 | 逐步呼叫結果與既有單元獨立直接呼叫相等，變更 cutoff 使結果改變 |
| 秒窗與同步 | start=3、motion fs=10、trigger index=1／analog fs=10，S=.2、T=.1，EMG [.1,.5)；不重扣 first_frame |
| 分母與通道 | a／b 分母逆序仍對準；換他人 owner 或單位必拒絕 |
| failures | 一筆缺來源／方法未決／計算失敗不轉成功，後筆照跑；dry-run executor 呼叫數為零 |
| 單試次／批次／重跑 | 同輸入同設定 metric payload 完全相同，provenance 時間戳可不同 |
| 保存與防竄改 | 舊目的拒絕、INCOMPLETE 拒絕、source／output bytes 或成員集合改動被偵測 |
| coverage | source identities 不升格 subjects；期待／實際與兩套標籤分開，不聲稱十二人通過 |

## 方法與交接

不替研究者核可正式窗、missing、延遲／漂移、重取樣／目標頻率、MVC、上臂軸、Euler、峰／頻譜／ellipse。
impact 測量合成設定／通道來源交換的影響；不使用真實結果挑參數。
新 checks／M0／mutation 只作用暫存副本，repo 與 checks 的 assertion／errors／exit 分欄，扣除 M0 reds；crash 不算 kill。
trace 限合成組裝函式，不重跑舊證據產生器。VERIFY 記錄具體覆蓋與 adapter 尚未完成的界線。
後續須先按 READINESS 取得依據，再增量驗收正式 adapter／全部任務輸出、獨立核對與封存後才進全批。
