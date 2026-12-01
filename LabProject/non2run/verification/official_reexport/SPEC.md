# 官方入口診斷與採集來源鏈 · 事前驗收

2026-12-01（Europe/Amsterdam）；起始 HEAD `d3fc62ba1b0fe75db1d9cfe8e0e3984d799cbf94`。
本規格先於新診斷／比較計算。沿用 native_origin selection；舊證據不覆寫。

| 層 | 驗收 | 不授予的結論 |
|---|---|---|
| 實作 | manifest 逐檔 SHA-256、已知答案、assertion 揭露錯誤、回歸通過 | 工具或科學方法正確 |
| 檔案 | 舊 seal、同 HPF 副本、工具版本／簽章、來源前後 hash、原 locator | 當年不可變設定 |
| 因果 | 啟動可重現，退出碼／時間／stdout/stderr／log 對應；假設逐項列預測與證據 | 沒有事件即沒有故障；零值即掉點；無證據即授權問題 |
| 方法 | 同步與正式科學流程保持不變；新方法無研究者 judge | 新匯出相同即硬體正常或舊 exporter 相同 |

## 診斷契約

先核對舊 FINAL_HASHES 及 supplement_run／run 所列程式 hash，記錄 git 狀態及差異。
全新研究階段目錄只可位於指定研究根目錄，存在即拒絕；真實原文、路徑、數值與 log 不進 repo。
讀取執行身分、session、desktop、已有程序、官方捷徑、runtimeconfig 與現存 runtime。
一次有紀錄的無參數官方 exe 啟動：安裝工作目錄、Hidden、保留 Process 物件、stdout/stderr、採樣時間與退出碼。
已有使用者程序即拒絕啟動；不關閉／接管任何既有程序。等待超時保存存活狀態，不強制終止。
查詢啟動前後明列時間窗的 Application log（無事件數上限），保存錯誤、query 與原事件 XML。
查找官方 app 專屬 log／設定目錄；只讀，不收集無關帳戶內容；log 原文僅研究目錄。
重現後先列 3–5 可檢查假設再作探測；每次額外啟動必須有區別變數與獨立紀錄。
不安裝、更新、改系統、啟用授權、連接設備、採集或聯絡第三方。

## 受控重新匯出

只接受已證實官方支持的入口；公開 DLL metadata 不是入口。
同一原 HPF 與新副本 hash 相符才操作；完整範圍、native rate，所有可見選項與未知選項留存。
若無安全可用入口，五項比較一律 NOT_RUN 並列阻礙，不建立假的匯出檔。
若取得官方輸出，先追加精確 schema／sample identity 合成規格才實作比較。
逐通道保存時間原點、原 token 精度、blank/nonfinite 位置、樣本數／identity、值與 HPF bytes 關係。
禁止 dropna、壓縮 index、設新零點、補時間、裁短、內插或為舊 CSV 調參。

## 設定來源鏈

CAP → CAL／marker，保存完整原 bytes、行號、hash、writer 與檔案系統時間，各自分列。
沿既有文件 locator 檢查相關圖片與未擷取頁；針對同試次 sidecar、採集 log／counter／快照／操作紀錄查找。
文字未命中與未解析均不得判不存在；不掃描無關照片，不解碼 event/index 或 ANB。
凍結設定判準須有與同試次對應的不可變／同時代來源鏈；mtime、writer 字串或一般手冊不充分。

## 合成驗收與封存

新純函式 `check_manifest(root, mapping)`：hash 相同為通過，缺檔／竄改失敗；拒絕絕對／逃逸／symlink。
`launch_verdict(record)`：只有 exit_code 非零且 has_exited 才是 observed_nonzero_exit；存活、零退出、未知分列；不推因果。
已知答案：空檔 SHA-256、abc SHA-256；退出碼含非零／零／未知／仍存活；惡意路徑與 symlink。
副本錯誤注入：略過 hash、略過缺檔、略過 containment、非零當成功、零當失敗、存活當退出。
M0 先通過；各 mutation 必須有 assertion failure，errors／退出碼另列。
新 trace 僅合成退出判定，不觸及科學函式；舊 CHECKS／trace 不重跑寫入。
封存：來源前後 hash、工具 hash、輸出 seal、UTF-8、資料隔離、只改 non2run 與舊單元不變。
同步：start-1、analog 相對 index/fs、t_EMG=t_C3D-T 不變；不重扣 first_frame。

KB 沿既有來源限定只讀 origin/main，不 fetch 外部 repo；無新 judge，方法暫定。
學習需求仍為 exporter-version-provenance、native-zero-and-missing-time、trigger-electrical-provenance。

## 文件來源差異後的追加驗收（先於重驗）

既有完整 verifier 已在舊文件 hash assertion 停下，失敗原文保留於新研究階段。
先逐檔記錄舊擷取 hash、目前 bytes hash 與本階段前後 hash，不覆寫或回復外部文件。
核心證據重驗可建立明示 `native_core_view`：只複製舊 output_hashes 列出檔案及該 manifest，全部 bytes 與舊 seal 相同。
此 view 不包含補充文件 record_review；原 verifier 的文件 assertion 範圍未執行必須明列，不能宣稱完整舊文件來源通過。
核心 HPF／CSV、settings、原 token／sample identity 及 clock_export scalar oracle 仍須通過。
將「舊完整驗證失敗」「核心重驗通過」「新階段文件來源前後穩定」分列，不把範圍改變當作修復來源差異。
