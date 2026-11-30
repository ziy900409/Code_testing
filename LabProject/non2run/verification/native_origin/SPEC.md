# 空白時間與 native bytes · 事前規格

基線 `766e22c`；2026-11-30；沿用 clock_export 的完整 selection，僅調查同一 Cortex 試次。
本規格先於新計算。驗證根目錄沿用 non2run/verification；不更改同步或科學分析入口。

## 證據分層

| 層 | 可驗收事實 | 不可由此推定 |
|---|---|---|
| 原始 bytes | 原檔 hash、chunk、descriptor、sample index、4-byte hex | bytes 在採集鏈哪一步產生 |
| reader | 獨立 integer-offset／struct 路徑與既有 NumPy reader 的完整 payload 位元一致 | 硬體實際沒有掉點 |
| exporter | 原 CSV token、原始列與 HPF index 的對照；新官方匯出的版本及選項 | 當年 exporter 的實作與選項 |
| 採集軟體 | 只有試次設定／log／可核對的狀態紀錄才能判斷佔位 | 看到零值即認定軟體補值 |
| 硬體 | 需要封包、裝置計數器或同步量測證據 | 看到空白、零值或不同 fs 即認定時鐘／硬體故障 |

## 新介面與判準

`scan_storage(blob)` 獨立以 int.from_bytes 與 XML 解析 descriptor，不呼叫 decode_hpf 來定位。
`locate_sample(spans, row)` 僅用原 dataStartIndex；gap／overlap／超界拒絕，不壓縮 index。
`audit_pair(blob, csv_path, output)` 全 payload 位元比較；每個缺失時間列及前後兩列保存 CSV 原 token、byte offset、hex、reader hex、raw value 類別。
JSONL 保存原 token，不套試算表公式處理；另存原始 CSV 實體列 bytes／offset／base64 及每列 SHA-256。
CSV 支援此階段的每筆一實體列格式；遇內嵌換行或非嚴格 UTF-8、重複訊號欄名、短／長列拒絕。
首輪檔案核對發現時間欄可同名：依唯一訊號欄的前一欄位置定位，保留原始 header，不靠 pandas 改名。
區塊表保存 descriptor 原 bytes、payload hash、原 index 半開範圍；每個缺失 run 保存與各區塊交集。
分開統計 blank、非有限／非法 token；全部 stored +/-zero 與有效／缺失時間的交叉表，不以 zero 定義有效範圍或結束。
沒有 timestamp 的 HPF sample 與 CSV 超出 native 範圍明列，不能以相鄰通道取代。
事件與 index：只保存 framing、原 payload、hash；缺少可用的一手規格不解碼，不命名事件語意。

## 已知答案與錯誤注入

| 輸入 | 預期 | 判準來源 |
|---|---|---|
| 交換 DataIndex、非預設 offset、兩個連續 block | 原 index 與指定 4-byte 值完全一致 | struct 合成已知 layout |
| +0、-0、NaN、正常值、尾端零值 | 保留 sign／NaN bits、全部樣本，不裁末端 | IEEE binary32 位元／struct |
| 內部 blank、尾端 blank、有效時間的零值 | run、交叉表、block 交集分開保存 | 手列布林答案 |
| 缺口／重疊、非法 extent、重複名稱、CSV 換行 | 明確失敗 | 儲存範圍契約 |
| 原 CSV bytes／BOM／CRLF | 可由 offset 和 base64 逐位元組重讀 | hashlib／原 bytes |

M0 先通過；副本注入忽略 DataIndex、offset、start、負零、尾端、blank 分類、錯誤 index 與 row 壓縮。
各 mutant 必須有 assertion 失敗；errors 與 checks 退出碼另列；不修改正式 source 或舊 CHECKS／trace。
新合成 trace 只追 locate_sample，真實 trace 僅存研究資料新階段。來源／工具前後 hash、UTF-8 與資料隔離為交付 gate。

## 重新匯出與搜尋

遞迴盤點研究根目錄的設定／採集／匯出候選與錯誤；排除既有 6.Reproducibility 衍生證據，記錄範圍與未解析檔案。
本機官方工具唯讀盤點登錄版本、實際檔案版本／hash／簽章、可用介面。格式版本、目前版本、當年版本分列。
適用且安全的官方入口才對 HPF 工作副本匯出到新的研究資料子目錄；所有選項與輸出 hash 留檔。
比較原點、精度、空白位置、樣本數與值；未取得匯出就記錄未執行與具體條件，不用自製 CSV 冒充官方結果。

## 方法項與學習需求

| 決策 | 替代／影響 | status.judge | 判定 |
|---|---|---|---|
| 儲存零值與空白成因 | 佔位、真實零、匯出規則、傳輸缺失需外部證據；合成交叉表量測 | 未取得對應概念 | 未決 |
| index/event 語意 | 一手格式不足就保留原 bytes；不從相關性命名事件 | 未取得 | 未決 |
| 同步與正式方法 | 既有 start-1、analog index/fs 不變；無新窗或重取樣 | 保留研究者既有定義 | 本階段不新增核可 |

KB 只讀本機 origin/main 與遠端 main SHA；使用者限定寫入 non2run，不 fetch／改寫外部 KB。
待建立概念：native-zero-and-missing-time、exporter-version-provenance；閱讀指向原採集 log、工具操作證據與一手格式。
