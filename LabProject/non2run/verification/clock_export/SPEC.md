# HPF／CSV 匯出與 trigger 證據 · 事前規格

基線 dbb7ba8；2026-11-30；沿用研究者指定的 verification 根目錄。研究者回覆不確定匯出軟體版本與 trigger 接線／設定。
先查檔案證據，不決定缺失重建、插值、排除、正式分析窗或重取樣。

## 格式讀取契約

| 對象 | 驗收 |
|---|---|
| HPF 容器 | little-endian chunk ID／size，從檔案首逐塊按 size 前進；檔案範圍、最小標頭、重複／未知必要格式明確失敗 |
| 支援範圍 | datx version 0x10001；單一 channel group；RandomDataChannel、Float、DataIndex 明確且唯一；其他格式標示不支援 |
| XML | 依 chunk 的 byte offset 與閉合標籤取原始片段，保存 hash；不把任意可列印二進位當 metadata |
| channel fields | 完整保留原 XML 欄位與順序，channel name／DataIndex 與 CSV 明確配對；不按 fs 合併通道 |
| data block | 保存 group、dataStartIndex、每通道 descriptor offset／byte length；界外／重疊／不整除 Float 拒絕 |
| sample identity | 按明列 dataStartIndex 和區塊內 index 定位；有缺口、重疊、不同步長時不靜默串接 |
| scaling | 只比原始 Float 與 CSV 原值；不自行套 Internal／External gain 或校正；不一致就保留阻擋 |
| native count | 按 descriptor byte length／4 記錄，不以零值裁末端；超過 CSV 的資料須明列 |

## 匯出診斷契約

| 對象 | 驗收 |
|---|---|
| 時間精度 | 保留原始 token、有效位數、十進位末位 quantum；捨入包絡只為相容性判準，非已確認的匯出規格 |
| nominal time | 僅測試「CSV 原始列號／該通道 HPF PerChannelSampleRate」假設；不產生替代時間欄、不自動移動首有效時間 |
| nominal fs | 由同一 HPF 的原字段取得；不得用手冊約略 fs 或調整 fs 使資料通過 |
| 浮點假設對照 | 同一組原始列與 native fs 比較 float64 除法、末端 cast float32、float32 步距乘法、float32 列號／float32 fs 除法；保留所有結果，不搜尋或擬合 fs |
| 缺失 | 列出 blank／NaN／Inf／非數值 literal、內部與尾端範圍，保存各缺失區塊前後原始列與對應 native signal |
| 解釋界線 | nominal grid 與有效時間字串相容，不代表缺失時間已恢復或證明硬體時鐘均勻；訊號值相符不證明沒有硬體掉點 |
| 前階段 | 原 timing／timing_cortex 證據及計算不改；新報告使用同一 selection，核對來源前後 hash 與舊來源 hash |

## Trigger 證據

保存 HPF StartTrigger／StopTrigger 原字段、C3D ANALOG 的 label／unit／scale／offset，以及 CAP 中 AnalogData 來源鏈。
原資料夾若有配對 sidecar，記錄來源與 hash；無設定紀錄須寫「未找到」，不能寫「不存在」。
保留既有唯一候選與敏感度結果；本次不更改門檻、持續時間或多事件選擇規則。
廠商文件只能支持一般格式／設備能力；不能證明本試次版本、設定或接線。推論一律標示，研究方法不自行簽核。

## 合成驗收與錯誤鑑別

用 struct 獨立建立小型 HPF：非預設 descriptor 位置、非零／非等長區塊、不同 fs、Float 正負零與 NaN；手算索引與 CSV token oracle。
涵蓋 XML 閉合／count 不符、截斷、錯版、非法 descriptor、重疊／缺口、重複名稱／DataIndex、多 group、不支援型別與 CSV 不符。
注入：固定 offset、忽略 DataIndex、忽略 dataStartIndex、忽略不等長、共用 fs、dropna 列號壓縮、忽略負值／零末端、放寬捨入界限；M0 先過，分開列 assertion 與 errors。
新計算的 trace、known-answer、mutation 與方法影響放本目錄；受試者原始與衍生證據僅在研究資料根目錄的新階段。
浮點對照為同批資料探索後提出的匯出運算重現假設；僅能證明表示法相容，不是獨立的匯出軟體／硬體時鐘驗證。合成案例另外固定已知 float32 運算來源。

## 參考入口（尚非試次方法核可）

- Delsys File Utility 文件：HPF／CSV 可轉換，格式欄位可能流失；未聲明本 CSV 精度設定。
- Data Translation HPF 格式與公開獨立實作僅供格式欄位查核；新增 reader 必須通過合成結構與來源內容核對。
