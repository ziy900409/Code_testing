# normalization · 事前規格

2026-12-01；基線 adc7dca；固定科學候選 2ec841e6373529f807b6a1c1b56a57ead5189eef。
來源為 ai-extracted 碼事實：non3run_LargeFlick 470、953；既有 mvc_reference/loading；blob hash 見 ../computation_inventory/SOURCES.json。
KB origin/main a5cb69ab9edaba5d951831fd12896ad221bfeb51；不代填研究者 status.judge。

## 介面、符號與軸

`diagnostic_percent(data, denominators, channels, denominator_channels)`
data=(N,C)、分母 (C,) 與兩份唯一精確通道 list；分子／分母必須同單位由呼叫端證據保證；輸出 dict values=(N,C) %、formal_usable=False、diagnostic_only=True。
原始時間與取樣率由呼叫者提供；純合成驗收不宣稱任何實際通道 fs 已通過本計算。不能以共同 fs 壓縮非同步通道。

## 順序、邊界與缺值

依精確名稱重排 denominator，abs(data)/d*100；分母 finite>0，名稱集合必須一致；缺值／重複／未對應拒絕，沒有猜配。純算術沒有核可正式 MVC 的能力，不呼叫真實資料。
輸入不原地修改；數值驗收一般 atol=1e-10/rtol=1e-9，特定濾波與重建容差依下列已知答案。
正式任務窗、EMG 重取樣與目標頻率不由本單元決定。

## 事前已知答案與合理範圍

data=[[-2,5]] channels=a/b，denominator_channels=b/a、d=[10,4] 得 [50,50]；重排不變、零分母拒絕；超過100%不自動錯誤。
checks.py 的期待值來自手算／解析式／獨立函式庫，不從歷史 Excel 回推。
合理範圍只用數學域／有限值與上述單位，不新增生理上下限；濾波包絡可能有邊界負過衝，不能擅自clip。
後續先於暫存參考及其錯誤副本執行同一 checks，再對正式程式驗收；參考實作不保存於 repo。

## 方法項與學習需求

| 項 | 決策與替代／影響 | 依賴與 researcher status.judge | 判定 |
|---|---|---|---|
| M1 ⏰ | 只驗合成算術；正式 denominator／肌群／公式策略仍未決；mvc-denominator-provenance judge未取得；替代差異以 impact.py 的明示合成假設量測 | 概念未達 judge 或未建立 | 暫定 |
| M2 ⏰ | 嚴格拒絕缺值／短資料；替代為裁短／補零／skipna，沒有來源核可 | 指標輸入完整性／未取得 judge | 暫定；不實作資料修補 |

學習需求只留 ../kb-drafts/KB-WRITES.md；需要的事實為實際產出版本、此步的凍結參數／資料來源與研究者方法判定。
不更改研究計畫的正式方法；只依本次授權建立明確參數介面。無研究者簽核，不提升為正式研究預設。

## 驗收及交接

每單元 inputs/checks/impact、實際 line trace、M0 後暫存 mutation、repo tests 與 checks 的 assertion/errors/退出碼分欄；扣除 M0 reds，crash 不算 kill。
SPEC_CHECKS 與正式 CHECKS 分開；VERIFY 分列實作／方法；以執行產物產生數字，不敘述假 trace。
舊證據逐 bytes 保留，真實封存只讀；本輪不建立真實計算輸出。沒有真實 iMVC、歷史 driver、十二人或統計。
研究者判定：待填。
