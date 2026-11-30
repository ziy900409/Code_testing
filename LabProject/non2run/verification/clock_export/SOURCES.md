# 公開格式／儀器資料：證據界線

查閱：2026-11-30。只有一般格式說明；不能當作本試次設定或研究者方法核可。

| 原始來源 | 本次可支持的範圍 | 不能支持的結論 |
|---|---|---|
| [Delsys File Utility](https://delsys.com/downloads/USERSGUIDE/emgworks/HTMLDocuments/delsysfileutility.htm) | 官方文件列 HPF 與 CSV 轉換，並提醒不同格式可能流失欄位 | 本試次實際匯出工具／版本、時間欄位精度與缺失成因 |
| [Delsys Tools](https://www.delsys.com/downloads/USERSGUIDE/emgworks/HTMLDocuments/tools.htm) | 匯出文字時可自訂 time series／header 等內容 | 本試次選用了哪些選項 |
| [Delsys Trigger Module manual](https://www.delsys.com/downloads/USERSGUIDE/trigger-module.pdf) · pp.16–17 | active trigger 可依 rising 或 falling 設定，具有電位／脈寬要求 | 本試次用該型號、實際接線與極性、C3D analog 偵測門檻或連續樣本數 |
| [m2hpf HPFFile.def](https://github.com/abougouffa/m2hpf/blob/master/def/HPFFile.def) · channel descriptor／HPF_CHUNK | 原作者公開的獨立 reader 格式定義可交叉查核容器欄位、DataIndex、offset、size | Delsys 認證、index/event payload 已驗證、硬體時鐘正常 |

HPF limited reader 為本次獨立實作，沒有搬用第三方程式碼。二進位欄位以 struct 合成 fixture 另作已知答案驗收。
Data Translation 22760 Rev A PDF 僅在獨立實作中見到引用；本次 web 工具未能讀取，不宣稱已核對其全文。
float32 四種運算對照是同批 CSV 探索後提出的可重跑假設；不是上述文件已確認的匯出算法。
