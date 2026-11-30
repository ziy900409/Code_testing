# 格式、軟體與試次證據的界線

查閱：2026-11-30。公開來源不是研究者的方法簽核。

| 來源 | 支持範圍 | 限制 |
|---|---|---|
| [Delsys File Utility 官方文件](https://delsys.com/downloads/USERSGUIDE/emgworks/HTMLDocuments/delsysfileutility.htm) | 一般 HPF/CSV 轉換，可經 GUI 或命令列使用 | 未提供本機安裝入口、適用版本、實際選項或本試次結果 |
| [Trigno Discover 官方產品頁](https://delsys.com/product/trigno-discover/) | 一般匯出、分段與重取樣功能 | 不證明本機版本能匯入本 HPF，也不授權改變正式頻率 |
| [m2hpf 原作者型別定義](https://raw.githubusercontent.com/abougouffa/m2hpf/master/def/HPFFile.def) | descriptor offset/length、dataStartIndex、chunk kind 的原作者定義 | 是獨立實作而非 Delsys 認證；不作為事件 payload 語意 oracle |
| Data Translation HPF 原規格連結（上述定義所引 NI 附件） | 本次無法取得內容 | 不宣稱已讀原規格；index/event payload 不解碼 |

本機檔案版本、登錄、簽章、API public metadata 與 GUI 嘗試只存研究資料階段目錄；目前版本不代表當年版本。
CAP 引用 CAL／marker 檔案的 writer 字串是檔案證據，不是 HPF/CSV exporter 版本，也不是不可變的採集快照。
CAL 的 Version 欄、writer 字串、安裝版與當年匯出版分列，不以相同數字或檔案時間互相替代。
一般文件沒有替本試次的 zero／blank 成因、trigger 接線、極性、門檻或延遲提供驗證。

## KB 與寫入界線

既有 KB clone 的 origin 確認為 Baseball-project/baseball-kb；唯讀檢查本機 origin/main 的 AGENTS、STATUS、learner 與概念 status。
本機 origin/main 與 gh api 查得的遠端 main SHA 不同，故明列本機知識可能過時；沒有以缺乏 judge 升格任何方法。
使用者限定程式／文件寫入 non2run，故不 fetch 或更新外部 KB；學習需求留於本階段 VERIFY，沒有代寫使用者理解。
