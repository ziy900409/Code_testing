# 四任務角度／舊EMG探索交接

目前更新入口是 `cortex_staging_exploration_run.py angles|analyse`，已依研究者0327分頁與capture試次政策補入Cortex；見CORTEX_STAGING_SPEC與CORTEX_VERIFY。
先前保守配對的分析與報告保持歷史。研究區新更新報告仍須按其run固定upstream seal核對，不把未更新的導航current當成本支線最新結果。

入口為 `tools/asymmetry_exploration_run.py --data-root <研究root> --output <新目錄>`。
先讀本單元SPEC、VERIFY與SEMANTICS；原資料與所有成功／INCOMPLETE保持不變。
沿用現有`.venv-analysis`，不安裝更新，不匯入歷史driver。MR四點3D定義，GridShot150秒，其餘20秒。
只沿用既有正式身分對照；來源、分期、原索引及同集合試次等權均保留。

交付覆核入口為 `tools/asymmetry_exploration_report.py --data-root <研究root> --analysis <已封存分析> --output <新報告目錄>`。
此入口核對原seal、保持全部上游模型數字及角度圖bytes、修正舊欄位語意、補來源覆蓋與模型診斷。
MedFreq是中位頻率趨勢斜率；iMVCslope是振幅趨勢斜率。不是每秒單位的核可，也不是疲勞診斷。
初版分析的兩個暫名僅語意錯置，輸入欄位與模型數字未變；交付器有數字不變與負斜率flag合成驗收。
目前分析入口也已更正兩個標籤；交付器可接受新標籤，不會重複轉換。

看過結果後的EMG線索逐人留一是事後描述敏感度，另存，不冒充獨立確認；每次標準化SD會重算。
所有來源身份／任務數值／圖與原始例外只在研究root。repo只有通用程式、合成證據與方法限制。
研究者已確認0327工作簿的分頁名稱對應All_Score受試者；LargeFlick／SmallTrack B條件的Score對檔名capture 1,2,3，staging 2,3,4原值保留。
本輪增量規格見CORTEX_STAGING_SPEC.md；舊保守拒絕結果保持歷史，更新使用明示capture政策。
新增入口cortex_staging_exploration_run.py angles先做來源／角度；analyse --trial-policy capture再依確認規則連成績。
GridShot依分期表的唯一任務Trial保留補錄檔名差異。非目前來源的舊分期列另列缺件，不能補成新受試者。
原EMG貼點、同步、處理與MVC仍未驗；舊表只作附限制探索，不能提升正式%MVC或因果中介。

驗收：`unittest discover -s LabProject/non2run/tests -p 'test_asymmetry*.py' -v`；既有手指回歸見SYNTHETIC_REGRESSION。
CHECKS的M0與六種突變只改暫存副本；trace與IMPACT皆合成。不要重跑舊證據產生器覆寫baseline。
沒有修改其他repo、提交或push；KBjudge維持未決，學習需求留kb-drafts。
