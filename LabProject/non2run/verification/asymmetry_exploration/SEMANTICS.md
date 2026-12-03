# EMG欄位語意覆核

全批角度計算進行期間，靜態追查既有候選發現初版探索的兩個EMG標籤不夠準確。
初版程式的統計數值不受標籤更正影響；交付使用獨立新報告目錄，原分析封存保持不變。

| 工作表 | 初版暫用標籤 | 來源支持的標籤 | 限制 |
|---|---|---|---|
| MedFreq | median_frequency | median_frequency_slope | 候選median_frquency回傳slope_data；自變數為資料列索引，不能直接稱Hz/秒 |
| iMVCslope | frequency_slope | amplitude_slope | 候選iMVC_plot回傳振幅趨勢slope_data；自變數為資料列索引，不能稱頻率斜率 |

固定候選2ec841e的non3run_LargeFlick.py將all_slope_data寫入MedFreq、all_emg_slope_data寫入iMVCslope。
目前工作樹non2run_SmallFlick_main.py:439–500有同一來源鏈；EMG_function.py:810與880可定位linregress。
靜態候選來源支持欄位意義；不能證明歷史每本工作簿當年實際執行環境或同步／處理窗。
負的頻率／振幅趨勢斜率不是負的EMG振幅。更正只移除此種誤flag，極端值與負振幅flag仍保留。
不把斜率符號直接當疲勞診斷，不重新命名為正式生理機制。
交付器逐一驗證所有模型JSON的數字序列、表現CSV與角度圖bytes不變。
