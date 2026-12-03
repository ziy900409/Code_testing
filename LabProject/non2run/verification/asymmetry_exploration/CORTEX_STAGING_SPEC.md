# Cortex分期表增量規格

研究者指定0327工作簿，確認分頁名稱就是All_Score的受試者名稱。
本輪先建立分頁→唯一錄製來源身分的對照，禁止以C3D檔名前綴推測成績身分。
保留原分頁、cell、Motion_File_C3D、Task、Mouse、Trial、start、EMG_File與capture_trial。
分期表對應來源必須唯一；同頁跨來源、同來源跨頁、重複錄製／分期key拒絕。
分期表內不在目前來源清單的舊錄製保留缺件列；四個既有Cortex來源對象都須有唯一分頁依據。
不在成績表中的分頁與非任務列保留排除紀錄，不納入研究對象。

角度階段與成績配對政策分離：明確來源／起點／窗可先計算，Score保持未連接。
舊角度只在原motion SHA、MR定義、filter、原索引、窗長與來源身分都一致時重用。
重用者另外從封存signal的角度array核對mean／SD；新來源沿用原C3D／BA atan2獨立核對。
所有來源前後hash不變、舊seal不變；原成功與INCOMPLETE不動，新階段另封存。

成績配對使用分頁受試者＋Task＋Mouse＋明示trial政策，不按列順序配對。
GridShot每人每條件只有唯一任務，使用分期表Trial連Score，保留補錄檔名差異。
LargeFlick／SmallTrack B條件的capture 1,2,3與staging 2,3,4有固定差異；研究者本輪已確認Score對應檔名1,2,3，staging原值保留。
capture政策：此兩任務以檔名capture編號連Score；staging原值保留，差異不再自動拒絕。
staging政策：以分期表Trial連Score，未連接Score／錄製明列，不移位、不補分數。
若研究者選擇尚未確定，並列兩政策的敏感度，不以顯著性挑主結果。

其他角度、統計、完整四條件、有效試次等權與多重比較方法全部不變；不新增因果聲稱。
新舊EMG完整有效試次集合及所有數值若一致，重用原EMG模型與oracle證據，不重做無關模型。
只有EMG輸入集合／數值改變才重算，仍用同一政策與固定160比較家族。

合成驗收：分頁身分與檔名前綴不同、兩trial政策、GridShot補錄、打亂列、重複key、跨頁來源、起點不合格。
真實資料、對照、數值與例外只存研究root；本文件與測試不含受試者數據。
