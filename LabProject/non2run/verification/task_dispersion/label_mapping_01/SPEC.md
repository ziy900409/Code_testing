# Vicon 原生 label mapping · 增量規格

2026-12-01；初版 runner／tests bytes 保存 baseline/，原 CHECKS／trace 與 dispersion_preflight_20261201_01 保留。
重現：初版唯一名後綴只識別 M2／R.M.Finger1，因此 Vicon 原生欄名無法對應；不把 reader 的缺映射原因當作實際缺標記。
來源為固定候選 `2ec841e:LabProject/function/gen_function_001.py` module vicon2cortex literal（15行）與 read_c3d 命名 loop（87行）：MOS2→M2、RMD1→R.M.Finger1。只新增此明示白名單，不執行歷史函式，不做模糊／substring 替換。
Vicon 支援原生或已轉名的精確 nominal 名，各 role 必須唯一；Cortex 保持原 nominal 名。兩份候選同時存在仍拒絕，不自行選一個。
方法與數學不變：20秒、原 fs、先截再低通、M2−finger、XY、5.99報告面積／2.45畫圖、原統計規則保持。這是 reader 欄名對應缺口修正，不是改訊號或參數來接近舊值。
已知答案：合成 C3D labels MOS2／RMD1 對應 indices=[0,1]，保存原 label、不改 header；既有 nominal fixture 同樣通過。漏映射／角色交換的暫存 mutation 必被 assertion 揭露。
重試採新 preflight 階段，明示先前 seal；不追加舊檔。reader／測試重驗 M0 與新增錯誤，原計算 trace 逐 bytes 不變。
因果判定限初版 reader 遺漏固定候選 mapping；尚不證明當年實際產出版本、貼點、所有檔案與統計完整性。新／舊科學方法 judge 不變。
