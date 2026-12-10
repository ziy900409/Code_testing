# 封存後獨立重算規格

本單元先固定驗收，再實作。輸入只接受明指路徑及 SHA256 seal 的 primary / secondary 報告；保留上游完整母集合、原不可估列、原生 fs、原始索引及單位。工程通過只表示封存與計算一致，方法仍為 PROVISIONAL；不填研究者 judge，不估計任何新的 Score 關聯。

獨立核對使用 Python scalar 比較、逐段規則、statistics.median / stdev、逐 interval segment labels 組圖。不得呼叫 production 分段、彙整或圖演算法作唯一 oracle。BA filtfilt 與先質心後濾波為 secondary raw branch 的交叉實作；共用 point_data 僅負責 C3D 解碼，這一相依限制須保留。連續速度只採工程比對容忍度 rtol=atol=1e-8，不能宣稱方法有效性。

驗收包括完整母集合，非零 offset，N-1 曝光，NPZ 軸與 packed padding，6 個基準、96 個 grid 與18個 stage，90個同 T 規則比較，15個 T 比較，全圖節點邊及 component，閉帶近 T，available/common 重複 SD、pair 非獨立註記、排序、3 bins 曝光守恆。圖必須非空、PNG/SVG 檔頭正確且報告連結可解；before/after source snapshot、固定上游 seal 與報告 seal 前後核對。

secondary 每個可用錄製核對三個 marker-pair 與全部 filter 分支的原始座標重算、儲存速度、literal masks、兩原指標與基準差。unsupported 必須保留理由，不能替換配置。literal classification 直接作用於已存 production speed，以免 BA/SOS 浮點差跨門檻被錯認為邏輯錯誤。

合成驗收需獨立已知答案，M0 通過；突變需分開記 assertion failures / errors / exit code，崩潰不算攔截。實際研究資料由 root 另行執行；本規格及 repo 內證據只用合成資料。輸出 checks.json、inputs_after.json，run 狀態 PASS_MOTION_TIME_ROBUSTNESS_POSTSEAL，delivery 明指兩報告及兩驗證 seal。缺失資訊不得補0。

status.judge: null
method_status: PROVISIONAL
