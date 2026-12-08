# 動作時間結構 · 既有工具盤點

本檔只記工程介面與沿用界線；真實來源、靜態候選、有效集合及數字只留研究區新階段。

| 既有項目 | 本輪使用 | 不重做的部分 |
|---|---|---|
| performance_four_tasks/HANDOFF、SPEC、設定 | 四任務、來源鏈、固定家族及方法狀態 | 舊主分析、既有缺失與M2敏感度 |
| performance_motion_sources.point_data | 唯讀原生C3D、標籤、fs、單位與packed validity | 不將packed第四座標當誤差量級 |
| heading_duration.heading_window | 核對20/150秒、start−1半開窗政策 | 不把四標記有效性套到三滑鼠標記群 |
| heading_duration.analyse_heading_window | 沿用既有heading_area的定義與固定摘要 | 不讀舊filtered再濾波；不重估手指相對面積 |
| filtering.butter_sos／zero_phase | 核對既定二階、cutoff、odd與padlen=9 | 新速度只對原始窗濾一次 |
| timing.SampleAxis／interval | 沿用原生樣本軸及半開窗規則 | 不以first_frame修正既定staging索引 |
| performance_occlusion／heading_analysis.rigid_fill | 盤點M2重建是既有獨立敏感度 | 主時間結構不補值、不重建M2 |
| mouse_frame_dispersion.heading_angles | 核對heading定義與水平座標 | 不把heading或plane幾何當速度分段 |
| segment_frames.py | 解剖體節座標軸工具 | 它不是時間片段分割器 |
| performance_motion.fit_association／svd_cluster_estimate | 合成資料重驗FE、條件、人內置中、CR1/t(G−1)、家族8 | 真實Score閘門未開 |
| 既有source_manifest、recordings與封存後PASS | 使用原選定錄製母集合與既有heading有效性 | 不按日期挑版本、不裁成相同標記集合 |

新增時間分段明確稱為標記群質心速度，不稱游標速度。靜態檔名及剛性距離都未提供獨立的共同平移誤差上界；剛性控制不能代表手指皮膚全部誤差。
