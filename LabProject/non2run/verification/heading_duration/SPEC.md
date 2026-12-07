# 可變窗 heading · 事前規格

介面 heading_window(points,residuals,fs,start_1based,seconds)、analyse_heading_window(window,length_to_mm=1)。標記順序 M1、M2、M3、R.M.Finger1。

| 項目 | 固定判準 |
|---|---|
| 窗 | 僅 20／150 秒；start−1，完整半開區間；不足拒絕，不扣 first_frame |
| 有效性 | 四標記整窗有限、residual≥0；窗外無效不影響；不補值 |
| 前處理 | 先取窗，再沿既驗 FILTER 作逐座標 sosfiltfilt；不重採樣 |
| 座標 | M2−Finger，三滑鼠標記水平最小平方 yaw，轉回首幀 heading；不驗 plane |
| 單位 | 明示正長度比例，mm 座標；面積比例平方 |
| 面積 | 5.99π√det(sample covariance)，ddof=1；radius_factor=2.45 另存；退化 covariance 沿既驗 kernel 拒絕 |
| 相容性 | 20 秒 filtered／theta／xy／area 與舊流程 rtol=atol=1e−9 |
| 獨立核對 | BA filtfilt、逐幀 2D SVD yaw、手算 covariance determinant；150 秒 indices／樣本數 |
| 合成 | 四角 covariance diag(4/3)、面積 5.99π×4/3；yaw 還原、共同平移／固定 yaw、長度×10→面積×100 |

方法 PROVISIONAL；純 heading 允許 plane 共線但水平 heading 可辨識的幾何。未知追蹤誤差不設同批數值極值門檻。
