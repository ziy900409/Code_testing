# 真實單試次與全批獨立核對 · 事前契約

先於真實計算固定；兩任務×兩系統各取一個來源完整候選，保留舊 timing selection 中同任務可用來源，否則依來源路徑字典序，不依訊號品質選樣。
代表試次成功後在獨立新子階段重讀 C3D 原來源，以原標記 indices、原始 residual、起點／20秒原 indices 核對 NPZ，不使用 pipeline 計算函式作唯一 oracle。
濾波用 SciPy BA butter／filtfilt 同參數獨立核對 SOS 結果，沿既有 filtering 判準 atol=1e-8／rtol=1e-9（來源長度單位）。
面積由封存 xy 的 scalar covariance sums 獨立求 determinant，核對 5.99*pi*sqrt(det)；一般面積判準 atol=1e-10／rtol=1e-9，先定不按舊 Excel 或觀測結果調整。
檢查 plotted vertices／幾何面積與 2.45²、報告面積5.99分列；每個原來源與輸出 hash、工作數量／身分／兩套 trial 標籤維持。
單試次與全批同來源的 metric 及每步 NPZ arrays 要一致。全批每筆來源重讀／BA oracle核對後，個體條件 mean 以 Decimal 重算，raw ANOVA F／df 以 statsmodels AnovaRM，配對 t／p 以 scipy ttest_1samp 獨立核對。
統計採固定完整集合，不以排除失敗來源得到十二人成功；獨立核對失敗時保留 INCOMPLETE／原因，不重簽成成功。方法限制／假設診斷與重現數值分列。
