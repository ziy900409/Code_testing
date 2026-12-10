# 標記與濾波診斷 · 事前規格

2026-12-09；來源：上層 IMPLEMENTATION_PLAN.md／PARAMETERS_PROPOSAL.json。對象為 subset_speed、filter_branches；先固定本規格及checks，再實作。
本單元只用純合成資料。實作層由已知答案、BA oracle、舊基準與突變判定；方法層維持PROVISIONAL，研究者status.judge留白。

## 1. 輸入、單位及輸出

| 符號 | 介面欄位 | 定義 |
|---|---|---|
| P、R | points(N,3,3)、residuals(N,3) | 完整三主標記；各自XYZ與有效性，原始C3D儲存座標 |
| lo、hi | raw_indices | 零起半開原樣本窗；不扣first_frame、不補值、不重採樣 |
| s | speed(L) | L=hi−lo−1；mm/s；第i格對應[lo+i,lo+i+1) |
| D | exposure_s | L/fs，不補最後位置後的尾端時間 |
| C | centroid_xy_mm | 同一原窗一次座標濾波後，指定兩或三主標記的等權XY質心 |

即使只用兩標記，三主標記仍須整窗有限、residual有限且非負；窗外缺失不影響。此診斷不得擴大主分析集合，不要求手指／M4。
subset只接受不同的0/1/2索引、長度2或3；全三點基準採原運算順序，並與既有marker_speed逐值相同。
座標先乘明示正length_to_mm，再一次SOS雙向濾波、取XY質心、前向差分乘原生fs。config['filter']明列order/cutoff_hz/padtype/padlen。
成功回傳COMPUTED_PROVISIONAL、speed、centroid_xy_mm、filtered_mm（全三點）、索引、fs、exposure、比例、subset、SOS及濾波設定；ndarray留給上層封存，不假裝JSON純量。
filter_branches接收具唯一id的設定陣列；每列含id/status/reason/result。僅合法設定因Nyquist／窗長不支援時回NOT_SUPPORTED／result=null；來源或設定非法一律ValueError，不能偽裝不支援。

## 2. 已知答案及工程容差

| 輸入 | 預期／來源 |
|---|---|
| 靜止、(3,4)等速、0.5慢速、Z移動 | 水平速度0、5、0.5、0；內部atol=1e−3，手算 |
| fs50/100/180/200/250與非零offset | L=hi−lo−1、D=L/fs、原始interval=[lo,hi−1)；整數完全相同 |
| 同一座標mm與m來源 | 換算後速度相同；atol=1e−8 |
| 時變XY及各濾波分支 | scipy.signal.filtfilt BA對照SOS；rtol=atol=1e−8 |
| 三點原窗20／150秒 | 舊marker_speed的speed、centroid與filtered逐值相同 |
| 窗外缺失、被排除標記窗內缺失 | 前者可算，後者即使兩點分支也拒絕 |
| 群質心為中心旋轉的剛體 | 三點質心不移動，兩點質心可移動；不能把差異全歸噪聲 |
| 六分支與低fs／短窗 | 順序與id保留；合法但不支援逐列保留；非法來源整體拒絕 |
| 濾波呼叫及來源不變 | 每成功分支一次sosfiltfilt；輸入arrays不變，沒有已濾波輸入通道 |

以上容差僅是工程判準，不是研究速度準確度或方法有效性的驗收值。輸出速度須有限非負，所有分支共同有效集合。

## 3. ⏰ 方法項與學習需求

| 決策 | 替代方案 | 影響實測 | 依賴概念 | status.judge | 判定 |
|---|---|---|---|---|---|
| 三點基準及兩點對照 | 固定三個leave-one-out | impact.json | rigid-body-cluster-tracking | null | 暫定 |
| 原濾波及六固定分支 | cutoff6/20、padding、padlen21 | impact.json／BA oracle | residual-analysis-cutoff | null | 暫定 |
| 前向速度、XY及D | 其他微分／分母須新規格 | checks.json | numerical-differentiation-noise | null | 暫定 |

學習需求留本專案：標記幾何／旋轉對質心的影響、濾波與邊界、速度／曝光單位。閱讀入口沿上層計畫及KB既有同名概念；不更新KB或代寫理解。
只有研究者能確認原追蹤處理歷史、配置外推及可接受誤差；缺這些資訊不阻止本單元純合成實作驗收。

## 4. 工程證據與交接

checks先對scratch暫存參考及其突變執行，再對正式程式與所有引用測試執行。M0、assertion failures、errors及exit分列；crash不算kill。
正式保存輸入、trace、oracle、impact、mutation與VERIFY；各證據用新目錄。不得更改舊程式、計畫、設定或其他工作中的檔案。
本單元不讀真實研究資料，不產生Score、p值或新研究指標，不選最穩定標記／濾波分支替換基準。
