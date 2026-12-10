# 錄製層級穩健性彙整 · 事前規格

2026-12-09；來源：上層 IMPLEMENTATION_PLAN.md／PARAMETERS_PROPOSAL.json；程式基線3633099。本單元只含純合成資料與通用程式。
介面：near_threshold、repeatability、compare_recordings、time_bins。方法PROVISIONAL；status.judge不代填，研究用途判定與工程驗收分開。

## 1. 固定契約

| 決策 | 固定政策 |
|---|---|
| 近門檻 | 全速度區間為分母；閉帶[T(1−r),T(1+r)]；等於T另計；帶寬不是誤差界 |
| 錄製單位 | 每列為唯一job_id×T；只讀subject/task/condition/system/fs與兩候選值、狀態／原因；忽略Score及其他舊指標 |
| 分組 | subject×task×condition×system；同組混合fs拒絕而不混合；重複job×T及跨T身分/fs衝突拒絕 |
| 可估集合 | 每metric獨立；available使用當T有限值；common要求該job在全部設定T均可估；母集合與排除名單始終保留 |
| 統計 | 每錄製等權；n≥2才sample SD(ddof=1)；單次／無值不填0；配對共享錄製不作獨立n |
| 排序 | 同組job對×所有T配對×metric；差為job_b−job_a；精確正負／相等，None不作0；不估相關係數／p／ICC |
| 時間窗 | floor(k*n/bins)；使用傳入global mask切片，不重新分段或濾波；n是速度區間數，曝光n/fs |
| 空窗 | 指標null、EMPTY_TIME_BIN；counts為0；所有時間與低速數守恆；局部median不平均成global median |

## 2. 計畫中的已知答案

| 輸入 | 預期 | 來源 |
|---|---|---|
| v=[4,5,6,8]、T5、r.2 | 近帶3/4、等T1、曝光4/fs | 手算 |
| v=[4,5,6,8]、T5、r.1 | 近帶1/4，不能只在移動集合計算 | 手算 |
| 重複速度10/20/30 | mean20、sample SD10、3錄製而非3獨立配對 | statistics／手算 |
| 單次／全缺失 | sample SD=null；原因NO_REPEATS／NO_VALUES | 規格 |
| 某job在一T中位數缺失 | available仍保留其他T；common全T排除此job | 手列集合 |
| 兩job差由+1變−1 | ORDER_REVERSED；相等與不可估另外列 | 手算 |
| n=10、offset13、三等分 | raw範圍[13,16)、[16,19)、[19,23) | 整數手算 |
| global mask標移動且速度0 | 切窗仍移動、median0，不自行重分段 | 規格 |

## 3. 合理範圍與工程門檻

比例∈[0,1]、速度與sample SD有限非負；低速時間及曝光守恆；索引、counts、可估名單完全相符；純量數值atol=1e−10。
研究上的可接受變異、最低有意義差異及保留判準仍null；不能把本工程容差作方法有效性標準。
SPEC_REFERENCE僅證近門檻／切窗／簡單SD契約的暫存參考鑑別，不聲稱整條來源、分組與輸出均有獨立參考實作。

## 4. 方法項與學習需求

| 決策 | 替代方案 | 影響 | 依賴概念 | judge | 判定 |
|---|---|---|---|---|---|
| 閉帶與固定r | 其他固定帶寬 | impact輸出 | 內部穩健性與有效性 | 未取得 | 暫定 |
| common全T集合 | 每T available | 缺值與SD名單 | 可估集合與選擇 | 未取得 | 暫定 |
| 等權sample SD | 以影格／配對當n | checks與mutation | 重複性與變異 | 未取得 | 暫定 |
| global mask切窗 | 小窗重新套規則 | impact輸出 | 時間分母與片段規則 | 未取得 | 暫定 |

只有研究者能確認變異是否足以影響研究解讀；本單元不需要新增實驗事實即可完成描述計算。學習需求留本專案，不修改KB或理解狀態。
交付：原SPEC、合成inputs/checks、reference鑑別、production、M0／突變、trace、impact及VERIFY；所有新增實驗數值與資料人物均禁止放入本單元。
