# 本輪學習需求（不代寫理解）

KB origin/main於本輪fetch後唯讀。既有residual-analysis-cutoff judge=null；以下其餘概念未建立。
KB queue只收NTSU檢核，本專案需求留此，不新增KB分支或寫入別的專案。

| concept | 為何需要 | 卡住的方法項 | 閱讀入口 |
|---|---|---|---|
| marker-segment-angle | 四標記角與純外展的區別、貼點影響 | M1 | 本輪SPEC及貼點原紀錄（尚缺） |
| residual-analysis-cutoff | 濾波與邊界設定適切性 | M2 | KB既有reading guide |
| repeated-measures-association | 人內/人間估計不同問題 | S1 | 統計SPEC、within/pooled合成impact |
| mixed-model-small-sample-inference | REML/Wald小群組CI限制 | S2 | statsmodels MixedLM文件、profile oracle；專家判定未取得 |
| confounding-vs-conditioning | 產品調整改變estimand | S3 | 本輪兩模型SPEC；不以結果代替因果設計 |

未填寫任何explain/judge/predict，沒有新的human-verified主張。
