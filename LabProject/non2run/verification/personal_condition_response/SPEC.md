# 個人條件反應 · 新增量事前規格

2026-12-07；依本輪研究者計算契約。沿用四任務已封存主分析，不取 M2 重建支線。方法狀態 PROVISIONAL，不提升 status.judge。

## 介面與符號

`personal_condition_response.prepare(records, jobs)` 核對錄製及來源；`calculate(prepared, expected)` 回傳逐筆稽核、條件摘要、個人差值與受試者等權摘要。
Δx=mean_B(x)−mean_C(x)；Δy=mean_B(Score)−mean_C(Score)。x 為 heading_area（mm²）或 mr_angle_sd（度）；Score 為原單位。
每一任務×指標×C（I／DA／HS）獨立；每人的條件平均只使用 Score 與 x 同時有效且來源相符的同一批錄製。
先試次等權平均，再受試者等權描述。capture 僅做既驗來源配對，不建立跨條件時間配對。
主描述用可用試次；完整敏感度要求兩條件共同有效錄製數皆恰等於已確認預期次數。
sample SD 使用 ddof=1，n<2 回傳 null；不產生個人差值 CI、相關檢定、回歸線或 pooled contrasts。

## 已知答案及可鑑別驗收

| 輸入／故障 | 必須結果 | 判準來源 |
|---|---|---|
| B 動作 10、14；C 3；Score B 100、140，C 70 | Δx=9、ΔScore=50；n_B=2、n_C=1 | 手算 |
| A 有三次且 ΔScore=10；B 一次且 ΔScore=40 | 群體平均 ΔScore=25，不按錄製加權 | 手算 |
| 一筆 Score 有效、動作缺失；另一筆相反 | 不分別平均後湊成一對 | 手列共同集合 |
| 只缺 heading 或只缺 I | 角度及 DA／HS 集合不受連帶裁減 | 手列集合 |
| 同鍵／job／實體錄製／Score cell 重複，或來源／窗衝突 | 衝突全部隔離；其他鍵保留；原值及理由存稽核 | 唯一來源契約 |
| B 3次 C 2次；另有 B 3次 C 3次 | 主描述兩人；完整敏感度一人 | 已確認預期次數 |
| 單次與 10、20、30 | SD null 與 10；不填0、不畫個人 CI | 手算 sample SD |
| B／C 的 capture 編號不同、列順序重排 | 可用差值不變，不按 capture 相等篩選 | 研究者契約 |

合成驗收先在 throwaway 參考及其錯誤版本執行；正式實作再做 M0 及方向、加權、共同集合、全域缺失、重複鍵、完整門檻、ddof 突變。assertion、error、exit 分開；crash 不計攔截。

## 合理範圍與方法項

| 輸出／決策 | 合理範圍或替代 | 依據／狀態 |
|---|---|---|
| 有效原始動作 | 有限且非負；差值可正可負；Score 有限，不自訂高分界 | 沿既驗數值定義；無資料導出門檻 |
| 差值 | 有限、恰為兩個同集合條件均值之差 | 代數恆等驗收 |
| SD | 非負或 n<2 時 null | sample SD 定義 |
| 共同錄製及各自集合 | 替代：分別平均／全域完整案例 | 研究者明確指定；方法維持 PROVISIONAL；合成 impact |
| 可用試次主描述、完整試次敏感度 | 替代：僅完整者 | 研究者明確指定；方法維持 PROVISIONAL；真實集合差只存研究區 |
| 描述個人條件反應 | 替代：人內斜率、相關推論 | 本輪不採替代；不可冒稱同一估計量 |

學習需求留本專案：條件平均差的估計對象、共同集合選擇偏差、少試次量測誤差、差值與人內斜率的差別；無經研究者判定之 judge 證據，不代填核可。

## 來源、獨立核對與交付

從唯一 PASS_FOUR_TASK_DELIVERY 的 references 固定 seal 定位；驗證 report／validation 的 PASS 與 report seal，以及 numeric_reuse 與 preflight seal。逐檔核對沿用數值與來源。
獨立 oracle 不呼叫正式聚合函式：以標準函式庫 statistics 及逐項來源枚舉重算集合、兩條件均值／SD、個人差值及受試者等權摘要；原 Score cells 另以 openpyxl 重讀。
真實身分、來源路徑、數值、圖、報告及版本清單只寫研究根下新的 6.Reproducibility 階段；每階段保留 INCOMPLETE 直到驗收並 seal。
新增繁中 HTML、PNG／SVG、逐試次分布、JSON／CSV 計算表、每圖名單、來源／方法／限制、獨立驗證、快照與 RUN.ps1。既有 SPEC／VERIFY、來源及封存不得覆寫。
圖中每點一人，x=Δ動作，y=ΔScore；兩軸零線。每任務／指標並列三對比，主描述及完整敏感度皆明示 n。
逐試次圖按人／條件顯示共同集合原點、均值與 n，不繪跨條件試次連線；差值正負不作穩定個人分類，動作增減無優劣預設。

```mermaid
flowchart LR
  accTitle: 個人條件反應資料流程
  accDescr: 固定封存來源經逐錄製核對後，各自共同集合形成每人兩條件平均差，再描述並獨立核對。
  A[PASS 與固定 seal] --> B[來源及唯一鍵核對]
  B --> C[各任務指標對比共同集合]
  C --> D[每人條件均值與差值]
  D --> E[可用試次與完整敏感度]
  E --> F[圖表與獨立重算封存]
```
