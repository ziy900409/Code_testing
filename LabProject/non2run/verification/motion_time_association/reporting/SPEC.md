# 探索關聯呈現 · 事前規格

2026-12-10；只新增report module與本單元證據。沿root frozen SPEC/config與已凍結model輸出；不讀外部Score、不擬合、不改model／tests／原證據。
介面 `build_report(out,models,diagnostics,cohorts,sensitivity,manifest,c)->facts`；models可為list或dict(models=...)，cohorts可為dict(cells,audit)。只讀傳入物件及out內衍生結果；輸出繁中REPORT.md、REPORT.html、PNG/SVG、facts.json與相同report_facts.json、figure_manifest.json及effect/cohort summaries。

## 固定圖與資料契約

- baseline每endpoint各beta與partial_r圖，共六張；facet=該endpoint可用task×兩metrics，hittcount只兩Flick，不建立空任務面板。六T全部呈現COMMON_ALL_THRESHOLDS及AVAILABLE；沒有primaryT。
- beta用target metric_W的Bonferroni同時95%CI，原outcome／原metric單位；r只有點估計，不加CI。任務／metric各自y軸，不共用mm/s、fraction或rawScore尺度。
- 每panel六T×兩cohorts均記n_observations／n_subjects；不可估保留None，用reason代碼並附完整原因圖例，不畫0。全不可估仍產圖、明示NOT ESTIMABLE。
- stress每axis×endpoint各一圖，共九張；task×metric×兩cohort分開小圖。各T畫全部scenario可估partial_r的min–max設定範圍與median，註明不是CI；同axis的固定baseline scenario、同set_kind對照線分列。不是跨scenario獨立n。
- stress common全axis×T交集；available baseline若名單不同，不將線差稱純參數效應，另記same_recordings／added／removed；json/csv保留所有beta／r／cohort差，不新做Tpair推論。
- figure_manifest=list({id,title,png,svg,source_table,nonblank})；路徑相對out，source_table指向實存models.csv或sensitivity.csv。PNG像素變異與SVG內容非空必驗。
- facts由models重算：total_models、baseline_models、stress_models、counts[{scenario_axis,task,outcome,metric,family,status,count}]、estimated_counts_by_role、nonestimable_counts_by_role、family_fixed、method_status、researcher_status_judge、score_gate、independent_measurement_validated。不可估槽不縮家族，不數顯著格數或設定研究PASS。

## 報告與驗收

繁中限制完整列明：20/150秒動作窗不等於確認成績時長、無因果／aim能力結論、沒有獨立速度／片段真值且未validated、小G CR1近似、bounded accuracy／count線性與越界預測、cohort／missingness、fs與instrument共變、stress非獨立n、無三時間段表現模型。
明記Score主／accuracy及原欄名hittcount輔、兩固定96/144家族、兩cohorts並列、PROVISIONAL／judge=null、舊Score gate未改、研究者最後保留判定留白。
驗收使用純合成固定6480模型（可全NOT_ESTIMABLE）；確認15圖、facet數、T／cohort／原因、facts可重算、所有HTML/Markdown本地links存在、PNG非空、SVG標籤、嚴格JSON，保留None而非0。另以合成可估格驗beta同時CI及r點估計資料綁定。
圖形為呈現層工程驗收，不升級方法judge；任何真實輸出僅由root在private研究階段呼叫。

```mermaid
flowchart LR
  accTitle: 探索關聯報告資料綁定
  accDescr: 完整固定模型表生成圖與可重算facts；所有數值沿既有結果，不重新擬合。
  A[6480固定模型與cohort表] --> B[baseline六T與stress設定範圍]
  A --> C[分組counts與完整effect表]
  B --> D[繁中HTML和Markdown及15圖]
  C --> D
```
