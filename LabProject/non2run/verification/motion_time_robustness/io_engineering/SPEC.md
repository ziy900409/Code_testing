# 整合工程閘門 · 事前規格

2026-12-09；承接 ../SPEC_IO.md。只使用合成資料，不判研究有效性。
本檔先於 engineering 聚合器實作固定；IO 實作既有，採 retrospective mutation。

## 已知答案及拒絕條件

| 輸入 | 預期 | 依據 |
|---|---|---|
| 三單元目前 code SHA 相符、M0 全通過、每個 mutant 有 assertion 且零 error | 可聚合工程證據 | 固定閘門定義 |
| 任一 code SHA 不符、測試崩潰或 mutant 存活 | 拒絕 PASS | 不將例外當成功攔截 |
| 五個來源中僅 delivery seal 改錯 | 拒絕來源 | 固定 seal |
| 合成快取 lo=13；11格 packbits | lo=13；n=11，offset=13；解包前11格相同 | 手算 |
| Score gate OPEN | 拒絕設定 | 本輪不執行成績關聯 |
| freeze 輸出 | 必含目前測試及其 code_version hash | 可重播來源完整性 |
| 無 smoke | READY_FOR_SYNTHETIC_INTEGRATION | 不假報整合成功 |
| smoke PASS、每步exit0、sealed新6stage、frozen_validation=true、sources皆目前SHA | 可標 PASS_MOTION_TIME_ROBUSTNESS_ENGINEERING | 外部整合檢核 |

## 執行及輸出

介面 engineering(output)->exit int；只建立新目錄。保存 fresh direct checks/repository tests、rootIO M0/五類 mutants、三單元 immutable mutation摘要、sources及seal。
sources為UNIT相對path→SHA，包含所有新 robustness code/tests、設定、規格及合成fixture；生成的JSON證據不納入自我hash。
三單元 mutations 明確重用，不稱本輪重新注入；目前程式 hash 必須相同。錯分母及SD集合重用 masks/summaries 已執行突變。
scratch 只含通用程式與合成案例。assertion_failures、errors、exit_code分欄；errors>0絕不算kill。
原始資料不接觸；研究適用性PROVISIONAL，researcher_status_judge=null。

## 方法及研究者判定

| 項目 | 工程規則 | 方法判定 |
|---|---|---|
| 工程PASS | 僅計算及保存正確性 | 不提升方法有效性 |
| 獨立參考 | 未建立 | 仍PROVISIONAL |
| Score | CLOSED_METHOD_ROBUSTNESS_ONLY | 未評估 |

研究者 status.judge：留白。
