# GridShot 150 秒 EMG 疲勞斜率（JASA）單元說明

本目錄保存 GridShot 150 秒肌電疲勞斜率（JASA）探索支線的事前規格、交接與後續純合成工程驗收文件。

## 文件入口

- [HANDOFF.md](HANDOFF.md)：目前完成範圍（工程實作與純合成驗收 `PASS_SYNTHETIC`、真實分析待執行）、接續指令與工作樹邊界。
- [SPEC.md](SPEC.md)：Vicon + Cortex 十二人一致事前規格（時間契約、缺口與延伸零值遮罩、分段帶通與系統特定陷波、純淨 1 秒 Welch 子段、滑鼠質心速度斜率協變量、固定家族 F1/F2、7 項敏感度與合成驗收條件）。
- [VERIFY.md](VERIFY.md)、[CHECKS.json](CHECKS.json)、[MUTATION.json](MUTATION.json)：純合成單元測試（26/26）、獨立 Oracle（5/5）與 M0 + 6/6 突變測試驗收證據。
- 通用工具：`tools/gridshot_jasa_signal.py`、`gridshot_jasa_kinematics.py`、`gridshot_jasa_stats.py`、`gridshot_jasa_report.py`、`gridshot_jasa_run.py`、`gridshot_jasa_validate.py`。

## 環境與資料治理

- 執行環境沿用 `LabProject/non2run/.venv-analysis`；不安裝或升級依賴，不呼叫歷史主程式。
- 本程式庫僅存放規格、通用工具與純合成測試／驗收證據；嚴禁寫入真實受試者代號、來源檔名、逐試次缺口明細、科學數值或真實執行例外。
- 全部真實預檢、分析輸出、圖表、繁中報告與獨立驗證均須寫入研究資料根目錄 `6.Reproducibility/` 下新建立之唯一封存目錄，並於前後核對輸入與既有封存雜湊。
- 本支線屬事後探索（`PROVISIONAL`），不取代既有交付，亦不直接作為對外確認性行銷實證。
