# accuracy／hittcount · 已交付次要探索

更新：2026-12-03（Europe/Amsterdam）。本檔只記工程完成範圍、研究者定義與續接規則；受試者識別、科學數值、實際有效集合、真實例外、階段路徑與seal維持只在研究根目錄。

## 已完成與研究地位

- 已實際完成四任務各自的來源／cell串接、端點獨立集合、A夾角關聯、C控制夾角與條件後的單肌群EMG關聯、診斷、逐人移除及固定敏感度。
- 主模型為個人固定截距、條件B參考、各有效集合重新人內置中、受試者群聚CR1／t(G−1)。人間描述另列，試次不視為獨立人。A家族固定6項、C固定18項；不可估者不縮小家族。
- accuracy主效果使用百分點，hittcount主效果使用擊殺數差。擊殺數另做Poisson log-mean QMLE敏感度，沒有offset；比值指錄製擊殺數均值比，非命中率或每秒率。
- 交付包含逐錄製及肌群整合表、各分析子集、排除／未匹配／串接稽核、全部係數與covariance、診斷／敏感度／個人均值、PNG／SVG及繁中HTML。主模型均可估，部分少人數儀器分層敏感度不可估，逐項狀態保留。
- Score保留主要結果，本輪明列看過Score後才展開的次要探索；不把Score、accuracy與hittcount視為三份獨立佐證，不作因果中介，不以顯著／不顯著差別推論端點效果不同。

## 已確認與未決事實

研究者在新關聯結果前確認：四任務accuracy＝100×擊殺數／開槍數，皆以百分比儲存；原欄名hittcount＝擊殺數。保留原始名稱及SamllFlick等原分頁值，別名沿既驗規則。accuracy數值較高表示該比值較高，hittcount較高表示錄製擊殺數較多，不代替綜合表現或單位時間率。

原始逐筆開槍總數與實際計分起迄仍未取得，不從四捨五入的accuracy與hittcount反推分母；分析窗不是計分時長。預檢的歷史未決字典不覆寫，正式交付的`researcher_supplement.json`、`endpoint_dictionary.json`及SPEC補充記錄其後在關聯結果前取得的確認。

正式MVC未建立，RMS／B參考不是%MVC；Cortex延遲／漂移無紀錄。儀器、個人與批次不可完全分離；同批B對照排序選出的候選肌群保持探索性，小群組推論與條件調整後剩餘角度支撐仍有限制。方法judge維持provisional，實作PASS不授予方法核可。

## 來源重用與封存定位

不按日期、序號或整個前綴選版本。從已交付報告或研究區列出的獨立驗證開始：

1. 獨立驗證`run.json.status=PASS`，其`report/report_seal_sha256`固定指向最終交付；逐檔驗`FINAL_HASHES.json`。讀`checks.json`、`model_replay.json`及`VERIFY.md`，不要把INCOMPLETE當成功來源。
2. 最終交付`run.json.status=PASS_SECONDARY_EXPLORATORY_REPORT`；`source_chain.json`按role引用原Score分析／出版／獨立驗證、角度、原始EMG、條件對照及來源稽核，核對seal與run狀態。
3. 本輪角度、十二人一致原始RMS、各人任務肌群B參考、既定候選排序及錄製母集合沿已驗來源直接重用，沒有再處理原訊號。Score與端點無關的角度—EMG表／圖原樣保存於`reused_score_B/`，`reuse_audit.json`逐檔核對。
4. `publication_provenance.json`記錄完成數值／圖檔但未封存的候選產物及全檔雜湊；候選不是已驗上游。最終交付重新驗原始cell、獨立集合、主模型與計數敏感度、正式來源，才接受逐bytes複製的表／圖。原候選保持INCOMPLETE，未續寫或改成功。
5. `numeric_code/`及`numeric_code_version.json`保存數值計算時程式；`code/`與`code_version.json`保存最終交付時程式／環境。不要因提交HEAD較新就改寫執行版本，也不要把環境資源快照當成科學表格。
6. `inputs_before/after.json`保存本輪前後來源快照；`source_revision_audit.json`重新核對當前成績bytes與全部原cell/value/type/cache/location，不直接延用前輪結論。只有指定成績的exact-cell例外，其他來源不放寬。

實際方向、效果量、區間、有效人數／筆數、Score比較與穩健性結論以研究區`REPORT.html`、`model_summary.csv`、`Score_comparison_descriptive.csv`、`leave_one_subject_out.csv`及`sensitivity.csv`為準，不將這些科學數值抄進repo。

## 執行驗收與續作

八項新增合成測試與十項沿用測試通過；新增M0及五種突變、沿用M0及六種突變均以assertion揭露且無errors，crash不當kill。已知答案、獨立statsmodels OLS／GLM、scipy計數score求解、端點缺失互不影響、試次型態／粒度、置中與單位轉換皆有執行證據。

最終交付22項產物驗收全通過；封存後獨立驗證38項全通過，另保存純合成逐行trace與目視檢查圖檔的hash。中文字、負號、下標、PNG／SVG、HTML最終連結、來源前後及舊封存不變均已核對；具體量測與真實失敗紀錄只在研究區。

入口與完整指令見[README](README.md)，新科學計算或方法修改前先讀[SPEC](SPEC.md)。只使用既有`.venv-analysis`，不重跑舊證據產生器。續接先讀封存與未決項，不重做本輪已完成的訊號／統計；新定義、原始分母、計分時長、MVC或同步證據到位時另訂增量規格及全新階段，不覆寫任何成功或INCOMPLETE。

本輪提交只涵蓋accuracy／hittcount程式、合成測試、規格與進度／交接文件。既有未追蹤的EMG來源完整性程式／測試／verification另屬其他工作，保留且不納入；不push。
