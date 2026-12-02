# 本輪交接


## 中指–無名指 M–R 定義更正與內部簡報（2026-12-02）

本節更新本專案當前研究量：研究者明確更正為R.M.Finger2−R.M.Finger1與R.R.Finger2−R.R.Finger1的3D夾角。舊I–M結果/程式/證據/成功與INCOMPLETE均保留歷史，不改名冒充M–R；看過舊結果後同資料再分析，不稱獨立驗證。
新單元 `verification/finger_mr_score` 的SPEC/分單元VERIFY/trace/impact/M0/mutation為本輪驗收；native mapping由固定2ec841e literal核對為RMD1/RMD2/RRG1/RRG2，逐錄製唯一解析，未猜RRD或回退I標記。
入口 `tools/finger_mr_score_run.py preflight|run|verify`；重新預檢全部MR四標記，不沿用IM有效性。原正式20秒start−1、截窗後濾波、向量角mean/timeSD、試次等權/同一有效Score集合及統計方法不變。
研究封存依序為 `finger_mr_score_preflight_20261202_01`、`finger_mr_score_analysis_20261202_01`、`finger_mr_score_verify_20261202_01`。固定來源代表獨立核對先於全批，全部成功試次原C3D/BA/scalar核對及代表/批次逐bytes一致；Decimal/REML profile/GLS/ANOVA/CI另驗。
內部簡報入口為研究root `6.Reproducibility/finger_mr_score_briefing_20261202_01/REPORT.html`：三張16:9繁中主圖、逐人及模型診斷附圖、300dpi PNG與向量PDF、speaker_notes與完整可追溯資料連結。一般95%、CM人內95%、Bonferroni家族同時95%CI清楚區分，不畫個別預測帶或依p值加挑選。
新cohort_sets從全部來源名冊列INCLUDED/EXCLUDED，整人缺Score也明列，修復舊排除JSON漏列；所有n由實際集合產生，沒有固定12群組文字。新報告取代舊定義的當前解讀，但不覆寫舊封存。
主/敏感度/次要保留REML/BFGS/Wald與三項/六項Bonferroni設定；失敗狀態照實，KB judge未提升。角度非純外展、Score起訖/算法、缺失、小群組CI、系統/貼點及非因果限制保留。
Heading按新有效配對集合連同source SHA/原窗之封存primary。EMG/MVC同來源儲存QC引用原封存，貼點、同步/延遲/漂移、正式RMS與分母仍未決，不產正式RMS/%MVC；不阻擋MR支線。
沿用既有分析環境與已安裝字型，不安裝更新、不執行歷史driver、不聯絡第三方。合成圖初版兩個工程失敗與最終成功版保留；真實數值/識別/例外/圖僅存研究root。
只commit本輪bytes、不push，原staged/unstaged保留；舊科學單元/證據未改未重跑產生器，來源、新舊seal、UTF-8、資料隔離、index與commit bytes另驗。重跑要新階段，先讀本節及本輪SPEC/VERIFY/研究REPORT。
