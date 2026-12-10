# 退役來源快照打包 · 增量規格

2026-12-09；承接../SPEC_IO_03.md；舊來源封存與失敗log不改寫。
現行測試、fixtures及其hash仍須完整複製；只省略已seal且不參與執行的evidence_*_source目錄。
code_version.omitted_nonruntime_archives必須列原目錄相對path及FINAL_HASHES.json的SHA。
rootIO scratch另建最小純文字來源封存，避免長路徑本身成為突變結果。
第七個root突變移除退役來源排除規則，須由assertFalse直接攔截；errors或路徑崩潰不算kill。
正式工程共52個相同kernel舊突變明列重用，加7個root突變fresh；數值、Score與方法PROVISIONAL不變。
