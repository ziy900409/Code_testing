# 決策紀錄

| ID | 狀態 | 決策與理由 |
|---|---|---|
| D001 | AUTHORIZED | 使用者2026-12-10要求依建議分配sub-agent實作探索性表現關聯，並要求完整可追溯紀錄。授權不等於物理方法核可。 |
| D002 | FIXED | 舊Score gate/config/封存不改；本單元另立USER_AUTHORIZED_EXPLORATORY_ONLY gate，method PROVISIONAL、researcher judge=null。 |
| D003 | FIXED | 僅原兩項錄製候選；Score主要，accuracy/hittcount輔助，四任務分開。不新增每幀／片段觀察值或時間段指標；不用總分反推事件表現或每秒率。 |
| D004 | PROPOSED_BEFORE_FIT | 基準六T、COMMON_6T及AVAILABLE並列；Score家族96、輔助144覆蓋兩集合，不可估不縮家族。完整設定見待凍結SPEC/config。 |
| D005 | PROPOSED_BEFORE_FIT | rule/marker/filter情境只列effect-only敏感度，無p/CI推論；共同集合跨整個該axis×T固定，避免集合變動冒充設定效果。 |
| D006 | FIXED | 所有實作由SPEC/known-answer checks、執行log、參考鑑別、突變與handoff追溯；人工研究判定不得由工程PASS代填。 |
| D007 | FIXED_BEFORE_FIT | D004/D005已由SPEC.md及analysis_config.json固定，config SHA256=2454c1420f6dde12dcd7b7f1c208e2a868549109af774b8d86f5c779f994d011；基準240格，stress6240格。兩集合均納入96/144家族。 |
| D008 | FIXED | fit_model使用公開舊kernel後重算新家族；partial_r僅點估計，beta報CR1/t同時CI。壓力情境完全移除推論欄位。數值容差沿獨立checks的1e−9，不等於方法標準。 |
| D009 | FIXED | 預檢實際配對沿Cortex GridShot staging例外與既驗fingerprint，不以一般role dict覆蓋合法重複validation；呈現增量manifest只比不變欄，references另外逐邊驗證。 |
| D010 | FIXED（新root，2026-12-10） | io.py三項發現暫不改碼：(1) source_manifest對pipeline_/scratch_下SPEC*.md未排除，屬fail-closed，保留S2b expectedFailure為紀錄；(2) 真實config的方法升級先被EXPLORATORY_POLICY_CHANGED擋下，結果仍為拒絕，僅錯誤碼不同；(3) check_engineering以封存自身FINAL_HASHES自驗，preflight的--engineering無外部seal。緩解：check_engineering另要求run.sources等於現行程式SHA，且工程封存被凍結進preflight封存，analyze以外部--preflight-seal驗證。改io.py會使io與entry突變證據失效，故列為已知限制，不在本輪處理。 |
| D011 | FIXED（新root） | 入口只實作engineering/preflight/analyze/validate；SPEC未定義delivery階段、狀態或validator，不自行發明。繁中交付報告由analyze內build_report產出。 |
| D012 | FIXED（新root） | analyze的cohorts.json只存每格IDs與n_rows，完整列可由同封存rows.json精確重建；diagnostics只存JSON。目的為控制封存大小，validate.py只讀pre_model_ids與recording_ids，不受影響。validate封存FAIL時exit=1但仍封存。 |
| D013 | FIXED（新root） | sources.fresh_pairing經pandas往返使None端點變NaN（root已重現），真實SmallTrack/GridShot無hittcount必使preflight失敗。修正為只用validate_recordings做鍵檢核與重複隔離，配對沿用原始score dict（與既有jobs處理相同）。配對指紋不含端點值，既驗配對不變。舊performance_motion_sources.py同型寫法屬已commit舊分析且下游容忍NaN，不在本輪範圍。 |
| D014 | FIXED（新root） | validation round_01/02無UTC與SHA，且其後validate.py與突變腳本已改，只作歷史紀錄；工程聚合只以現場重跑及SHA綁定的round_03為閘門。 |
| D015 | FIXED（新root） | 工程封存engineering_01因輸出位於UNIT/verification內且未封存時，smoke的preflight freeze()把其INCOMPLETE標記複製進code/；reproduction_io.seal()排除任何深度的INCOMPLETE卻只刪頂層，致ARCHIVE_MEMBERS_CHANGED（已以最小合成例重現）。engineering_01保留為失敗紀錄。操作規則：任何CLI階段執行期間，UNIT/verification下不得有未封存的archive；工程封存先在UNIT外產生、封存後再移入。不改已commit的共用reproduction_io/robustness_io；建議後續由entry加輸出路徑防呆（需重做entry突變證據）。 |
| D016 | AUTHORIZED（使用者2026-12-10選「縮小保護範圍」） | BASELINE守門排除5份共用導航文件（明確清單，非萬用字元）：LabProject/non2run/README.md、PROGRESS.md、READINESS.md、NAVIGATION_HANDOFF.md、ARCHIVE_NAVIGATION.md。理由：他支線（如GridShot JASA疲勞）合法更新共用導航，不影響本單元任何計算或證據；其餘1365檔（程式、tests、既有證據、設定、其他頂層文件）照舊逐byte比對。BASELINE.json本身不改（保留base commit原始紀錄），排除清單只在程式常數，且工程run.json須逐檔列出被排除文件目前是否與base相同，不得默默忽略。 |
| D017 | FIXED（新root，2026-12-11） | 真實preflight_01（研究root新階段，保留INCOMPLETE不動）以UPSTREAM_CHECKS_NOT_PASS失敗：既有上游validation的checks.json以`errors: []`表示無錯，`_passed_checks`只接受整數0。修正為`errors`缺席、int(非bool)==0或空list才算無錯；非空list、非0、bool、float、None、字串皆拒（較舊行為收緊False/0.0；修正前以相同嚴格規則對真實資料唯讀乾跑，source preflight完成、配對指紋相符、無來源改版）。連帶：sources evidence_05（16/16）、validation round_05（11/11）、engineering測試改綁evidence_05/round_05、entry evidence_09（28/28）；工程封存engineering_04取代engineering_03。entry mutation.py的scrub另補8.3短路徑形式，evidence_08留為NEEDS_REVIEW（privacy）；evidence_06/07與其他舊證據log含本機使用者路徑（repo既有慣例，研究root路徑未出現），push前清理方式待使用者決定。 |
| D018 | AUTHORIZED（使用者2026-12-11選(b)；事後修訂） | validation_01 FAIL 50/6486全在baseline Score模型covariance逐元素比較（固定atol=1e−8小於Score尺度下理論≈0元素的浮點雜訊；整體相對誤差≤2.6e−13；oracle covariance代入後beta、partial_r、SE、p、Bonferroni p、CI、同時CI全在原容差內通過）。修訂：covariance比較改為|A−B|≤1e−9·|B_ij|+max(1e−8, 1e−9·max|B|)。修訂前以analysis_01唯讀重播240個baseline估計模型：舊規則50失敗、新規則0失敗、最大使用率1.2e−4。其他容差、設計、集合、家族、gate、PROVISIONAL與judge皆不變。SPEC SHA→d0ef59d0e5ddaa5d490ac8a2dbf2632fb460f13fecf86692588fb6b3beabef06，config SHA 2454c142…→0e0247f0c22c8f4f69efe68c3006c53fd1c72c0681d21796cbb3158a72b36872。需重做：io FROZEN常數與證據、models驗證、validate.py與validation round、engineering fixture與entry證據、engineering_05、preflight_03、analysis_02、validation_02。舊封存保留為歷史。 |
