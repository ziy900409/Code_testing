# HPF／CSV 匯出診斷 · 實作與方法分層驗證

基線 dbb7ba8；規格先於本次實作：[SPEC.md](SPEC.md)。公開格式依據與限制：[SOURCES.md](SOURCES.md)。
研究者不確定匯出版本及 trigger 設定；既有時間／同步定義保持確認，沒有新增方法簽核或外部 KB 寫入。

## 執行檢核

M0：執行 49 項；通過 48；跳過 1；assertion 失敗 0；errors 0。

| 錯誤注入 | assertion 失敗 | errors | 結果 |
|---|---:|---:|---|
| fixed_payload_offset | 2 | 0 | detected_assertion |
| ignore_data_index | 3 | 0 | detected_assertion |
| ignore_start_index | 2 | 0 | detected_assertion |
| halve_payload_sample_count | 3 | 3 | detected_assertion |
| equalize_channel_counts | 1 | 0 | detected_assertion |
| trim_zero_tail | 2 | 0 | detected_assertion |
| nan_to_zero | 2 | 0 | detected_assertion |
| shared_nominal_rate | 2 | 0 | detected_assertion |
| compressed_missing_rows | 1 | 0 | detected_assertion |
| ignore_nonzero_origin | 1 | 0 | detected_assertion |
| double_signal_rounding_bound | 1 | 0 | detected_assertion |
| float32_cast_order | 1 | 0 | detected_assertion |
| skip_descriptor_extent_guard | 2 | 0 | detected_assertion |

全部 13 類被 assertion 揭露：True；errors 另列，非純崩潰驗收。
驗證期間 source 穩定：True；原 timing 實作未改：True。
獨立判準：struct 合成 HPF、明列原始列的布林 oracle、已知 float32 計算來源、原始字串與半末位捨入界。
原 timing、timing_cortex 的 CHECKS 與 trace 保留；本次不重跑／改寫未修改單元的舊 mutation 證據。

## 方法層

| 項目 | 決策／替代 | 影響證據 | judge／狀態 |
|---|---|---|---|
| native fs | 讀 HPF 字段，不以 CSV 擬合或手冊近似替代 | 不同 fs 合成與真實字段對照 | 檔案事實；不證明實際硬體 clock |
| nominal time | 比較原始 row/fs，不重建時間 | IMPACT.json；非零首時間 check | 未取得 judge；只為假設對照 |
| 浮點順序 | float64、末端 cast、float32 乘法與除法全部保留 | IMPACT.json／已知 float32 source check | 同批資料探索後假設；非獨立方法驗證 |
| 捨入界限 | 原 token quantum/2 加機器 roundoff；不擴大至通過 | 合成 signal mismatch／邊界 check | 與末位捨入相容，不證明實際 exporter |
| 時間空白與零值 | 保存 native 與 CSV 原值，不填、不刪、不判斷為結束 | 原始列區塊與 native 對照 | 成因與處理策略未決 |
| trigger | 保留 HPF 名稱、C3D 單位與 CAP 來源，不改偵測參數 | 新真實報告 trigger_evidence.json | 接線、極性、門檻、持續／多事件規則仍未決 |
| HPF scope | 單 group、RandomDataChannel Float，其他拒絕 | 格式錯誤合成 checks | limited reader；event/index payload 語意未驗證 |

## 真實證據位置與界線

同一 selection 的新報告：研究資料根目錄 `6.Reproducibility/export_clock_20261130_01/REPORT.md`。
原始 HPF／CSV 訊號逐列相容；有效時間字串與 float32 除法假設相容。具名通道、範圍、數值僅在研究資料根目錄。
空白時間欄與其 native 原值另存；沒有產生修復時間欄，也沒有宣告硬體等間隔、完整同步或科學分析已通過。
獨立 scalar 重讀入口為 verify_report.py：直接拆原始 payload、以 struct 的 binary32 與 Decimal 原 token 比對，並重新核對來源、XML 與輸出 hash。
ANB payload 沒有解碼；設定搜尋只涵蓋報告所列的試次資料夾與 patterns。找不到設定紀錄不代表紀錄不存在。
正式窗、缺失處理、延遲／漂移、MVC、校正、濾波、角微分、峰值與統計的待驗證狀態不變。

## 學習／證據需求

| 概念／項目 | 卡住的問題 | 下一份必要證據 |
|---|---|---|
| emg-export-representation | 運算重現不等於當年軟體實作已知 | 當年 exporter 版本／選項或官方精度說明 |
| native-zero-and-missing-time | 儲存零值與空白時間是何時產生 | 原採集軟體紀錄／可信重新匯出；不可只用訊號零值推定 |
| trigger-electrical-provenance | 名稱不確定接線、極性或延遲 | 接線圖、型號與設定；廠商手冊不能替代試次紀錄 |

## 執行追蹤（合成工具原文）

#### case `blank_time_and_signal_rounding`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [compare_export:141](../../tools/hpf_export.py#L141)<br>`n = min(len(ts), len(native))` | `n` | 4 |
| 2 | [compare_export:145](../../tools/hpf_export.py#L145)<br>`nominal = rows/rate` | `nominal` | <details><summary>先預測，再展開</summary>`(4)`<br>[0, 0.001, 0.002, 0.003]</details> |
| 3 | [compare_export:148](../../tools/hpf_export.py#L148)<br>`compatible = finite & (np.abs(ts[:n]-nominal) <= tq[:n]/2+eps)` | `compatible` | <details><summary>先預測，再展開</summary>`(4)`<br>[True, False, True, True]</details> |
| 4 | [compare_export:161](../../tools/hpf_export.py#L161)<br>`signal_match = finite_pair & (np.abs(y[:n]-native[:n]) <= yq[:n]/2+signal_eps)` | `signal_match` | `(4)`<br>[True, True, False, True] |

#### case `preserved_nonzero_first_time`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [compare_export:141](../../tools/hpf_export.py#L141)<br>`n = min(len(ts), len(native))` | `n` | 3 |
| 2 | [compare_export:145](../../tools/hpf_export.py#L145)<br>`nominal = rows/rate` | `nominal` | <details><summary>先預測，再展開</summary>`(3)`<br>[0, 0.001, 0.002]</details> |
| 3 | [compare_export:148](../../tools/hpf_export.py#L148)<br>`compatible = finite & (np.abs(ts[:n]-nominal) <= tq[:n]/2+eps)` | `compatible` | <details><summary>先預測，再展開</summary>`(3)`<br>[False, False, False]</details> |
| 4 | [compare_export:161](../../tools/hpf_export.py#L161)<br>`signal_match = finite_pair & (np.abs(y[:n]-native[:n]) <= yq[:n]/2+signal_eps)` | `signal_match` | `(3)`<br>[True, True, True] |
