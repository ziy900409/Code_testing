# Native 儲存來源 · 實作與方法分層驗證

基線 `766e22c`；事前規格：[SPEC.md](SPEC.md)；格式與 KB 限制：[SOURCES.md](SOURCES.md)。
實作層僅驗證 bytes/address/index 與報告可重讀；方法層沒有新增研究者簽核。

## 實作驗證（腳本產生）
M0 repo：59 項；通過 58；跳過 1；assertion 0；errors 0。
獨立已知答案：3 項；assertion 0；errors 0；退出碼 0。

| 注入 | repo assertion | checks 已知答案 assertion | errors（repo／checks） | 退出碼（repo／checks） |
|---|---:|---:|---|---|
| ignore_DataIndex | 2 | 1 | 3 / 0 | 1 / 1 |
| fixed_payload_offset | 1 | 1 | 3 / 0 | 1 / 1 |
| ignore_start_guard | 1 | 0 | 0 / 0 | 1 / 0 |
| compressed_local_index | 1 | 1 | 2 / 0 | 1 / 1 |
| double_byte_stride | 1 | 1 | 2 / 0 | 1 / 1 |
| lose_negative_zero | 1 | 0 | 0 / 0 | 1 / 0 |
| trim_native_tail | 2 | 0 | 0 / 0 | 1 / 0 |
| blank_becomes_finite | 2 | 1 | 1 / 0 | 1 / 1 |
| compress_missing_rows | 1 | 0 | 1 / 0 | 1 / 0 |
| wrong_csv_line | 1 | 0 | 0 / 0 | 1 / 0 |
| skip_extent_guard | 2 | 0 | 0 / 0 | 1 / 0 |
| wrong_block_intersection | 2 | 0 | 0 / 0 | 1 / 0 |

全部由 assertion 揭露：True；來源穩定：True；舊單元／舊 CHECKS／trace 未改：True。
errors 不作通過依據；先修正了壓縮缺失列只造成 IndexError 的驗收缺口，最終每類均有 assertion。
原有錯誤注入證據保留；本表只代表本次新單元，未改寫先前方法的驗證範圍。

## 符號與 trace
| 符號 | 變數 | shape／單位 | 意義 |
|---|---|---|---|
| r | row | scalar／sample | 原始 sample index |
| i | local | scalar／sample | r 減明列 block start |
| o | offset | scalar／byte | payload byte offset + 4i |
#### case `second_block_original_index`

| # | 程式行 | 變數 | 值 |
|---|---|---|---|
| 1 | [locate_sample:105](../../tools/native_origin.py#L105)<br>`local = row-span['start']` | `local` | <details><summary>先預測，再展開</summary>1</details> |
| 2 | [locate_sample:106](../../tools/native_origin.py#L106)<br>`offset = span['payload_offset']+4*local` | `offset` | <details><summary>先預測，再展開</summary>516</details> |
| 3 | locate_sample:107<br>`return` | `<return>` | <details><summary>先預測，再展開</summary>`sample_index`: 3<br>`local_index`: 1<br>`byte_offset`: 516<br>`chunk_offset`: 400<br>`descriptor_offset`: 440</details> |

## 方法層與影響
| 決策 | 替代方案 | 實測影響 | 概念 | status.judge | 判定 |
|---|---|---|---|---|---|
| 保留 zero 與 blank 分層 | 用 zero 直接分類 missing | 下方合成 IMPACT | native-zero-and-missing-time | 未取得 | 成因／處理方法未決 |
| 保留原 index | dropna 後壓縮索引 | 下方 IMPACT；已知 byte address | sample-identity | 未取得 | 僅儲存座標契約通過 |
| opaque payload | 猜 index/event 語意 | 原 bytes/hash 保存；不產生事件 | binary-format-provenance | 未取得 | 取得一手格式及合成驗收前不解碼 |
| 目前官方工具證據 | 將安裝版當歷史版 | 真實補充報告分列版本及嘗試 | exporter-version-provenance | 未取得 | 歷史版本仍未決 |
| 原同步定義 | 改窗／改 fs／重建時間 | 未改同步計算或正式流程 | 既有研究者定義 | 本次不重判 | 保留先前適用範圍 |
```json
{
  "basis": "Synthetic assumed sequence; no prevalence or physical claim.",
  "zero_as_missing_false_positive_rows": [
    0,
    4
  ],
  "zero_as_missing_false_negative_rows": [
    3
  ],
  "preserved_original_finite_indices": [
    0,
    2,
    4
  ],
  "compressed_finite_indices": [
    0,
    1,
    2
  ],
  "changed_indices_if_compressed": 2,
  "formal_sync_computation_changed": false
}
```

## 真實核對與限制
現行研究資料報告：`6.Reproducibility/native_origin_20261130_02/REPORT.md`、`SUPPLEMENT.md`、`FINAL_HASHES.json`。
`_01` 保留為重複時間欄名檢查的 INCOMPLETE；修正為依唯一訊號欄位置配對，不依訊號品質換試次。
新入口沿用同一 selection。真實 bytes／原 token／設定及所有數值僅在資料根目錄，不在此列出。
獨立重讀核對原 byte offsets、bits、raw lines、全部分類／missing runs、前後 hash 與支撐列；另重跑舊完整 scalar 核對。
CAP 引用的校正設定原文已保存；是檔案來源鏈，尚非當年實際採集設定或接線的確認。
官方工具僅顯示啟動畫面，後續程序已不存在，原因未知；未取得官方重新匯出，所有新舊匯出比較 NOT_RUN。
沒有將工作副本、reader 產生值或自製 CSV 稱為官方重新匯出。

## 學習／外部證據需求
| 概念 | 卡住項目 | 必要來源 |
|---|---|---|
| native-zero-and-missing-time | 採集佔位／真實零／硬體問題的區分 | 封包／裝置計數器／採集狀態 log 或受控對照 |
| exporter-version-provenance | 新舊匯出判讀 | 可操作官方 HPF 匯出入口或既有重新匯出，附全選項與來源 hash |
| binary-format-provenance | index/event 語意 | 一手格式、對應版本、合成已知答案 |
| trigger-electrical-provenance | 接線／極性／延遲 | 當年凍結設定、接線圖或同步量測紀錄 |

## 研究者判定
| 項目 | 判定與依據 |
|---|---|
| 新方法核可 | 待研究者；本次未代填 |
