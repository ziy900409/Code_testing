# 整合驗收與依賴界線

## 判定分層

工程、現有資料內設定依賴及物理量測有效性分開。方法仍 PROVISIONAL；status.judge 留白；所有研究容忍度 null；八項 Score 關聯未評估。沒有獨立靜止、速度或時間真值，不能由本單元的工程通過推升方法狀態。

本檔保存已完成的驗收及修正理由。正式整合成功入口是 `io_engineering/smoke.json`，正式工程聚合與 seal 見 `io_engineering/evidence_02/`；兩者須由 CLI 實際產生並通過 current source SHA 閘門，本文件不替代執行結果。

## 工程已知答案與追蹤

| 案例 | 核對 |
|---|---|
| fs=100.125、20秒、start_1based=14 | 原生窗 [13,2016)，2003位置樣本、2002速度區間；IO用原 timing.interval，獨立validator用明寫snap/ceil重算；不能 round(fs×秒) |
| 11格mask、offset=13 | packed n=11、保留offset，僅前11 bits進曝光，尾端padding不算樣本 |
| 6T baseline與完整規則網格 | 每錄製保存132 masks：18 stage＋18 change＋96 grid final；逐格獨立核對，故意翻added bit由assertion攔截 |
| 來源版本 | 5角色固定seal及PASS；驗證互指、reuse父seal及references角色唯一；錯seal不能自動挑別版 |
| 工程閘門 | 驗證工程seal、非空source manifest及目前SHA，拒絕synthetic_gate_only；正式預檢內另存工程capsule及固定seal |
| 單次濾波 | primary只讀速度；secondary每分支從同一原始窗各濾一次；不得把已濾速度再濾 |
| 無移動／原不可估／單次錄製 | median=null、保留原不可估列；單次sample SD=null，均不填0 |

完整回歸 `io_engineering/regression_02.json`：379 tests、assertion_failures=0、errors=0、exit_code=0，sources_before／sources_after相同。初輪378 tests的舊證據 `regression_01.json` 保留；新增正式gate後已重新跑完整379項。

三純計算單元各有事前SPEC、獨立已知答案、scratch reference鑑別、production trace／impact及突變。正式聚合會核對目前SHA後明列重用52個既有突變（masks16、summaries19、signals17），再執行root IO五類突變；每列checks／repository分列assertion_failures、errors、exit_code，崩潰不算kill。wrapper重用checks，不稱第二套獨立oracle。

`git_bytes_01.json` 記錄109個新來源／合成證據在Git filters前後hash相同，並核對 BASELINE.json 所列1204個既有檔案bytes；新增檔案繼承明確的 `-text`。父 `.gitattributes` 只新增本單元兩項規則，未變更舊規則。

## 全流程與失敗保留

`check_pipeline.py` 在暫存研究根建立完全合成的5列母集合與固定seal鏈；不讀真實研究資料。合成來源中的PASS狀態是測試fixture，不是對真實資料或正式工程的授權。正式真實預檢另使用完成全部檢查的工程聚合封存。

流程依序執行preflight、primary、凍結primary validator、secondary、凍結secondary validator、delivery；驗證時cwd在checkout以外。逐步核對seal、全母集合、結果及方法政策，並檢查frozen package含tests、fixtures及完整依賴。開始／結束production source SHA必須相同。

- `pipeline_01/` 保留合成快取精度不一致失敗：原fixture使用寫入C3D前的double座標建立快取，重播讀到float32儲存座標。已改成從實際存入C3D的座標建立fixture快取；未放寬容差。
- `pipeline_02/` 六階段各自完成，但期間補工程gate與圖表排版，最後source guard拒絕簽核；不能當最後成功入口。保留其log，不覆寫。
- `pipeline_03/` 為修正後完整流程；只有全步驟exit0、seal及來源guard通過才會寫入唯一成功 `smoke.json`。若未通過，正式engineering不得PASS。

靜止與等速合成案例只驗算單位／時軸及程式；不能補上實際儀器的物理參考。C3D writer／reader與archive helpers的共用依賴明列；BA濾波交叉核對也使用同一SciPy套件，不是獨立儀器。

## 輸出及方法限制

報告以task、system、native fs分層；完整速度區間分布、六T、三種近T帶寬、96規則情境及固定時序選例全列。PNG／SVG非空與連結核對另由封存後驗證執行。最後一個速度區間的右邊界也畫入mask時序；空panel隱藏，colorbar使用constrained layout避免遮住資料。

primary逐表用scalar規則、statistics SD／median及逐interval圖核對；secondary從原C3D以先質心後BA濾波交叉核對連續速度，分類則在相同已保存production speed上逐格核對。速度容忍度與分類相等分開，不用近似值偷改跨T結果。

「移動」與「低速」是固定規則的狀態名稱。短低速間隔合併後可落在移動mask內，短越閾區間移除後可落在低速mask內；不能只看個別瞬間是否 v>T 解讀最終狀態。兩標記分支的差異也可能含旋轉效應，不等於完整追蹤誤差。

本輪只提供可計算性、設定依賴、退化、可估集合、重複錄製變異及排序翻轉的證據；不對變動大小擅自訂研究通過門檻。研究者用途判定及下一階段Score規格仍須分開決定。
