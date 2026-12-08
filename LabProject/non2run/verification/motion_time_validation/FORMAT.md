# 獨立參考資料契約 v1

JSON UTF-8；重複key、NaN、Infinity拒絕。所有檔案以研究根相對路徑及 SHA256固定，禁止外部絕對路徑及連結。參考清單含 references 陣列及 policy 物件，範例見 template.json。
原始 C3D 由既有 point_data 唯讀，僅取 M1/M2/M3；不得把既濾波時序當 raw。raw_indices 是零起半開樣本索引，first_frame僅元資料。

| 欄位 | 格式／意義 |
|---|---|
| recording_id、c3d_path、c3d_sha256 | 唯一錄製識別與內容hash；setting與acceptance不可同hash |
| system、configuration_id、compatibility | Vicon／Cortex；本次配置識別；same_verified或different_configuration；後者不外推舊研究 |
| processing_state、raw_indices、split | raw；[lo,hi)且hi>lo；setting或acceptance |
| independent、evidence | independent=true；證據陣列含 role/path/sha256/confirmed_by/review_status；review_status必須human_verified |
| evidence role | identity、motion_reference、precision、synchronization、configuration、processing 六項全部必需；證據內容由研究者核實，hash只保護bytes |
| position_resolution_mm、time_resolution_s | 已校正物理解析度，不是宣稱廠商規格；非負有限值 |
| speed_uncertainty_mm_s、sync_uncertainty_s | 保守誤差界，含設備／標註／漂移因素；不是標準差；需證據 |
| sync.scale、sync.offset_s | C3D原始索引/fs=scale×reference_s+offset_s；正scale；不從待驗速度最佳化 |
| sync.anchors | reference_s、c3d_s、role=fit/check；至少兩fit及一個獨立check；覆蓋驗證窗，殘差≤聲明界 |
| segments | 按時序、不得重疊；start_s/end_s參考秒；speed_mm_s為已校正SI秒水平速度，不能用未實現的控制指令 |
| stationary_confirmed、displacement_confirmed | 逐段實驗事實；速度0須前者true、速度>0須後者true；真實低速移動不等於高於T |
| scenarios | stationary/slow/fast/switch/short；逐項場景供適用性盤點，不由檔名自動認定 |
| policy | path/sha256；內容須固定現行analysis_config_02.json的config_sha256、setting_c3d_sha256、acceptance_c3d_sha256、frozen_before_acceptance=true、confirmed_by |

逐段常速格式適用驗證平台的等速／靜止區間；加減速可用足夠細且誤差有界的常速區間描述。無法符合此格式時留不可估，不偷偷內插真值。
時間不確定界合成為 sync_uncertainty_s+abs(scale)×time_resolution_s/2；只在整個速度區間及其不確定擴張均落於同一參考段時作確定比較。
門檻分類另以速度誤差界判斷；誤差界跨T的區間不可判。完整確定覆蓋才出正式參考比例／中位數差；nominal結果另標不確定性，不能冒稱精確真值。
nominal片段以同狀態、最大重疊的一對一順序配對；無重疊、漏段、額外段分列。窗邊界censored不計開始／結束誤差；持續時間為被窗截斷的曝光長度差。
主程式拒絕缺證據與身分錯誤，證據檔hash一致不證明內容真實；報告明示尚需研究者實驗事實查核。
template含null及佔位hash，刻意不可當成有效真實參考。空清單可執行並產生REFERENCE_INSUFFICIENT。
