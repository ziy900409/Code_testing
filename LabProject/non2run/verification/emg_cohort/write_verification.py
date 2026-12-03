"""Generate synthetic impact and verification evidence without participant data."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from emg_cohort import amplitude,reference_ratio

here=Path(__file__).resolve().parent
fs=2000.;t=np.arange(20000)/fs
x=np.sin(2*np.pi*50*t)+.25*np.sin(2*np.pi*100*t)
r,_=amplitude(x,fs,'Vicon')
impact=dict(assumption='Synthetic stationary mixture: amplitude 1 at 50 Hz plus .25 at 100 Hz, 10 seconds, 2000 Hz',
    main_rms=r['rms'],historic_notch_rms=r['historic_notch_rms'],edge_trim_rms=r['edge_trim_rms'],
    notch_div_main=r['historic_notch_rms']/r['rms'],rectified_mean_div_rms=r['mean_rectified']/r['rms'],
    fixed_denominator_B_ratio_invariance=reference_ratio(2,7)/reference_ratio(1,7))
(here/'IMPACT.json').write_text(json.dumps(impact,indent=2)+'\n',encoding='utf-8')
checks=json.loads((here/'CHECKS.json').read_text())
rows='\n'.join(f'|{r["case"]}|{r["tests"]}|{r["exit_code"]}|{r["assertion_failures"]}|{r["errors"]}|{r["accepted"]}|' for r in checks)
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
text=f'''# 原始EMG組裝 · 合成驗收

基線 {commit}；本輪程式尚未提交，精確原始碼hash另存研究stage。
範圍為新組裝的區段／同步、C3D、振幅／新參考算術與人內模型；不宣稱正式MVC或硬體同步已驗證。
KB origin/main 的 EMG/MVC judge未建立；不代填方法核可。

## 實作層

下表由 CHECKS.json 產生；M0為未突變scratch副本，錯誤副本與同一組repo測試在scratch執行。
assertion failures與errors／退出碼分欄；crash不算成功殺死突變。
首次合成寫入器將offset重設零的驗收缺口已修補：測試直接在合成檔注入非零offset，再用ezc3d作oracle。

|case|tests|exit|assertion failures|errors|accepted|
|---|---:|---:|---:|---:|---|
{rows}

已知答案與獨立判準見 tests/test_emg_cohort.py；區段為手算秒數與原時間mask、正弦尺度以freqz響應、新參考以平台手算、模型以已知指數生成斜率。
額外既有時鐘與Cortex單元測試結果以當次執行為準；未重跑舊證據產生器。
真實資料另在研究stage執行ezc3d／BA濾波與來源hash獨立核對，不能將其科學數值搬入repo。

## 合成影響範圍

假設與數值由本腳本生成，非實測資料；notch與邊界／整流端點影響見 IMPACT.json。
```json
{json.dumps(impact,indent=2)}
```

## 方法層

|決策|替代／影響證據|依賴概念與judge|判定|
|---|---|---|---|
|原fs一致頻帶、全窗odd pad15、主分析不加notch|歷史notch／去頭尾／整流均值，合成IMPACT與研究stage敏感度|filter-edge-amplitude；未建立judge|暫定|
|任務start−1與trigger偏移|手算案例、原時間mask；延遲／漂移仍無來源|trigger-time-alignment；未建立judge|公式實作通過，硬體方法暫定|
|全有效MVC候選最大0.5秒RMS|單點峰值／不同有效時段；平台已知答案；人內固定分母抵消|mvc-denominator-provenance；未建立judge|暫定，不是正式%MVC|
|log振幅、人固定截距、條件調整與CR1/t|未調條件／儀器分層／逐人留一；生成斜率已知答案|small-cluster-inference；未建立judge|探索，非確認性|

學習需求沿用本專案verification/kb-drafts/KB-WRITES.md；需要MVC有效收縮、頻帶與邊界、觸發延遲漂移、小群組推論的judge，KB主線不由本輪改寫。
來源查核與研究者補充屬實驗事實，不能等同方法核可；貼點紀錄待補。

## 同步換算line trace

以下只含合成秒數；原技能render輸出原樣附入，不敘述未執行的中間值。

'''
text+=(here/'TRACE.md').read_text(encoding='utf-8')
(here/'VERIFY.md').write_text(text.rstrip()+'\n',encoding='utf-8')
print('SYNTHETIC_VERIFICATION_WRITTEN')
