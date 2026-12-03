# M–R 夾角、EMG 與 Score · 續作交接

更新：2026-12-03（Europe/Amsterdam）。本檔記工程狀態與入口；個人識別、實測有效集合、科學數值、實際封存目錄／seal及真實例外只在研究根目錄。

## 已完成

- 依已驗全域身分、Cortex分頁／capture規則及來源鏈，整合正式窗M–R平均角度、十二人一致原始RMS與原成績cell，未混用舊八人摘要。
- 主鍵為人／任務／條件／capture試次，保留原score／staging／filename試次；文字／整數正規化有獨立合成判準，歧義鍵隔離且無筆數膨脹。
- 角度—Score、角度—EMG、條件及夾角調整後的EMG—Score各自建立有效集合；缺值不填零，成績缺失不裁減角度—EMG。
- 四任務分開，以B參考、個人固定截距與人內預測變數估計；CR1與t(G−1)區間、人間描述、共線性、殘差與逐人移除皆保留。
- 固定的條件平均、儀器、歷史notch、去邊與既有flatline旗標敏感度已執行；EMG加入前後僅作同完整樣本描述，不作中介或已驗預測改善結論。
- PNG／SVG、繁中HTML及數值表已交付。出版版數值表逐檔與分析封存相同，字型／負號／下標／圖檔／連結通過；正式版本未重選指標或重估結果。

## 程式與執行

| 入口 | 用途 |
|---|---|
| [angle_emg_score.py](../../tools/angle_emg_score.py) | 唯一鍵／粒度、人內置中、B參考比值、FE／CR1與人間描述 |
| [angle_emg_score_run.py](../../tools/angle_emg_score_run.py) | 輸入查核、整合、各子集／模型／診斷／敏感度、版本及封存 |
| [angle_emg_score_report.py](../../tools/angle_emg_score_report.py) | 圖表、繁中報告及產物驗收 |
| [publish.py](publish.py) | 由sealed分析重出報告，保留全部數值表bytes |
| [verify_report.py](verify_report.py) | 原成績cell、角度array、EMG來源鍵、分析集合及群聚模型的獨立重播 |
| [test_angle_emg_score.py](../../tests/test_angle_emg_score.py)、[inputs.py](inputs.py) | 純合成已知答案、獨立oracle、型態／粒度／置中／方向與line trace |

沿用 `.venv-analysis`，不安裝／更新依賴。完整參數見 [README](README.md)。純合成測試命令：

```powershell
& 'LabProject/non2run/.venv-analysis/Scripts/python.exe' -B -m unittest discover -s LabProject/non2run/tests -p test_angle_emg_score.py -v
```

實際執行證據：十項合成測試通過；M0通過，六種突變由assertion揭露且無errors；獨立驗證十一項通過。詳細量測值與trace保留研究區。後續提交不改寫執行時code_version／舊SPEC／既有封存；HEAD較早不表示工具快照失效。

## 找回研究封存

不要按日期或序號選版本；舊導航CATALOG不一定已收錄本輪。從交付的出版報告查自身run狀態、FINAL_HASHES及publication_provenance：

1. `publication_provenance.json.analysis/analysis_seal_sha256`，以及`run.json.analysis_archive/analysis_seal_sha256`，指向數值分析封存。核對copy hash與出版驗收；不要猜其他支線的同名schema。
2. 數值分析的`input_archives.json`按role指向角度、分期配對、raw、validation、decisions、condition及來源audit；逐一核對seal與run狀態，再讀`integrated_recordings`、`integrated_trial_channels`、`subsets/`、`models.json`與診斷／排除檔。
3. 獨立驗證的`run.json.report/report_seal_sha256`指向被驗的數值分析，不是出版目錄；驗證效力透過出版數值表逐檔一致的證據鏈連到最終報告。讀checks、model_replay、subset_membership及VERIFY。
4. `inputs_before/after.json`記本次來源；`source_revision_audit.json`分開記指定成績工作簿bytes改變但全部原cell／type／cache／location相同的接受依據，原因未知。其他來源hash不能套用此例外。
5. `prior_attempt`／`prior_publication_attempt`／`prior_validation_attempt`保留前次失敗雜湊；INCOMPLETE不可當成功來源，也不可追加或覆寫。失敗涉及型態、驗收寫入順序或JSON scalar時，仍須區分實作錯誤與資料／方法限制。

所有來源值、表格、圖、真實錯誤與驗證量測均只存研究區。`code/`是執行時快照；`RUN_ANALYSIS.ps1`與`RUN.ps1`分別重跑來源整合／模型及出版，目的地必須是研究根下尚不存在的新階段。

## 已確認與未決

- Score越高越好由研究者確認，轉換為identity；演算法、單位細節與實際計分起迄仍未確認，不能把20秒／150秒分析窗當成Score時段。
- 三候選EMG肌群沿同批B對照排序，屬資料驅動探索；沒有正式MVC分母，原始RMS／B比值不是%MVC，也不加總不同肌群稱總負荷。
- 通道依Sensor Name文件與研究者明確編號差異確認；Vicon共錄製／任務起點有依據，Cortex延遲／漂移無紀錄。儀器與個人／批次不能分離時只描述，不稱完全校正。
- 小群組CR1/t推論、濾波／噪音適用性與生理解讀仍有限制；方法judge維持provisional。未通過多重比較或區間寬不等於沒有關聯。

## 後續已完成：accuracy／hittcount

前輪只完成唯讀欄位覆蓋查核與執行prompt；後續次要探索已實作、執行、封存並通過獨立驗證，最新入口為[次要端點HANDOFF](../accuracy_hittcount/HANDOFF.md)、[規格](../accuracy_hittcount/SPEC.md)與[操作說明](../accuracy_hittcount/README.md)。[SECONDARY_ENDPOINTS](SECONDARY_ENDPOINTS.md)保存當時續作要求，不代表目前尚未執行。

1. 研究者另確認四任務accuracy＝100×擊殺數／開槍數、hittcount＝擊殺數；實際開槍數及計分時長仍未取得，不反推分母或以分析窗作exposure。
2. 新端點有自身人內固定截距／群聚模型、固定A／C家族與計數log-mean敏感度；Score維持主要結果，新端點為看過Score後的次要探索。角度、原始EMG與端點無關的B角度—EMG結果沿已驗來源重用。
3. 合成／獨立模型核對、圖表與繁中報告均已完成。實際科學判讀與有效集合只在研究區，正式MVC、Cortex同步、計分時長與小樣本限制未解除。

前輪整合提交時另有來源完整性與accuracy_hittcount未追蹤工作，當時未納入該commit；後者現已由自身階段完成驗收並整理提交，前者仍保留為獨立工作。續接先核對git status及研究區固定seal，避免重做或覆蓋其他工作。
