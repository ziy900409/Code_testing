# GridShot hittcount 回推（method 1）· 診斷結論，非正式結果

更新：2026-12-04。本檔只記方法地位與程式位置；實際統計數值（slope、相關係數、各任務平均、逐人估計）
只在資料根目錄 `InternalReview_gridshot_hittcount_estimate_NOTSEALED/DIAGNOSIS.md`，不複製進 repo。

## 地位

探索性診斷，內部 review 用；**不是**本單元（`verification/accuracy_hittcount`）sealed/audit 流程的一部分，
不產生 seal，不可被既有 `accuracy_hittcount_run.py` 的 `preflight`／`analyse`／`publish-candidate` 引用或混淆。
方法本身刻意與本單元 SPEC.md 的「沒有分母不反推」政策牴觸：GridShot 在 `All_Score.xlsx` 本來就沒有
`hittcount` 欄，這份診斷嘗試用同資料集裡確實有 `hittcount` 的 LargeFlick、SmallFlick 校準一條
Score→hittcount 的關係，再套到 GridShot 的 Score 上。

## 程式

`LabProject/non2run/tools/gridshot_hittcount_estimate.py`。獨立小工具，不依賴
`angle_emg_score.py`／`accuracy_hittcount.py` 的既有管線，也不讀取除 `All_Score.xlsx` 以外的來源。
只做過合成資料正確性檢查（已知 slope／intercept 可被還原），未經本單元的 synthetic acceptance 或
independent replay 驗收，工程驗收地位不能比照本單元交付。

## 結論（不含真實數值；數值見資料根目錄診斷文件）

合併 LargeFlick、SmallFlick 兩任務直接 fit 共用 slope 時，結果方向不合理。追查後確認是 Simpson's
paradox：兩任務各自內部 Score 與 hittcount 都是很強的正相關，但兩任務的 Score 尺度與 hittcount 水平差異
巨大且方向相反，合併後把「任務間尺度差」誤判成「Score 對 hittcount 的負向效果」。分別換算兩任務各自的
「每一分 Score 對應幾次命中」，兩者相差約一個量級。

因此：Score 與 hittcount 的換算率是任務專屬的，不存在可跨任務套用的共用常數；GridShot 的計分機制未知，
無法判斷其換算率落在哪個範圍。這不是理論上「可能不成立」的風險提示，是用真實資料實測後已證實的結果。

**判定：method 1 不可用。** 不建議把任何套用到 GridShot Score 的估計值當成命中數使用，即使標注低信心
也不建議。若需要 GridShot 真實命中數，只能回頭找原始 Aim Lab performance export（如有 Kills／Shots Fired
欄位），目前沒有其他可信路徑可從 Score／accuracy／測試時間反推。

## 續接

- 完整數值、逐人估計、留一法誤差：資料根目錄
  `InternalReview_gridshot_hittcount_estimate_NOTSEALED/DIAGNOSIS.md` 與同資料夾其餘輸出檔。
- 重跑：直接刪除該資料夾、以 `gridshot_hittcount_estimate.py --score-file ... --output ...` 重新產生即可，
  不影響任何既有封存（本工具不寫入 `6.Reproducibility/`）。
- 不再嘗試以 Score／accuracy／測試時間反推 GridShot hittcount，除非取得原始開槍數、目標總數或官方計分公式。
