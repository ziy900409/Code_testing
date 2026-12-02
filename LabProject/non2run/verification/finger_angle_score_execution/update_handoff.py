"""Append general handoff bytes, retaining all original documentation changes."""
import hashlib
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1];REPO=UNIT.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump


def main():
    text='''

## I–M 四點與SmallFlick整合執行交接（2026-12-02）

本節更新本檔前面的提案/僅盤點狀態。新規格/實作與驗收在 `verification/finger_angle_score_execution`、`verification/finger_angle_statistics`；原finger_angle_score提案與舊SOURCE_EVIDENCE/REVIEW原樣保留。
入口 `tools/finger_angle_score_run.py preflight|run`；只寫研究目錄不存在的新階段。正式配對依subject/task alias/condition/capture key，儀器政策、score/capture/staging trial、Motion_File、原cell/公式/cache與四標記原index分欄保存。
20秒窗先截取，再四點座標低通，再I2−I1及R.M.Finger2−R.M.Finger1，用已驗angle_between；主要時間mean、次要時間SD。3D節段夾角不稱純外展角，保留先前口述指別不同；手指R.M.Finger2與滑鼠M2不混用。
研究預檢 `finger_angle_score_acceptance_20261202_01`（初版缺值狀態診斷）與 `_02`（現行正式配對及四標記預檢）均保留。缺分數及無效手指逐筆拒絕，不補值；有效配對規則於來源預檢後、角度–Score結果前固定，依使用者指示每人每條件至少一個有效配對、雙方相同試次等權平均，四條件完整才進模型。
研究分析 `finger_angle_score_analysis_20261202_01` 已完成兩儀器代表、全批與模型，但EMG通道decoder-surrogate序列化失敗，原狀保留INCOMPLETE；`_02` 以可逆JSON escapes重做EMG品質、逐bytes沿用角度/統計/圖並封存，沒有重算模型。獨立統計核對 `_03`；交付入口 `finger_angle_score_report_20261202_01/REPORT.html`。所有真實數值/識別/例外僅在研究根目錄，repo只留通用程式與合成證據。
主問題分開人內角度偏差及人間平均角度，受試者隨機截距、REML/BFGS、normal Wald95%CI；次要三關聯Bonferroni×3，條件六比較另×6。模型不可辨識/不收斂保留失敗，不自動改模型；小群組漸近CI、缺失非隨機、Score計分起訖/算法、貼點及非因果限制明列。
Heading按相同motion hash與窗連既封存primary。EMG已做逐試次儲存QC及介面；通道貼點、完整逐試次同步/延遲/漂移、正式RMS處理及可用MVC分母仍未決，不產正式平均RMS或%MVC，也不阻擋角度–Score。
新單元M0/mutation分開assertion/errors/exit，扣M0 reds，crash不算kill；前版harness失敗保留。原計算單元與舊產生器未改未重跑；UTF-8、資料隔離、來源、新舊seal與index/commit bytes另驗。以獨立index只commit本輪bytes，保留全部先前staged/unstaged，不push。
重新執行需新階段；先讀兩單元SPEC/VERIFY、現行研究REPORT與失敗清單，不改寫成功或INCOMPLETE封存。方法judge未提升，實作/檔案充分性/方法/因果分層，具體EMG與計分來源缺件見研究報告。
'''
    records={}
    for name in ('PROGRESS.md','REPRODUCTION_PLAN.md','ANALYSIS_ENVIRONMENT.md'):
        path=UNIT/name;before=path.read_bytes()
        head=subprocess.check_output(['git','show','HEAD:LabProject/non2run/'+name],cwd=REPO)
        records['LabProject/non2run/'+name]=dict(append_utf8=text,worktree_before_sha256=hashlib.sha256(before).hexdigest(),head_before_sha256=hashlib.sha256(head).hexdigest())
    dump(HERE/'DOC_APPEND.json',records)
    for name,record in records.items():
        with (REPO/name).open('ab') as stream:stream.write(record['append_utf8'].encode('utf-8'))
    (HERE/'HANDOFF.md').write_text('# 本輪交接\n'+text,encoding='utf-8')
    print('GENERAL_HANDOFF_APPENDED_WITH_ORIGINAL_BYTES_PRESERVED')


if __name__=='__main__':main()
