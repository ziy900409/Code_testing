"""Generate VERIFY from executed artifacts; never infer or fill a method approval."""
import ast
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parents[1]
UNIT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from scaffold import TARGETS
from specifications import UNITS
from preflight import sha


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def execute(column, name):
    p = subprocess.run([sys.executable, '-B', str(HERE / 'validate.py'), '--child', column, name],
                       cwd=UNIT, capture_output=True, text=True, encoding='utf-8')
    record = json.loads(p.stdout)
    record['exit_code'] = p.returncode
    assert p.returncode == 0 and not record['failures'] and not record['errors'], (column, name)
    return record


def main():
    assert not (HERE / 'EVIDENCE_HASHES.json').exists(), 'Already sealed; use new evidence destination.'
    freeze = load(HERE / 'SPEC_FREEZE.json')
    regression = execute('repo', 'filtering')
    (HERE / 'REGRESSION.json').write_text(json.dumps(regression, indent=2) + '\n', encoding='utf-8', newline='\n')
    rows = []
    for name in TARGETS:
        folder = UNIT / 'verification' / name
        assert sha(folder / 'SPEC.md') == freeze[name]
        spec, checks = load(folder / 'SPEC_CHECKS.json'), load(folder / 'CHECKS.json')
        assert spec['all_discriminated'] and checks['all_discriminated'] and checks['sources_stable']
        assert all(sha(UNIT / p) == h for p, h in checks['sources'].items())
        current = execute('checks', name)
        (folder / 'REGRESSION.json').write_text(json.dumps(current, indent=2) + '\n', encoding='utf-8', newline='\n')
        trace = (folder / 'TRACE.md').read_text(encoding='utf-8')
        impact = (folder / 'IMPACT.json').read_text(encoding='utf-8')
        meta = load(folder / 'TRACE_META.json')
        assert meta['exit_codes'] == dict(trace=0, render=0, impact=0) and not meta['real_inputs']
        tree = ast.parse((UNIT / 'tools' / (name + '.py')).read_text(encoding='utf-8'))
        links = '、'.join(f'[{f.name}](../../tools/{name}.py#L{f.lineno})' for f in tree.body
                         if isinstance(f, ast.FunctionDef) and f.name in TARGETS[name])
        api, shape, contract, answers, source, method = UNITS[name]
        lines = [f'# {name} · 檢核', '', f'基線 adc7dca；事前規格 [SPEC](SPEC.md)；函式：{links}。',
          '固定來源 2ec841e；完整 blob hash 見 [來源清單](../computation_inventory/SOURCES.json)。',
          'KB origin/main a5cb69a；研究者 judge 未取得／null；實作與方法分開。', '', '## 1. 結論', '',
          f'實作層：合成判準通過；本單元 {current["run"]} 項已知答案／邊界檢查及 {len(checks["mutants"])} 個正式錯誤副本由 assertion 揭露。[執行驗證 CHECKS.json、REGRESSION.json]',
          '方法層：M1／M2 暫定，沒有研究者核可；沒有真實計算或正式研究結果。', '', '## 2. 符號表與來源', '',
          f'`{api}`', shape, f'ai-extracted 來源：{source}。輸入窗／單位由呼叫者固定，詳 SPEC。', '', '## 3. 合成執行追蹤（工具原文）', '', trace.rstrip(), '',
          '## 4. 執行驗收（自動產生）', '',
          '| 欄位 | run | assertions | errors | skipped | exit |', '|---|---:|---:|---:|---:|---:|']
        for label, record in [('目前 repo 回歸', regression), ('暫存 M0 repo', checks['baseline']['repo']),
                              ('暫存 M0 checks', checks['baseline']['checks']), ('目前 checks', current),
                              ('參考已知答案子集', spec['baseline'])]:
            lines.append(f'| {label} | {record["run"]} | {len(record["failures"])} | {len(record["errors"])} | {record.get("skipped", 0)} | {record["exit_code"]} |')
        lines += ['', '| 正式注入 | repo 新 assertion | checks 新 assertion | 新 errors repo/checks | exit repo/checks |',
                  '|---|---:|---:|---|---|']
        gaps = []
        for r in checks['mutants']:
            a, b = r['repo'], r['checks']
            lines.append(f'| {r["name"]} | {len(a["new_failures"])} | {len(b["new_failures"])} | {len(a["new_errors"])} / {len(b["new_errors"])} | {a["exit_code"]} / {b["exit_code"]} |')
            if not a['new_failures']:
                gaps.append(r['name'])
        lines += ['', 'M0 reds 已按 test ID 扣除；errors／crash 不算 kill；詳細 assertion ID 與量測見 CHECKS／REGRESSION。',
          'repo 未揭露、獨立 checks 揭露的注入：' + ('、'.join(gaps) if gaps else '無') + '。不把兩欄混成同一覆蓋率。',
          'SPEC 先於實作固定；參考鑑別的執行時序／數值子集範圍見 SPEC_CHECKS，不能稱全契約盲實作驗收。', '',
          '### 已知答案量測（執行產物）', '', '```json', json.dumps(current['measurements'], indent=2), '```', '',
          '## 5. 方法與替代影響', '', '| 項 | 決策／替代方案 | 影響 | 依賴／status.judge | 判定 |',
          '|---|---|---|---|---|',
          f'| M1 | {method} | 下方 IMPACT | 未達 judge／未取得 | 暫定 |',
          '| M2 | 嚴格完整輸入；替代裁短／補零／skipna 未獲授權 | 拒絕分支見 checks，未對真實資料修補 | 輸入完整性／未取得 | 暫定 |', '',
          '```json', impact.rstrip(), '```', '', '## 6. 學習、缺件及限制', '',
          '[KB-WRITES](../kb-drafts/KB-WRITES.md) 只列需求，不代寫理解／judge。',
          '尚缺實際產出版本、此步正式參數／姿勢／時窗與研究者方法判定；真實逐通道 fs/cutoff、原始 MVC、峰窗與端到端核對未執行。',
          '候選純函式核對另見 [CANDIDATE_CHECKS](../computation_inventory/CANDIDATE_CHECKS.json)；歷史 adaptive selector 只做靜態盤點。',
          '初版參考／mutation 的非通過紀錄保留在 SPEC_PRECHECK／CHECKS_PRECHECK（有該檔者）；不把例外算成功。', '',
          '## 7. 分支導航', '', '[已知答案與拒絕分支](checks.py) · [完整 checks 原碼](../computation_inventory/checks_catalog.py) · [repo 測試](../../tests/test_scientific_units.py) · [替代方案](impact.py)', '',
          '## 8. 研究者判定', '', '| 項目 | 判定與依據 |', '|---|---|', '| M1／M2 | 待研究者填寫，未代填 |', '']
        (folder / 'VERIFY.md').write_text('\n'.join(lines), encoding='utf-8', newline='\n')
        rows.append(dict(unit=name, checks=current['run'], mutants=len(checks['mutants']),
                         repo_gap_mutants=gaps, implementation='PASS_SYNTHETIC_ONLY', method='PROVISIONAL'))
    summary = dict(units=rows, repo=regression, known_answer_checks=sum(r['checks'] for r in rows),
                   mutants=sum(r['mutants'] for r in rows), source_hashes_checked=True,
                   specs_unchanged=True, real_imvc_computed=False, full_trial_reproduced=False,
                   old_five_not_run_changed=False)
    (HERE / 'SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8', newline='\n')
    progress = UNIT / 'PROGRESS.md'
    marker = '## 最新交接：獨立科學計算單元'
    assert marker not in progress.read_text(encoding='utf-8-sig')
    text = f'''
{marker}

續接 HEAD adc7dca，首次工作樹乾淨；未 reset／切歷史分支，沒有 CodeGraph 索引，未建立索引。
先核對既有工具／證據／固定候選／鎖定環境與研究封存，再建立 COMPUTATION_INVENTORY 及十二份 SPEC；實作清單按依賴排序，各單元不超過四個相關函式（共同輸入 gates 另列）。
十二單元：filtering、mvc_preprocess、calibration、segment_frames、joint_rotation、kinematic_angles、normalization、peak_detection、peak_windows、spectral_metrics、window_summary、ellipse_metrics。
目前 repo {regression['run']} 項、通過 {regression['run'] - regression['skipped']}、既有權限跳過 {regression['skipped']}；獨立 checks 共 {summary['known_answer_checks']} 項，正式 mutation {summary['mutants']} 類均有 assertion 揭露且無新 errors。執行數字由 SUMMARY／CHECKS／REGRESSION 產生。
部分 mutation 僅 checks 揭露，repo 欄為零的缺口保留於各 VERIFY；暫存 M0、兩欄 assertion／errors／exit 分開，errors／crash 不算 kill。
所有合成 trace／impact 均已執行；SPEC hash 不變。參考數值子集與其 mutation 另存 SPEC_CHECKS；executable checks／參考鑑別是在寫入實作後、首次正式執行前完成，同一 agent，不宣稱獨立 agent 盲實作。
SPEC_PRECHECK 保留浮點完全相等比原 SPEC 過嚴的參考 assertion；按既定容差修正 harness。CHECKS_PRECHECK 保留初版 cutoff 上移越過 Nyquist／窗加長越過支撐造成的 errors，未當 kill；最終採保持有效域的數值錯誤注入。
白名單 AST 純函式核對確認 candidate arm 退化、四點角忽略第四點、proximal-only offset 返回零及 Euler 輸出軸順序；moving 窗與座標往返亦有已知答案。這些是候選行為核對，不是正式修正方法核可。
方法全部暫定：上臂 cross_product_proposal、Euler 慣例、固定 height 選峰、秒窗、頻譜幅度／功率及 grid、橢圓 ratio／係數與群組權重均沒有研究預設。候選 adaptive15 selector／外層 pipeline 只做靜態來源盤點。
MVC 原路徑查明為原 fs 帶通→notch→abs→低通→歷史 Fourier resample→每試次單點 max→跨試次 max；RMS／moving 是別的分支。沒有重算真實 iMVC，沒有提升公式/cache 或通道 mapping 為正式 reference。
校正是叢集局部座標／虛擬肘與靜態旋轉 offset；沒有來源授權做 EMG 基線扣除或猜感測器係數。第六列參考姿勢不能自行升格正式值。
本輪只讀既有研究封存，沒有建立真實輸出或研究目錄操作紀錄；所有成功／INCOMPLETE 與舊 evidence 保持。start-1、analog index/fs、t_EMG=t_C3D-T、不重扣 first_frame、正式窗、EMG 重取樣與目標頻率均不變。
KB 已 fetch 並讀 origin/main a5cb69a；現有相關概念 judge=null，其他需求未建立，留 verification/kb-drafts，不擴寫限定其他專案的 KB queue。

下一步先讀 COMPUTATION_INVENTORY、十二份 SPEC／VERIFY 及 computation_inventory/SUMMARY／GUARDS。封存後不要重跑產生器覆寫 baseline；一般 checks 與 guards --verify 是唯讀，變更計算依 incremental mode 建立新證據。
真實逐通道 fs/cutoff 與訊號處理核對尚未執行：需同次來源／native fs、正式參數適用性及對應小範圍計算範圍；本輪合成值不是實際通道 fs。
完整單試次尚缺實際產出版本／模組解析、原 MVC 與校正姿勢來源、貼點／通道 mapping、正式 reference／公式策略、峰與頻譜方法／正式窗、完整時鐘與 missing 策略、延遲／漂移評估及重取樣決策。取得方法及來源後，須建立新驅動逐中間量驗收。
每套完整單試次驗收後才能擴至十二人與統計；本輪沒有這些執行。官方 Delsys 來源事實接受，舊五項 NOT_RUN 原狀保留，受控重新匯出不阻擋獨立單元。
'''
    with progress.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('PASS generated VERIFY and handoff:', len(rows), 'units,', summary['known_answer_checks'], 'checks,', summary['mutants'], 'mutants.')


if __name__ == '__main__':
    main()
