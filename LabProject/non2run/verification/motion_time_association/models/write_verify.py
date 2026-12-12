"""Assemble VERIFY from executed synthetic outputs, never hand-transcribed values."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from engineering import privacy_leaks, scrub  # D018 rerun onward: path scrub + privacy check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace-tool', type=Path, required=True)
    args = parser.parse_args()
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT/'tools'), str(HERE.parent/'validation'))))
    checks = subprocess.run([sys.executable, '-c',
        "import json;from checks import check_numerics;from cohort_checks import check_cohorts;"
        "from motion_time_association_models import fit_model,prepare_cohorts;"
        "print(json.dumps(dict(numerics=list(check_numerics(fit_model)),cohorts=list(check_cohorts(prepare_cohorts)))))"],
        text=True, capture_output=True, env=environment, check=True)
    acceptance = json.loads(checks.stdout)
    tests = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT/'tests'),
        '-p', 'test_motion_time_association_models.py', '-v'], capture_output=True, text=True, env=environment)
    trace = subprocess.run([sys.executable, str(args.trace_tool), 'render', str(HERE/'trace_synthetic.json'),
        '--vars', 'legacy_family,degrees,simultaneous,denominator,r', '--predict', 'simultaneous,r', '--doc-dir', str(HERE)],
        text=True, capture_output=True, check=True)
    mutations = json.loads((HERE/'mutation_results.json').read_text(encoding='utf-8'))
    passed_mutants = sum(row['killed_by_assertion_without_error'] for row in mutations[1:])
    all_pass = tests.returncode == 0 and passed_mutants == len(mutations)-1 and all(
        result['exit_code'] == 0 for result in (mutations[0]['repo_tests'], mutations[0]['independent_checks']))
    hashes = {str(path.relative_to(ROOT)).replace('\\', '/'): sha256(path.read_bytes()).hexdigest()
        for path in [ROOT/'tools/motion_time_association_models.py', ROOT/'tools/performance_motion.py',
                     ROOT/'tools/angle_emg_score.py', ROOT/'tests/test_motion_time_association_models.py',
                     HERE.parent/'SPEC.md', HERE.parent/'analysis_config.json']}
    evidence = dict(utc=datetime.now(timezone.utc).isoformat(), status='PASS' if all_pass else 'FAIL',
        acceptance=acceptance, repo_tests=dict(exit_code=tests.returncode, stdout=scrub(tests.stdout), stderr=scrub(tests.stderr)),
        controlled_mutants=passed_mutants, total_mutants=len(mutations)-1, hashes=hashes,
        method_status='PROVISIONAL', researcher_status_judge=None)
    text = json.dumps(evidence, ensure_ascii=False, indent=2)
    if privacy_leaks(text):  # never write leaked text
        raise SystemExit('PRIVACY_CHECK_FAILED:verification_results')
    (HERE/'verification_results.json').write_text(text, encoding='utf-8')
    rows = '\n'.join('| '+row['name']+' | '+ ' | '.join(str(v) for v in (
        row['repo_tests']['assertion_failures'], row['repo_tests']['errors'], row['repo_tests']['exit_code'],
        row['independent_checks']['assertion_failures'], row['independent_checks']['errors'],
        row['independent_checks']['exit_code'], row['killed_by_assertion_without_error']))+' |' for row in mutations)
    document = f'''# 動作時間關聯模型 · 檢核

> Base 8e6cace；新增純計算程式，舊kernel byte保持；本單元只含合成輸入，沒有執行研究資料關聯。

## 1. 實作與方法分開

執行驗收狀態 `{evidence['status']}`；數值已知答案 {len(acceptance['numerics'])}、集合判準 {len(acceptance['cohorts'])}；受控突變 {passed_mutants}/{len(mutations)-1}。實測輸出與版本見 [verification_results.json](verification_results.json)。
方法層維持 PROVISIONAL，researcher judge=null、獨立速度／片段真值未建立；工程PASS不代表門檻或量測有效。

## 2. 符號與接口

| 符號 | 程式變數 | 單位／粒度 |
|---|---|---|
| y | outcome | 每錄製原Score／accuracy／hittcount |
| x | metric | fraction／mm/s，每次一個 |
| G,n,k | n_subjects,n_observations,parameters | 受試者／錄製／參數數 |
| beta | beta,coefficients[metric_W].estimate | outcome／原metric |
| r | partial_r | nuisance殘差normalized dot，無單位 |

公共函式：fit_model、prepare_cohorts、fit_models、summarize_sensitivity、model_schema。新增family所有係數均重算；stress遞迴移除推論欄位。summary只作scenario對同T軸baseline差；上層以完整六T模型列呈現T依賴，不指定primaryT。

## 3. 執行追蹤

以下為trace.py render原文；四例均為人工資料，所有可預測值保持折疊。

{trace.stdout}

## 4. 合成驗收與突變

```text
{tests.stderr.strip()}
```

| mutant | repo assertions | repo errors | repo exit | independent assertions | independent errors | independent exit | assertion kill |
|---|---:|---:|---:|---:|---:|---:|---|
{rows}

完整stdout/stderr在 [mutation_results.json](mutation_results.json)。初輪common-first-scenario在下游fit觸發ValueError，未算kill，保留 [mutation_round_01.json](mutation_round_01.json)；在同一測試fit前加入手列共同IDs斷言後全量重跑。沒有改production迎合突變。
獨立check來源為validation/checks.py與cohort_checks.py；implementer未讀scratch reference。mutation涉及舊helper時只改暫存副本。

## 5. 方法項與學習需求

| 決策 | 替代方案 | 合成影響輸出 | 依賴概念 | researcher judge | 判定 |
|---|---|---|---|---|---|
| 人內FE與條件調整 | pooled／省條件 | impact_synthetic.json condition_adjustment；raw-r及no-adjust mutants | within/conditioning | null | PROVISIONAL |
| CR1與t(G−1)，至少六人 | 無CR1／normal／五人 | CR1、normal、row-score mutants；impact few_clusters | small-cluster inference | null | PROVISIONAL |
| 96／144固定家族 | 舊8／12或縮家族 | impact multiplicity；legacy-family mutant | multiplicity | null | PROVISIONAL |
| metric×endpoint各自common及available | 跨metric合裁／單T | impact common_vs_available；cohort faults | missingness/cohort | null | PROVISIONAL |
| threshold/rules/markers/filter僅探索 | 物理狀態或因果解讀 | 此單元沒有外部真值；stress不得輸出推論 | measurement validity | null | PROVISIONAL |

影響數值全部由 [impact.py](impact.py) 產生於 [impact_synthetic.json](impact_synthetic.json)，標示人工假設輸入；沒有研究通過閾值。
學習需求留本專案：within/conditioning、small-cluster inference、multiplicity、missingness/cohort、measurement validity。需要研究者判斷適切性；不更新KB或理解狀態。

## 6. 範圍與限制

保留原不可估、缺端點、None median、B與非B個人門檻、完整6480 slots及名單。NaN/inf、字串、bool、重複與跨設定衝突拒絕；None先嚴格驗證再轉內部numeric dtype。
trace覆蓋primitive四路；完整cohort迴圈以手列集合檢核，未宣稱逐錄製全管線line trace。原kernel的近零／collinearity gate及CR1小群聚近似保持既有限制。
沒有未調整、LOSO或instrument真實子模型；adjust=False只供合成混雜判準。沒有時間三段關聯、B contrasts、M2或原主分析。
實際研究資料使用前仍須root來源preflight、code/config版本freeze及獨立重算；本證據沒有真實數字或IDs。

## 7. 版本

```json
{json.dumps(hashes, ensure_ascii=False, indent=2)}
```

## 8. 研究者判定

| 項目 | researcher judge | 決定 |
|---|---|---|
| 方法適切性與最終保留 | | |
'''
    if privacy_leaks(document):
        raise SystemExit('PRIVACY_CHECK_FAILED:VERIFY')
    (HERE/'VERIFY.md').write_text(document, encoding='utf-8')
    print(json.dumps({key: evidence[key] for key in ('status', 'controlled_mutants', 'total_mutants', 'hashes')}, ensure_ascii=False))
    return 0 if all_pass else 1


if __name__ == '__main__':
    raise SystemExit(main())
