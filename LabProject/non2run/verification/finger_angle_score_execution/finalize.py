"""Generate synthetic VERIFY and check repository isolation plus immutable study seals."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1];REPO=UNIT.parents[1]
sys.path.insert(0,str(UNIT/'tools'))
from reproduction_io import dump,load,sha,verify_archive,source,snapshot,provenance


def trace_render(path,variables,predict,lines=None):
    tool=Path.home()/'.codex/skills/sci-code-verify/scripts/trace.py'
    # Sandbox account HOME can differ; caller supplies the actual skill tool path.
    tool=TRACE_TOOL
    cmd=[sys.executable,'-B',str(tool),'render',str(path),'--vars',variables,'--predict',predict,'--doc-dir',str(path.parent)]
    if lines:cmd+=['--lines',lines]
    return subprocess.check_output(cmd,text=True,encoding='utf-8')


def documents():
    acceptance=load(HERE/'ACCEPTANCE_COMBINED.json');reg=load(HERE/'REGRESSION_IO.json')
    if not acceptance['all_discriminated']:raise AssertionError('Acceptance failed')
    for name in ('finger_angle_score_execution','finger_angle_statistics'):
        unit=UNIT/'verification'/name;a=acceptance[name]
        kind='四點角度／來源配對' if name.endswith('execution') else '人內／人間統計'
        prose=[f'# {kind} · VERIFY',
          '基線 eb0f80e；研究者本輪定義與限制見 SPEC；KB origin/main 本輪fetch，judge未提升。',
          '## 1. 結論',
          '實作層：新合成判準與獨立函式庫核對通過；真實代表、全批、來源及模型核對見研究目錄新封存。方法層維持暫定，沒有代填研究者理解或judge。',
          '## 2. 符號',
          '`u=I2−I1, v=M2−M1, theta=3D degrees; theta_W=條件角度−個人平均; theta_B=個人平均−總平均; beta_W=Score/degree`。',
          '## 3. 合成執行追蹤（工具原文）']
        if name.endswith('execution'):
            rendered=trace_render(unit/'trace_synthetic.json','raw,filtered,u,v,angles','u,v,angles')
        else:
            rendered=trace_render(unit/'trace_accepted.json','endpoint,vals,row,result','row,result')
            # Only the numerical model lines; avoid the large return dictionary.
            rendered+='\n'+trace_render(unit/'trace_model.json','x,parameters,se,ratio,covariance','parameters,se,ratio','60-92')
        prose.append(rendered)
        prose+=['## 4. 執行檢查',
          '| 欄位 | tests | assertion | errors | exit |','|---|---:|---:|---:|---:|']
        for label,r in [('M0 repo',a['M0']['repo']),('M0 checks',a['M0']['checks']),('全回歸',reg)]:
            prose.append(f'| {label} | {r["run"]} | {len(r["assertions"])} | {len(r["errors"])} | {r["exit_code"]} |')
        prose += ['','| mutation | repo新assertions | checks新assertions | repo/checks errors | repo/checks exit |','|---|---:|---:|---|---|']
        for m in a['mutants']:
            r,c=m['repo'],m['checks']
            prose.append(f'| {m["name"]} | {len(r["new_assertions"])} | {len(c["new_assertions"])} | {len(r["new_errors"])} / {len(c["new_errors"])} | {r["exit_code"]} / {c["exit_code"]} |')
        prose+=['M0 reds按test ID扣除；crash/error不是成功揭露。前版pair_by_position有error而非assertion，未當通過；初版與中間ACCEPTANCE原樣保留。',
          '另有IO_INCREMENT：通道decoder-surrogate造成UTF-8序列化失敗；可逆JSON escape、metadata結構及拒絕覆寫三類mutation各由assertion揭露。AST證明角度/模型數值步驟未改，原研究INCOMPLETE保留，recovery逐bytes接續，不重算角度/模型。',
          '統計彙整的主要完整性欄僅angle/Score，次要缺值只阻擋自身endpoint；此規則在真實角度前固定，trace_accepted與原trace差異見TRACE_DIFF/TRACE_INCREMENT，合成平均與集合不變。',
          '角度採SciPy cosine distance/BA filtfilt/scalar atan2；統計採手算人內斜率/獨立block GLS與一維REML profile，Wald CI與多重比較另驗。[執行驗證 checks.py、ACCEPTANCE_ACCEPTED.json]',
          'SPEC先寫，repo判準先於實作；暫存解析參考數值子集鑑別及獨立check module在實作後、真實角度前完成；同agent，不宣稱盲實作。SPEC_REFERENCE只驗數值子集，不等同完整來源契約。',
          '## 5. 方法與impact',
          '| 決策 | 替代 | impact | 概念／judge | 判定 |','|---|---|---|---|---|',
          '| 四點3D時間mean、既有截窗後濾波 | 最大角/忽略第四點/先濾整段 | 下方IMPACT | marker-segment-angle未建立；residual-analysis-cutoff=null | 研究量按使用者，生理與方法暫定 |',
          '| 人內/間分解、REML/Wald、條件調整分列 | pooled/小樣本校正/只挑顯著 | 下方IMPACT | repeated-measures-association等未建立 | 暫定；非因果 |',
          '```json',json.dumps(load(unit/'IMPACT.json'),ensure_ascii=False,indent=2),'```',
          '## 6. 學習與缺件',
          '見 ../finger_angle_score_execution/KB-NEEDS.md；不改只收NTSU的KB queue，不代寫理解。貼點、計分時間戳、Score算法、歷史runtime及EMG/MVC具體缺件留研究報告。',
          '來源預檢缺表現值/手指無效後、未看角度結果前，依使用者有效配對指示明列缺失規則；不宣稱規則在未知缺值時已預註冊。',
          '## 7. 導航','[SPEC](SPEC.md) · [checks](checks.py) · [impact](impact.py)；真實值/CI/例外/圖只在研究目錄。',
          '## 8. 研究者判定','| 項 | 判定與依據 |','|---|---|','| 方法judge／生理解讀 | 待研究者填寫，未代填 |']
        (unit/'VERIFY.md').write_text(('\n\n'.join(prose)+'\n').replace('|\n\n|','|\n|'),encoding='utf-8',newline='\n')
    kb='''# 本輪學習需求（不代寫理解）

KB origin/main於本輪fetch後唯讀。既有residual-analysis-cutoff judge=null；以下其餘概念未建立。
KB queue只收NTSU檢核，本專案需求留此，不新增KB分支或寫入別的專案。

| concept | 為何需要 | 卡住的方法項 | 閱讀入口 |
|---|---|---|---|
| marker-segment-angle | 四標記角與純外展的區別、貼點影響 | M1 | 本輪SPEC及貼點原紀錄（尚缺） |
| residual-analysis-cutoff | 濾波與邊界設定適切性 | M2 | KB既有reading guide |
| repeated-measures-association | 人內/人間估計不同問題 | S1 | 統計SPEC、within/pooled合成impact |
| mixed-model-small-sample-inference | REML/Wald小群組CI限制 | S2 | statsmodels MixedLM文件、profile oracle；專家判定未取得 |
| confounding-vs-conditioning | 產品調整改變estimand | S3 | 本輪兩模型SPEC；不以結果代替因果設計 |

未填寫任何explain/judge/predict，沒有新的human-verified主張。
'''
    (HERE/'KB-NEEDS.md').write_text(kb,encoding='utf-8')


def guards(root,stages):
    baseline=load(HERE/'BASELINE.json')
    old_environment=load(UNIT/'verification/timing/ENVIRONMENT.json')['environment']
    current=provenance()
    normal=lambda d:{k.lower().replace('_','-'):v for k,v in d.items()}
    if (normal(old_environment['packages'])!=normal(current['packages']) or old_environment['python']!=current['python']):
        raise AssertionError('Locked analysis environment changed')
    dump(HERE/'ENVIRONMENT_CHECK.json',dict(locked_packages_equal=True,python_equal=True,
        lock_sha256=current['lock_sha256'],no_dependencies_installed_or_updated=True))
    for name,digest in baseline['existing_hashes'].items():
        if sha(UNIT/name)!=digest:raise AssertionError('Pre-existing source/evidence changed: '+name)
    for name,record in baseline['worktree'].items():
        if name!='LabProject/non2run/PROGRESS.md' and sha(REPO/name)!=record['sha256']:
            raise AssertionError('Pre-existing worktree changed')
        expected=record['index_b64']
        if expected is not None:
            indexed=subprocess.check_output(['git','show',':'+name],cwd=REPO,stderr=subprocess.PIPE)
            if indexed!=base64.b64decode(expected):raise AssertionError('Pre-existing index changed')
    evidence=load(HERE/'ACCEPTANCE_COMBINED.json')
    for name,digest in evidence['sources'].items():
        if sha(UNIT/name)!=digest:raise AssertionError('Accepted source changed: '+name)
    study=[]
    for path in stages:
        p=source(root,str(path.absolute().relative_to(root)));verify_archive(p)
        study.append(dict(path=p.relative_to(root).as_posix(),seal_sha256=sha(p/'FINAL_HASHES.json')))
        run_path=p/'run.json'
        if run_path.exists():
            run=load(run_path)
            for name,expected in run.get('source_snapshots',{}).items():
                if snapshot(source(root,name))!=expected:raise AssertionError('Archived raw source drift')
            references=list(run.get('prior_archives',[]))
            references += [run[key] for key in ('heading','preflight','analysis','independent')
                           if isinstance(run.get(key),dict) and 'path' in run[key] and 'seal_sha256' in run[key]]
            for ref in references:verify_archive(source(root,ref['path']),ref['seal_sha256'])
    review=load(UNIT/'verification/finger_angle_score/REVIEW.json')
    for suffix,digest in review['study_seals'].items():
        verify_archive(root/('6.Reproducibility/finger_angle_score_preflight_20261202_'+suffix),digest)
    incomplete=root/'6.Reproducibility/finger_angle_score_preflight_20261202_05'
    previous=load(root/'6.Reproducibility/finger_angle_score_preflight_20261202_06/run.json')['prior_attempt']['files']
    if {p.relative_to(incomplete).as_posix():sha(p) for p in incomplete.rglob('*') if p.is_file()}!=previous:
        raise AssertionError('Old INCOMPLETE changed')
    original=load(UNIT/'verification/finger_angle_score/SOURCE_EVIDENCE.json')
    for path,info in original['candidate_sources'].items():
        raw=subprocess.check_output(['git','show',info['commit']+':'+path],cwd=REPO)
        if hashlib.sha256(raw).hexdigest()!=info['sha256']:raise AssertionError('Historical candidate hash mismatch')
    paths=[*(UNIT/'tools').glob('finger_angle*.py'),*(UNIT/'tests').glob('test_finger_angle*.py')]
    for directory in (HERE,UNIT/'verification/finger_angle_statistics'):
        paths.extend(p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    hashes={}
    for p in sorted(set(paths)):
        if p.name in ('EVIDENCE_HASHES.json','GUARDS.json'):continue
        text=p.read_bytes().decode('utf-8-sig')
        if '\ufffd' in text or '\x00' in text:raise AssertionError('Encoding corruption')
        if p.suffix=='.py':ast.parse(text)
        if p.suffix=='.json':json.loads(text)
        if str(root).replace('\\','/') in text.replace('\\','/'):
            raise AssertionError('Absolute study path leaked')
        hashes[p.relative_to(UNIT).as_posix()]=sha(p)
    dump(HERE/'EVIDENCE_HASHES.json',hashes)
    dump(HERE/'GUARDS.json',dict(utf8=True,python_ast=True,synthetic_only_new_evidence=True,
        old_scientific_evidence_unchanged=True,preexisting_staged_and_unstaged_preserved=True,
        historical_candidate_hashes_verified=True,old_score_preflight_seals_verified=True,
        new_study_archives=study,acceptance_sha256=sha(HERE/'ACCEPTANCE_COMBINED.json'),
        formal_EMG_percent_MVC=False,method_judge='NOT_PROMOTED'))
    print('ENCODING_ISOLATION_SOURCE_AND_ARCHIVE_GUARDS_PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trace-tool',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--stage',type=Path,action='append',required=True)
    a=p.parse_args();TRACE_TOOL=a.trace_tool
    documents();guards(a.data_root.absolute(),a.stage)
