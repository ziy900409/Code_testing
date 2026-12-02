"""MR verification documents, unchanged-source guards, and scoped documentation append."""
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
from reproduction_io import dump,load,sha,snapshot,source,verify_archive,provenance


def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,stderr=subprocess.PIPE)


def render(tool,path,variables,predict,lines=None):
    args=[sys.executable,'-B',str(tool),'render',str(path),'--vars',variables,'--predict',predict,'--doc-dir',str(HERE)]
    if lines:args+=['--lines',lines]
    return subprocess.check_output(args,text=True,encoding='utf-8')


def documents(tool):
    a=load(HERE/'ACCEPTANCE.json');r=load(HERE/'REGRESSION.json')
    if not a['all_discriminated'] or r['exit_code']!=0:raise AssertionError('MR acceptance or regression failed')
    common=['基線0b106ae；研究者更正M–R，舊I–M完整保留；SPEC先於本輪新實作/真實角度。KB judge維持null/未建立，不代填理解。',
        '實作層：已知答案、M0/mutation與獨立函式庫通過。方法層：按研究者明示定義與原設定執行，生理解讀與小樣本適切性暫定。',
        '研究者已看過舊I–M結果，本輪是同資料的定義更正再分析，不稱獨立重複驗證。真實資料/值/圖只在研究root。']
    units=[('angles','M–R四標記角度','finger_mr_angle.py',render(tool,HERE/'trace_synthetic.json','raw,u,v,angles','u,v,angles'),
            'u=M2−M1、v=R2−R1，各N×3；angle N，degree[0,180]；mean/timeSD依SPEC。'),
           ('membership','完整來源受試者與有效配對集合','finger_mr_cohort.py',render(tool,HERE/'trace_cohort.json','people,included,missing,excluded','included,excluded'),
            'selected=全部原選定來源，metrics=成功角度；每人四條件完整才納入，整人無Score亦列EXCLUDED。'),
           ('plot_band','中心化斜率信賴帶','finger_mr_plot_stats.py',render(tool,HERE/'trace_synthetic.json','x,z,prediction,half','prediction,half'),
            'estimate=beta*x、half=z*SE*abs(x)；主圖family1、次要family3；是斜率CI，不是個別預測區間。')]
    for slug,title,module,trace,symbols in units:
        lines=['# '+title+' · VERIFY',*common,'## 符號與契約',symbols,'## 合成trace（工具原文）',trace,
          '## M0與回歸（執行產物）','| scope | run | assertions | errors | exit |','|---|---:|---:|---:|---:|']
        for label,value in [('M0 repo',a['M0']['repo']),('M0 checks',a['M0']['checks']),('全回歸',r)]:
            lines.append(f'| {label} | {value["run"]} | {len(value["assertions"])} | {len(value["errors"])} | {value["exit_code"]} |')
        lines+=['## 本單元mutation','| injection | repo新assertions | checks新assertions | repo/checks新errors | repo/checks exit |','|---|---:|---:|---|---|']
        for mutant in a['mutants']:
            if mutant['module']!=module:continue
            repo,checks=mutant['repo'],mutant['checks']
            lines.append(f'| {mutant["name"]} | {len(repo["new_assertions"])} | {len(checks["new_assertions"])} | {len(repo["new_errors"])} / {len(checks["new_errors"])} | {repo["exit_code"]} / {checks["exit_code"]} |')
        lines += ['按test ID扣M0 reds，errors/退出碼分欄，crash不算kill；checks另有SciPy cosine distance oracle。',
          '## 方法與impact','| 決策 | 替代 | impact | 概念／judge | 判定 |','|---|---|---|---|---|',
          '| M–R與同一有效配對集合 | 舊I–M/漏列整人缺值 | IMPACT.json | marker-segment-angle、repeated-measures／未建立 | 定義按研究者；方法暫定 |',
          '| mean/timeSD、截窗後濾波與模型CI | max/先濾整段/預測帶 | SPEC與既有證據、新band checks | residual-analysis-cutoff=null；其他未建立 | 暫定，不依結果改設定 |',
          '```json',json.dumps(load(HERE/'IMPACT.json'),ensure_ascii=False,indent=2),'```',
          '## 限制與導航','原angle_between/filtering/統計/CM/REML oracle單元未修改，不重跑舊證據產生器。代表與全批原C3D/BA/scalar核對、Decimal/REML/GLS另封存研究區。',
          '[SPEC](SPEC.md) · [checks](checks.py) · [trace diff](TRACE_DIFF.md) · [KB需求](KB-NEEDS.md)',
          '## 研究者判定','| 方法項 | 判定與依據 |','|---|---|','| 生理意義/模型適切性 | 待研究者填寫，未代填 |']
        (HERE/('VERIFY_'+slug+'.md')).write_text(('\n\n'.join(lines)+'\n').replace('|\n\n|','|\n|'),encoding='utf-8')
    overview=['# M–R更正與內部簡報 · 驗收總覽',*common,
        '[角度](VERIFY_angles.md) · [納入集合](VERIFY_membership.md) · [圖表CI帶](VERIFY_plot_band.md)',
        '合成版型嘗試全部保留：_01為path組合括號錯誤，_02為字型缺Unicode minus，_03修正後通過；不把前版失敗算通過，不改統計。',
        '完整數字見ACCEPTANCE/REGRESSION；舊證據hash、來源/新舊封存及UTF-8由GUARDS驗，index/commit bytes另以獨立index核對。']
    (HERE/'VERIFY.md').write_text('\n\n'.join(overview)+'\n',encoding='utf-8')
    (HERE/'KB-NEEDS.md').write_text('# 方法學習需求\n\n沿用本session已讀KB origin/main及judge狀態；KB queue只收NTSU，本專案不寫入。\n\n| concept | why | items | status/reading |\n|---|---|---|---|\n| marker-segment-angle | 四標記角/純外展/貼點不同 | M1 | 未建立；SPEC、貼點原紀錄未取得 |\n| repeated-measures-association | 人內/人間及完整納入 | M2 | 未建立；既有統計SPEC與合成impact |\n| uncertainty-display | 斜率CI/CM/同時CI/預測區間不同 | P1 | 未建立；新band checks與既有CM SPEC |\n\n未代寫explain/judge/predict或human-verified主張。\n',encoding='utf-8')


def append_handoff():
    text='''

## 中指–無名指 M–R 定義更正與內部簡報（2026-12-02）

本節更新本專案當前研究量：研究者明確更正為R.M.Finger2−R.M.Finger1與R.R.Finger2−R.R.Finger1的3D夾角。舊I–M結果/程式/證據/成功與INCOMPLETE均保留歷史，不改名冒充M–R；看過舊結果後同資料再分析，不稱獨立驗證。
新單元 `verification/finger_mr_score` 的SPEC/分單元VERIFY/trace/impact/M0/mutation為本輪驗收；native mapping由固定2ec841e literal核對為RMD1/RMD2/RRG1/RRG2，逐錄製唯一解析，未猜RRD或回退I標記。
入口 `tools/finger_mr_score_run.py preflight|run|verify`；重新預檢全部MR四標記，不沿用IM有效性。原正式20秒start−1、截窗後濾波、向量角mean/timeSD、試次等權/同一有效Score集合及統計方法不變。
研究封存依序為 `finger_mr_score_preflight_20261202_01`、`finger_mr_score_analysis_20261202_01`、`finger_mr_score_verify_20261202_01`。固定來源代表獨立核對先於全批，全部成功試次原C3D/BA/scalar核對及代表/批次逐bytes一致；Decimal/REML profile/GLS/ANOVA/CI另驗。
內部簡報入口為研究root `6.Reproducibility/finger_mr_score_briefing_20261202_01/REPORT.html`：三張16:9繁中主圖、逐人及模型診斷附圖、300dpi PNG與向量PDF、speaker_notes與完整可追溯資料連結。一般95%、CM人內95%、Bonferroni家族同時95%CI清楚區分，不畫個別預測帶或依p值加挑選。
新cohort_sets從全部來源名冊列INCLUDED/EXCLUDED，整人缺Score也明列，修復舊排除JSON漏列；所有n由實際集合產生，沒有固定12群組文字。新報告取代舊定義的當前解讀，但不覆寫舊封存。
主/敏感度/次要保留REML/BFGS/Wald與三項/六項Bonferroni設定；失敗狀態照實，KB judge未提升。角度非純外展、Score起訖/算法、缺失、小群組CI、系統/貼點及非因果限制保留。
Heading按新有效配對集合連同source SHA/原窗之封存primary。EMG/MVC同來源儲存QC引用原封存，貼點、同步/延遲/漂移、正式RMS與分母仍未決，不產正式RMS/%MVC；不阻擋MR支線。
沿用既有分析環境與已安裝字型，不安裝更新、不執行歷史driver、不聯絡第三方。合成圖初版兩個工程失敗與最終成功版保留；真實數值/識別/例外/圖僅存研究root。
只commit本輪bytes、不push，原staged/unstaged保留；舊科學單元/證據未改未重跑產生器，來源、新舊seal、UTF-8、資料隔離、index與commit bytes另驗。重跑要新階段，先讀本節及本輪SPEC/VERIFY/研究REPORT。
'''
    records={}
    for name in ('PROGRESS.md','REPRODUCTION_PLAN.md','ANALYSIS_ENVIRONMENT.md'):
        full='LabProject/non2run/'+name
        records[full]=dict(append_utf8=text,worktree_before_sha256=sha(UNIT/name),head_before_sha256=hashlib.sha256(git('show','HEAD:'+full)).hexdigest())
    dump(HERE/'DOC_APPEND.json',records)
    for name in records:
        with (REPO/name).open('ab') as stream:stream.write(text.encode('utf-8'))
    (HERE/'HANDOFF.md').write_text('# 本輪交接\n'+text,encoding='utf-8')


def guard(root,stages):
    baseline=load(HERE/'BASELINE.json')
    for name,value in baseline['existing_hashes'].items():
        if sha(UNIT/name)!=value:raise AssertionError('Old source/evidence bytes changed: '+name)
    additions=load(HERE/'DOC_APPEND.json')
    for name,r in baseline['worktree'].items():
        actual=(REPO/name).read_bytes();expected=base64.b64decode(r['worktree_b64'])
        if name in additions:expected+=additions[name]['append_utf8'].encode('utf-8')
        if actual!=expected:raise AssertionError('Pre-existing worktree bytes changed')
        if r['index_b64'] is not None and git('show',':'+name)!=base64.b64decode(r['index_b64']):raise AssertionError('Pre-existing index bytes changed')
    acceptance=load(HERE/'ACCEPTANCE.json')
    for name,value in acceptance['sources'].items():
        if sha(UNIT/name)!=value:raise AssertionError('Accepted MR source changed')
    smoke=load(HERE/'synthetic_figures_03/CHECKS.json')
    if not smoke['render_passed'] or smoke['plotting_source_sha256']!=sha(UNIT/'tools/finger_mr_briefing.py'):
        raise AssertionError('Final visual source not smoke-tested')
    old_guards=load(UNIT/'verification/finger_angle_score_execution/GUARDS.json')
    old_archives=[]
    for record in old_guards['new_study_archives']:
        verify_archive(source(root,record['path']),record['seal_sha256']);old_archives.append(record)
    current=provenance();old_environment=load(UNIT/'verification/timing/ENVIRONMENT.json')['environment']
    normalize=lambda d:{k.lower().replace('_','-'):v for k,v in d.items()}
    if normalize(old_environment['packages'])!=normalize(current['packages']) or old_environment['python']!=current['python']:
        raise AssertionError('Locked environment changed')
    verified=[];source_seen={}
    for path in stages:
        path=source(root,str(path.absolute().relative_to(root)));verify_archive(path)
        verified.append(dict(path=path.relative_to(root).as_posix(),seal_sha256=sha(path/'FINAL_HASHES.json')))
        run=load(path/'run.json')
        for name,value in run.get('source_snapshots',{}).items():
            if name in source_seen and source_seen[name]!=value:raise AssertionError('Different source snapshots across stages')
            if name not in source_seen and snapshot(source(root,name))!=value:raise AssertionError('Real input changed')
            source_seen[name]=value
        for key in ('analysis','independent','preflight','heading','prior_pairing','emg_qc_reference','mvc_reference'):
            record=run.get(key)
            if isinstance(record,dict) and 'path' in record and 'seal_sha256' in record:
                verify_archive(source(root,record['path']),record['seal_sha256'])
    old=ast.parse((UNIT/'tools/finger_angle_score.py').read_text(encoding='utf-8'))
    new=ast.parse((UNIT/'tools/finger_mr_angle.py').read_text(encoding='utf-8'))
    functions=lambda tree:{n.name:ast.dump(n) for n in tree.body if isinstance(n,ast.FunctionDef)}
    of,nf=functions(old),functions(new)
    if any(nf[n]!=of[n] for n in ('locate_four','window_four','analyse_four')):raise AssertionError('Unintended geometry algorithm drift')
    candidate=load(UNIT/'verification/finger_angle_score/SOURCE_EVIDENCE.json')['candidate_sources']['LabProject/function/gen_function_001.py']
    raw=git('show',candidate['commit']+':LabProject/function/gen_function_001.py')
    if hashlib.sha256(raw).hexdigest()!=candidate['sha256']:raise AssertionError('Native mapping source hash mismatch')
    dump(HERE/'REUSE.json',dict(three_angular_functions_AST_equal=True,role_constants_changed_by_researcher=True,
        unmodified_statistics_and_oracles_sha256={p:sha(UNIT/p) for p in ('tools/finger_angle_statistics.py','tools/kinematic_angles.py',
          'tools/filtering.py','tools/heading_analysis.py','verification/finger_angle_statistics/oracle.py')},
        native_mapping_source=candidate,old_scientific_evidence_generators_rerun=False,locked_environment_unchanged=True))
    paths=[*(UNIT/'tools').glob('finger_mr*.py'),*(UNIT/'tests').glob('test_finger_mr*.py'),
           *(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)]
    hashes={}
    for p in sorted(set(paths)):
        if p.name in ('EVIDENCE_HASHES.json','GUARDS.json'):continue
        if p.suffix in ('.py','.md','.json','.txt'):
            text=p.read_bytes().decode('utf-8-sig')
            if '\ufffd' in text or '\x00' in text:raise AssertionError('Encoding corruption')
            if p.suffix=='.py':ast.parse(text)
            if p.suffix=='.json':json.loads(text)
            if str(root).replace('\\','/') in text.replace('\\','/'):raise AssertionError('Absolute study root leaked into new committed content')
        hashes[p.relative_to(UNIT).as_posix()]=sha(p)
    dump(HERE/'EVIDENCE_HASHES.json',hashes)
    dump(HERE/'GUARDS.json',dict(utf8=True,python_ast=True,synthetic_only_new_evidence=True,preexisting_worktree_and_index_preserved=True,
        previous_scientific_files_and_evidence_unchanged=True,old_archives_verified=old_archives,new_archives_verified=verified,
        real_source_snapshots_equal=True,MR_definition=True,plot_source_smoke_and_real_render_passed=True,
        formal_EMG_percent_MVC=False,method_judge='NOT_PROMOTED'))
    print('MR_ENCODING_ISOLATION_SOURCE_AND_ARCHIVE_GUARDS_PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trace-tool',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--stage',type=Path,action='append',required=True);a=p.parse_args()
    documents(a.trace_tool);append_handoff();guard(a.data_root.absolute(),a.stage)
