"""Traditional Chinese report from fixed result tables; figures carry explicit estimands."""
import html
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import stats
from matplotlib import font_manager, ft2font
from matplotlib.figure import Figure
import matplotlib
from PIL import Image, ImageStat

from angle_emg_score_report import tab, picture, finish, person_plot
from angle_emg_score_run import save
from performance_motion import TASKS, METRICS
from reproduction_io import load

LABELS = {'heading_area':'手指相對滑鼠 heading 面積（mm²）',
          'mr_angle_sd':'M–R 角度時間 SD（度）', 'mr_angle_mean':'M–R 平均角度（度）',
          'Score':'Score（原單位）', 'accuracy':'accuracy（百分點）', 'hittcount':'擊殺數（原始計數）'}
COLORS = {'B':'#0072b2', 'I':'#d55e00', 'DA':'#009e73', 'HS':'#cc79a7'}


def task_axes(figure, tasks=TASKS):
    """One visible axis per task; callers must never silently truncate a zip."""
    return figure.subplots(1, len(tasks), squeeze=False).ravel()


def coverage_sections(frame, score):
    """Explicit endpoint-specific missingness; descriptive tables never change model sets."""
    endpoints=[];motion=[]
    for task in TASKS:
        sf=score[score.task==task];mf=frame[frame.task==task]
        for endpoint in ('Score','accuracy','hittcount'):
            available=endpoint!='hittcount' or task in ('LargeFlick','SmallFlick')
            valid=pd.to_numeric(sf[endpoint],errors='coerce').notna() if available else pd.Series(False,index=sf.index)
            endpoints.append(dict(任務=task,端點=endpoint,原成績列數=len(sf),有效筆數=int(valid.sum()),
                缺失或無效筆數=int((~valid).sum()),有效人數=sf.loc[valid,'subject'].nunique(),
                狀態='AVAILABLE_WITH_ENDPOINT_SPECIFIC_VALIDITY' if available else 'NOT_AVAILABLE_COLUMN'))
        motion.append(dict(任務=task,原動作錄製數=len(mf),heading有效筆數=int(mf.heading_area.notna().sum()),
            角度有效筆數=int(mf.mr_angle_sd.notna().sum())))
    parts=['<h2>各端點缺資料與分析集合</h2>',tab(pd.DataFrame(endpoints)),tab(pd.DataFrame(motion)),
        '<p>每個端點依原cells及自身有效性保留；表中的缺失或無效包括來源缺值／非數值，缺欄另列NOT_AVAILABLE_COLUMN。'
        'SmallFlick的來源Score缺值不補造；M2重建只能恢復heading可用性，不能恢復缺少的成績。'
        'heading有效錄製數不等於Score—動作模型有效配對數；模型還需要有效Score及每人B與非B條件。'
        'heading缺失不裁減可用成績、角度或跨試次成績SD。</p>']
    if 'mr_angle_mean' in frame:
        means=frame.groupby(['task','condition','subject'],as_index=False).mr_angle_mean.mean()
        descriptive=means.groupby(['task','condition'],as_index=False).agg(有效人數=('mr_angle_mean','count'),
            平均角度_度=('mr_angle_mean','mean'),跨人SD_度=('mr_angle_mean','std'))
        parts += ['<h3>M–R平均角度：僅描述</h3>',tab(descriptive),
            '<p>先在各人的任務／條件內平均有效錄製，再以受試者等權描述；跨人SD為ddof=1。'
            '這不是主要動作指標，也沒有新增平均角度假設或檢定。</p>']
    return parts


def findings(main, contrasts, repeats):
    parts = ['<h2>四任務結果與判讀</h2>']
    for task in TASKS:
        rows = main[main.task == task]
        estimated = rows[rows.status == 'ESTIMATED']
        significant = estimated[pd.to_numeric(estimated.p_bonferroni,errors='coerce') < .05]
        selected = contrasts[(contrasts.task == task) & (contrasts.metric == 'Score') & (contrasts['set'] == 'all_valid')]
        parts.append(f'<h3>{task}</h3><p>Score—動作模型：可估{len(estimated)}/{len(rows)}項，A1校正後達0.05者{len(significant)}項。'
                     '方向與不確定性見效果表；未達門檻或未顯著不能解讀為沒有關聯。</p>')
        for _,r in significant.iterrows():
            parts.append(f'<p>{html.escape(str(r.metric))}增加時，Score伴隨'
                f'{"增加" if r.estimate > 0 else "減少"}；人內斜率 {r.estimate:.4g}，'
                f'家族同時95%CI [{r.simultaneous_ci_low:.4g}, {r.simultaneous_ci_high:.4g}]，校正p={r.p_bonferroni:.4g}。</p>')
        parts.append(tab(selected[['comparator','n_pairs','mean_difference','simultaneous_ci_low','simultaneous_ci_high','p_bonferroni','status']]))
        s = repeats[(repeats.task == task) & (repeats.endpoint == 'Score')]
        if task == 'GridShot': parts.append('<p>無重複成績，跨試次一致性無法估計；NOT_ESTIMABLE_NO_REPEATS。</p>')
        else:
            desc = s.groupby('condition',as_index=False).agg(people=('subject','size'),
                complete_people=('complete','sum'),mean_person_score=('mean','mean'),mean_person_sd=('sd','mean'),median_person_sd=('sd','median'))
            parts.append(tab(desc))
            parts.append('<p>跨試次SD為描述，不能由較小SD自行判定整體表現較佳。</p>')
        if task == 'SmallFlick': parts.append('<p>SmallFlick獨立呈現，沒有預設為穩定或靈活任務；M2遮擋的敏感度影響另列。</p>')
    parts.append('<p>原研究假設保留：B在LargeFlick更穩定，在SmallTrack／GridShot保有靈活性。'
                 '本輪SD只描述，margin未定；這些結果尚不能判定假設成立。不同任務的原始Score未直接合併比較高低。</p>')
    return parts


def report(out):
    out = Path(out)
    config = load(out/'analysis_config.json')
    frame = pd.DataFrame(load(out/'recordings.json'))
    models = load(out/'models.json')
    contrasts = pd.DataFrame(load(out/'contrasts.json'))
    repeats = pd.DataFrame(load(out/'repeatability.json'))
    score = pd.DataFrame(load(out/'source_manifest.json')['scores'])
    folder = out/'figures'; folder.mkdir()
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ('Microsoft JhengHei', 'Noto Sans CJK TC', 'Microsoft YaHei') if name in available), None)
    if font is None: raise ValueError('CHINESE_REPORT_FONT_UNAVAILABLE')
    matplotlib.rcParams.update({'font.family':[font, 'DejaVu Sans'], 'font.size':9,
        'svg.fonttype':'none', 'axes.unicode_minus':False, 'axes.spines.top':False, 'axes.spines.right':False})
    pictures = []
    for model in models:
        if model['outcome'] != 'Score': continue
        key, task, metric = model['key'], model['task'], model['metric']
        sf = pd.read_csv(out/'models'/key/'subset.csv')
        person_plot(folder, key+'_within', sf, metric, 'Score', task+'｜同一人內的成績與動作',
                    LABELS[metric]+'（減個人平均）', LABELS['Score']+'（減個人平均）')
        pictures.append((key+'_within', task+'：各人置中散點僅描述，不疊加條件調整模型線。'))
        fig = Figure(figsize=(12, 4), layout='constrained'); axes = fig.subplots(1, 3)
        if model['status'] == 'ESTIMATED':
            d = pd.read_csv(out/'models'/key/'diagnostics.csv')
            for condition, color in COLORS.items():
                z = d[d.condition == condition]
                axes[0].scatter(z[metric+'_partial'], z[metric+'_y_partial'], c=color, s=12, alpha=.65, label=condition)
            beta = model['coefficients'][metric+'_W']['estimate']
            x = np.array([d[metric+'_partial'].min(), d[metric+'_partial'].max()])
            axes[0].plot(x, beta*x, color='#333333', lw=1)
            axes[0].legend(frameon=False, ncol=4, fontsize=7)
            dots = axes[1].scatter(d.fitted, d.residual, c=d.leverage, s=12, cmap='viridis')
            fig.colorbar(dots, ax=axes[1], label='槓桿值')
            axes[1].axhline(0, color='#aaaaaa')
            (theoretical, ordered), _ = stats.probplot(d.residual, dist='norm')
            axes[2].scatter(theoretical, ordered, s=12)
        else:
            for ax in axes: ax.text(.5, .5, '不可估計：'+model.get('reason', ''), ha='center', va='center', transform=ax.transAxes, wrap=True)
        axes[0].set(xlabel='條件與個人調整後 '+LABELS[metric], ylabel='調整後 Score', title='Partial 圖（僅實際支撐範圍）')
        axes[1].set(xlabel='擬合 Score', ylabel='殘差', title='殘差與槓桿值（色階）')
        axes[2].set(xlabel='常態理論分位', ylabel='殘差分位', title='QQ 圖')
        fig.suptitle(task+'｜'+LABELS[metric]); finish(fig, folder, key+'_diagnostics')
        pictures.append((key+'_diagnostics', task+'：條件與個人調整後關聯及診斷。'))

    # Separate person-mean descriptions from within-person partial plots.
    for metric in METRICS:
        fig = Figure(figsize=(17, 4), layout='constrained'); axes = task_axes(fig)
        for task, ax in zip(TASKS, axes):
            data = frame[(frame.task == task) & frame[metric].notna() & frame.Score.notna()]
            means = data.groupby(['subject', 'system'], as_index=False)[[metric, 'Score']].mean()
            for system, marker in [('Vicon', 'o'), ('Cortex', '^')]:
                f = means[means.system == system]
                ax.scatter(f[metric], f.Score, marker=marker, label=system)
            ax.set(xlabel=LABELS[metric], ylabel=LABELS['Score'], title=task)
        axes[0].legend(frameon=False)
        fig.suptitle('人間平均描述；與人內斜率分開，不作機制推論')
        name = metric+'_between'; finish(fig, folder, name)
        pictures.append((name, '每點為一人的配對有效錄製平均；人間描述沒有調整模型線。'))

    for task in TASKS:
        for metric in (*config['endpoints'][task], *METRICS):
            selected = contrasts[(contrasts.task == task) & (contrasts.metric == metric) & (contrasts['set'] == 'all_valid')]
            fig = Figure(figsize=(7, 3.8), layout='constrained'); ax = fig.subplots()
            for position, comparator in enumerate(('I', 'DA', 'HS')):
                r = selected[selected.comparator == comparator].iloc[0]
                pairs = pd.read_csv(out/'contrasts'/f'{task}_{metric}'/f'{comparator}_all_valid_pairs.csv')
                ax.scatter(pairs.difference, np.full(len(pairs), position), s=17, alpha=.45, color='#777777')
                if pd.notna(r.mean_difference):
                    ax.scatter([r.mean_difference], [position], marker='D', s=40, color=COLORS['B'])
                if r.status == 'ESTIMATED':
                    ax.hlines(position, r.simultaneous_ci_low, r.simultaneous_ci_high, color=COLORS['B'], lw=2)
                ax.text(.99, (position+.1)/3, f'n={r.n_pairs}', transform=ax.transAxes, ha='right', fontsize=8)
            ax.axvline(0, color='#aaaaaa'); ax.set_yticks(range(3), ['B−I', 'B−DA', 'B−HS'])
            ax.set(xlabel='B−C：'+LABELS[metric], title=task+'｜個人差與平均配對差')
            name = task+'_'+metric+'_contrasts'; finish(fig, folder, name)
            pictures.append((name, task+'：灰點為個人差；菱形為受試者等權平均；橫線為固定家族同時95%CI，無線代表僅描述。'))

    for task in ('LargeFlick', 'SmallFlick', 'SmallTrack'):
        for endpoint in config['endpoints'][task]:
            data = score[score.task == task]
            people = sorted(data.subject.unique())
            fig = Figure(figsize=(14, max(3, 2.7*np.ceil(len(people)/4))), layout='constrained')
            axes = fig.subplots(max(1, int(np.ceil(len(people)/4))), 4, squeeze=False).ravel()
            for person, ax in zip(people, axes):
                for condition, color in COLORS.items():
                    f = data[(data.subject == person) & (data.condition == condition)].sort_values('capture_trial')
                    ax.plot(f.capture_trial, f[endpoint], marker='o', ms=3, color=color, label=condition)
                ax.set(title=str(person), xlabel='capture 標籤（非已確認時間順序）', ylabel=LABELS[endpoint])
                ax.set_xticks([1, 2, 3])
            for ax in axes[len(people):]: ax.set_visible(False)
            axes[0].legend(ncol=4, fontsize=7, frameon=False)
            fig.suptitle(task+'｜逐試次成績；連線僅協助辨識配對標籤')
            name = task+'_'+endpoint+'_trials'; finish(fig, folder, name)
            pictures.append((name, '沒有已確認執行順序，不能由此判定練習或疲勞趨勢。'))
            fig = Figure(figsize=(7, 4), layout='constrained'); ax = fig.subplots()
            s = repeats[(repeats.task == task) & (repeats.endpoint == endpoint)]
            for i, condition in enumerate(COLORS):
                values = pd.to_numeric(s[s.condition == condition].sd, errors='coerce').dropna()
                ax.scatter(np.full(len(values), i), values, color=COLORS[condition], alpha=.6)
            ax.set_xticks(range(4), list(COLORS)); ax.set(ylabel=LABELS[endpoint]+' sample SD', title=task+'｜跨試次成績 SD（ddof=1）')
            name = task+'_'+endpoint+'_sd'; finish(fig, folder, name)
            pictures.append((name, 'SD 只描述波動與趨勢，不做優越性檢定或自動判定較穩定。'))

    summary = pd.read_csv(out/'model_summary.csv')
    main = summary[summary.outcome == 'Score']
    secondary = summary[summary.outcome != 'Score']
    rename = {'task':'任務', 'metric':'動作指標', 'outcome':'成績端點', 'status':'估計狀態',
        'estimate':'人內斜率', 'ci_low':'原始95%CI下限', 'ci_high':'原始95%CI上限',
        'simultaneous_ci_low':'家族同時95%CI下限', 'simultaneous_ci_high':'家族同時95%CI上限',
        'p_bonferroni':'家族校正p', 'family':'固定家族項數', 'n_subjects':'人數', 'n_observations':'筆數'}
    columns = list(rename)
    reconstruction_text = []
    if (out/'m2_reconstruction').is_dir():
        audits = pd.DataFrame(load(out/'m2_reconstruction/reconstruction_audit.json'))
        versions = pd.read_csv(out/'smallflick_version_models.csv')
        version_contrasts = pd.read_csv(out/'smallflick_version_contrasts.csv')
        reconstructed = audits[audits.status == 'RECONSTRUCTED_M2_ONLY']
        primary_small = frame[frame.task == 'SmallFlick']
        other = pd.DataFrame(load(out/'m2_reconstruction/recordings.json'))
        count = pd.DataFrame([dict(version=version,recordings=len(f),people=f.subject.nunique(),
            heading_valid=int(f.heading_area.notna().sum()),angle_valid=int(f.mr_angle_sd.notna().sum()),
            score_valid=int(f.Score.notna().sum())) for version,f in [('primary_no_fill',primary_small),('M2_reconstruction_sensitivity',other)]])
        save(out/'smallflick_set_counts.json',count.to_dict('records'))
        reconstruction_text = ['<h2>SmallFlick遮擋處理的影響</h2>',
            f'<p>主分析不補值；敏感度有{len(reconstructed)}筆錄製重建滑鼠M2，'
            f'{int((audits.status == "NOT_AVAILABLE").sum())}筆無法取得重建版heading。'
            '只補無效M2幀，不補手指／成績，不採舊支線的個人排除。有效M2至少100幀，三錨點整窗有效且不可共線。'
            'RMS／最大剛性誤差用於品質記錄，既驗方法沒有額外殘差排除門檻；剛體假設仍暫定。</p>',
            tab(count),tab(audits),
            '<p>以下並列有效集合、估計與相同家族校正；敏感度不作另一次挑選顯著結果的機會。成績與M–R角度集合保持一致。'
            'Score—heading兩版本的斜率方向、校正p與同時區間均列於表中；不能只看補值後的有效筆數增加便判定證據更強。</p>',
            tab(versions),tab(version_contrasts[version_contrasts['set'] == 'all_valid'])]
        fig = Figure(figsize=(12,4),layout='constrained'); axes = fig.subplots(1,2)
        for version,color,offset in [('primary_no_fill',COLORS['B'],-.1),('M2_reconstruction_sensitivity',COLORS['I'],.1)]:
            cc = version_contrasts[(version_contrasts.version == version) & (version_contrasts.metric == 'heading_area') & (version_contrasts['set'] == 'all_valid')]
            for i,comparator in enumerate(('I','DA','HS')):
                r = cc[cc.comparator == comparator].iloc[0]
                axes[0].scatter(r.mean_difference,i+offset,color=color,label=version if i == 0 else None)
                if r.status == 'ESTIMATED': axes[0].hlines(i+offset,r.simultaneous_ci_low,r.simultaneous_ci_high,color=color)
            r = versions[(versions.version == version) & (versions.outcome == 'Score') & (versions.metric == 'heading_area')].iloc[0]
            if r.status == 'ESTIMATED':
                axes[1].scatter(r.estimate,offset,color=color)
                axes[1].hlines(offset,r.simultaneous_ci_low,r.simultaneous_ci_high,color=color)
        axes[0].set_yticks(range(3),['B−I','B−DA','B−HS']); axes[0].set(xlabel='heading 面積配對差（mm²）',title='SmallFlick｜B對照')
        axes[1].set_yticks([-.1,.1],['未補值','M2重建']); axes[1].set(xlabel='Score人內斜率／1 mm²',title='SmallFlick｜Score—heading')
        for ax in axes: ax.axvline(0,color='#aaaaaa')
        axes[0].legend(fontsize=7,frameon=False)
        finish(fig,folder,'SmallFlick_M2_sensitivity')
        pictures.append(('SmallFlick_M2_sensitivity','SmallFlick兩版本並列；各自有效集合，相同固定家族同時95%CI。'))
    text = ['<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>成績與動作特徵探索分析</title>',
        '<style>body{font-family:"Microsoft JhengHei",sans-serif;max-width:1400px;margin:30px auto;padding:0 24px;line-height:1.7;color:#17212b}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border-bottom:1px solid #ddd}.scroll{overflow:auto}img{max-width:100%}.notice{padding:16px;background:#edf5fb}a{color:#0065a3}</style>',
        '<h1>四任務成績與動作特徵探索分析</h1>',
        '<p class="notice">既有資料延伸再分析，已看過部分結果；方法維持暫定。成績與動作窗的精確計分起迄未確認，結論限錄製／任務層級關聯；不能宣稱因果機制或 B 專屬斜率。</p>',
        *coverage_sections(frame,score),
        *findings(main,contrasts,repeats),
        '<h2>表現較好時伴隨的動作特徵</h2><p>每任務、每動作指標分開估計個人固定截距與條件調整的人內斜率；CR1／t(G−1)小群組近似。Score越高越好；動作數值的大小不預設優劣。面積效果每1 mm²，角度時間SD每1度；每10 mm²效果另見數值表。</p>',
        tab(main[[c for c in columns if c in main]].rename(columns=rename)),
        '<h3>次要端點</h3><p>accuracy使用百分點，hittcount為原始擊殺數；沒有開槍分母與計分時長，不反推、不作每秒率。SmallTrack／GridShot缺擊殺數欄位。各端點各有有效集合；Score、accuracy與擊殺數不能當三份獨立佐證。</p>',
        tab(secondary[[c for c in columns if c in secondary]].rename(columns=rename)),
        '<h2>B對其他條件的差異</h2><p>每人先等權平均試次，再以受試者等權計算B−I、B−DA、B−HS。成績與各動作使用各自全集。Score正差表示B平均成績較高，動作正差只表示數值較大。完整預期試次敏感度另列。</p>',
        tab(contrasts[contrasts['set'] == 'all_valid']),
        '<p class="notice">SmallTrack／GridShot不劣性：NOT_ASSESSED_NO_MARGIN。尚無可接受下降幅度，p&gt;0.05、CI含0或非負點估計都不代表通過。</p>',
        '<h2>重複試次成績一致性</h2><p>LargeFlick／SmallFlick／SmallTrack至少兩次才算sample SD（ddof=1）；單次不是SD=0。完整且相同次數為主要SD差描述，至少兩次者另列，不新增SD優越性p值。GridShot：NOT_ESTIMABLE_NO_REPEATS；缺擊殺數另列缺欄原因。</p>',
        tab(pd.DataFrame(load(out/'repeatability_contrasts.json'))),
        *reconstruction_text, '<h2>圖表</h2>']
    text.extend(picture(name, caption) for name, caption in pictures)
    text.extend(['<h2>來源、集合、診斷與敏感度</h2>',
        '<p>任務窗20／150秒，先取窗再二階Butterworth低通10/0.802 Hz、雙向odd pad9；不重採樣、不補值。heading只移除水平yaw，面積5.99π√det(Cov)，ddof=1；圖形半徑係數2.45另存。M–R時間SD採ddof=0。EMG不作納入條件。</p>',
        '<p>模型固定至少六人、每人兩筆且有B與非B，滿秩、正殘差df、VIF&lt;20、標準化condition number&lt;1e8及調整後變異。不可估保留理由。人間平均與人內斜率分開；GridShot人內資訊來自不同條件。缺失可能造成個人／條件筆數不等；儀器、個人與批次不能完全分離。</p>',
        '<p>固定敏感度包括未調條件、同集合條件均值、逐人移除、Vicon／Cortex分層，未達門檻保留不可估。各比較家族分開解讀：A1=8、A2=12、B1=12、B2=18、B3=24；缺件不縮家族，不宣稱控制整個研究的總錯誤率。原三任務結果的校正範圍已擴大，本報告全部重新計算校正p及同時信賴區間，舊報告保持原封存。</p>',
        '<ul>'+''.join(f'<li><a href="{name}">{html.escape(label)}</a></li>' for name, label in [
            ('model_summary.csv','人內效果量與區間'), ('models.json','完整係數／covariance／模型診斷'),
            ('sensitivities.json','全部固定敏感度'), ('exclusions.csv','各集合排除理由'),
            ('recordings.csv','逐錄製動作指標及來源'), ('person_means.csv','人間均值描述'),
            ('source_manifest.json','來源hash、標記覆蓋、未配對與端點缺失'),
            ('repeatability.csv','逐試次成績與SD'), ('analysis_config.json','固定方法設定'),
            ('independent_checks.json','原cell、集合、指標與統計獨立核對'),
            ('RUN.ps1','重播命令（須新目的地）')])+'</ul>'])
    if (out/'m2_reconstruction').is_dir():
        text.append('<ul>'+''.join(f'<li><a href="{name}">{label}</a></li>' for name,label in [
            ('m2_reconstruction/reconstruction_audit.csv','M2補值範圍、品質與失敗原因'),
            ('m2_reconstruction/models.json','M2重建版完整模型'),
            ('m2_reconstruction/sensitivities.json','M2重建版全部固定敏感度'),
            ('m2_reconstruction/exclusions.csv','M2重建版集合排除'),
            ('smallflick_version_models.csv','SmallFlick兩版模型比較'),
            ('smallflick_version_contrasts.csv','SmallFlick兩版B對照'),
            ('specifications/performance_four_tasks/SPEC.md','本輪四任務增量規格')])+'</ul>')
    manifest=load(out/'source_manifest.json')
    for ref in manifest.get('references',[]):
        if ref['role']=='previous_three_task_delivery':
            name='../'+Path(ref['path']).name+'/REPORT.html'
            text.append(f'<p>原三任務交付（seal固定於來源manifest）：<a href="{name}">原報告</a>；本輪沒有覆寫。</p>')
    text.append('</html>')
    page = '\n'.join(text)
    (out/'REPORT.html').write_text(page, encoding='utf-8')
    # Verify Chinese glyphs, actual targets and nonblank PNGs before scientific sealing.
    glyphs = ft2font.FT2Font(font_manager.findfont(font)).get_charmap()
    required = {ord(c) for c in ''.join(LABELS.values())+'同一人內成績動作條件差異跨試次時間'}
    assert required <= set(glyphs), 'REPORT_FONT_GLYPH_MISSING'
    links = re.findall(r'(?:href|src)="([^"]+)"', page)
    assert all((out/name).is_file() for name in links), 'REPORT_LINK_MISSING'
    for name, _ in pictures:
        with Image.open(folder/(name+'.png')) as im:
            assert min(im.size) > 100 and max(ImageStat.Stat(im.convert('RGB')).stddev) > 1
        assert '<svg' in (folder/(name+'.svg')).read_text(encoding='utf-8')
    save(out/'report_acceptance.json', dict(figure_pairs=len(pictures), links=len(links),
         all_links_resolved=True, png_nonblank=True, svg_present=True, font=font, glyphs=True,
         task_panels=list(TASKS),smallflick_figures=[name for name,_ in pictures if name.startswith('SmallFlick')]))
    for metric in METRICS:
        svg=(folder/(metric+'_between.svg')).read_text(encoding='utf-8')
        assert all(task in svg for task in TASKS),'TASK_PANEL_MISSING'
