"""Traditional Chinese condition-only report from computed tables."""
import html
from pathlib import Path
import numpy as np
import pandas as pd

from emg_cohort import MUSCLES, TASK_SECONDS
from emg_condition_activity import CONTRASTS
from emg_condition_figures import SHORT, ZH, LABELS


def tab(frame, rename=None):
    f = frame.rename(columns=rename or {})
    return '<div class="scroll">'+f.to_html(index=False, border=0, escape=True, na_rep='—', float_format=lambda x: f'{x:.4g}')+'</div>'


def picture(name, caption):
    safe = html.escape(name)
    return f'<figure><a href="figures/{safe}.svg"><img loading="lazy" src="figures/{safe}.png" alt="{html.escape(caption)}"></a><figcaption>{caption}（點圖可開啟 SVG）</figcaption></figure>'


def candidates(effects, sensitivity, metric_redundancy, muscle_redundancy):
    main = effects[effects.system == 'All']
    rows = []
    for muscle, short, zh in zip(MUSCLES, SHORT, ZH):
        f = main[main.muscle == muscle]
        notch = sensitivity[(sensitivity.muscle == muscle) & (sensitivity.variant == 'historic_notch') & (sensitivity.system == 'All')]
        rect = metric_redundancy[metric_redundancy.muscle == muscle]
        rows.append(dict(muscle=muscle, abbreviation=short, chinese_name=zh,
                         minimum_pair_fraction=float((f.n/f.expected_n).min()),
                         average_pairs=float(f.n.mean()), minimum_pairs=int(f.n.min()),
                         notch_direction_agreement=float((notch.mean_log2_ratio*notch.main_mean_log2_ratio > 0).mean()),
                         average_direction_consistency=float(f.direction_consistency.mean()),
                         median_rms_rectified_rho=float(rect.spearman_rho.median()),
                         selection_status='EXPLORATORY_NOT_INDEPENDENT_VALIDATION'))
    ranking = pd.DataFrame(rows).sort_values(['minimum_pair_fraction', 'notch_direction_agreement', 'average_direction_consistency'], ascending=False, kind='stable').reset_index(drop=True)
    ranking['rank'] = np.arange(1, len(ranking)+1)
    ranking['candidate'] = ranking['rank'] <= 3
    # Correlation is disclosed, never used as a significance filter.
    return ranking


def write_report(out, effects, pairs, cells, sensitivity, loo, patterns_person, patterns_group,
                 availability, exclusions, ranking, metric_red, muscle_red, gate, config, checks):
    all_main = effects[effects.system == 'All'].copy()
    n_people = cells.subject.nunique()
    range_n = f'{int(all_main.n.min())}–{int(all_main.n.max())}'
    sign_hits = int((all_main.p_sign_bonferroni < .05).sum())
    intervals_clear = int(((all_main.ci_low > 0) | (all_main.ci_high < 0)).sum())
    reversals = loo.groupby(['task', 'muscle', 'contrast']).direction_reversed.any()
    notch = sensitivity[(sensitivity.variant == 'historic_notch') & (sensitivity.system == 'All')]
    notch_reversals = int((notch.mean_log2_ratio*notch.main_mean_log2_ratio < 0).sum())
    candidate_names = '、'.join(ranking.loc[ranking.candidate, 'abbreviation']+'（'+ranking.loc[ranking.candidate, 'chinese_name']+'）')
    lead = f'''<h1>Asymmetry：I、DA、HS 相對 B 的肌群活動</h1>
<p>條件與 EMG 專題｜繁體中文｜執行日 {html.escape(config['analysis_date'])}｜探索性結果</p>
<div class="notice"><strong>已完成可執行的條件活動分析；研究要求的正式正規化主分析尚無法估計。</strong>
<p>十二人已有同規格原始 EMG 重算，來源與獨立實作驗證可追溯；正式 MVC 分母仍未建立。
本報告沒有把八人舊摘要當十二人結果，也沒有把暫定原始 MVC 參考比值稱為 %MVC。研究者本輪提供 Sensor Name 分頁，並明確確認部分Vicon原檔「肌群名稱正確，僅通道編號不同」；八通道對應據此核對，保留文件名與實際名。Cortex 延遲／漂移確認沒有紀錄。</p>
<p>主要指標「已驗證任務平均正規化振幅」的 96 格皆列為 NOT_ESTIMABLE、n=0，%MVC 百分點差及其區間留空。
下面數值回答的是同人、同肌群原始 RMS 相對 B 的探索性變化，不能取代主要指標的驗收。</p></div>
<h2>先回答研究問題</h2>
<p><strong>哪些肌群增加或降低？</strong>四任務的完整方向表緊接在下方；↑／↓表示平均個體 log₂(C/B) 的正／負，並列增加／降低／精確相同人數、幾何比值與95%區間。
原始振幅與 C−B 只保留個體值，沒有把未正規化振幅跨人或跨肌群平均後比較。</p>
<p><strong>方向是否一致、哪些仍不確定？</strong>有效配對為 {range_n} 人，並非每格十二人；{intervals_clear}/96 格的未校正均值區間未跨零。
精確符號檢定固定96比較 Bonferroni 後，{sign_hits} 格 p&lt;0.05；符號檢定檢驗正負方向機率，與均值區間的估計對象不同，不能互相替代。
{int(reversals.sum())}/96 格逐人留一會使均值方向翻轉；歷史 notch 敏感度有 {notch_reversals}/96 格翻向。
這些是小樣本探索線索，沒有達成「正式正規化的肌群活動改變」驗證。</p>
<p><strong>是否支持不同肌群使用模式的描述？</strong>可描述相同人的不同通道呈現同向或反向變化；每任務另以八肌群均可配對的共同受試者重畫熱圖。
尚未直接檢驗肌群間差異或條件×肌群交互作用，因此「使用模式改變」限於描述性觀察；單一肌群有顯著結果、另一個沒有，不代表兩肌群反應不同。</p>
<p><strong>後續少數指標？</strong>優先保留任務 RMS 這一個振幅家族；按覆蓋、濾波方向穩定與個體一致性，本批探索性排序的前三個通道為 {candidate_names}。
後方提供完整排序、跨通道與 RMS／整流均值冗餘；正式整合前仍需分母、同步及同試次夾角資料品質閘門，這輪未執行夾角或成績分析。</p>'''
    body = [lead, '<nav>'+ ' · '.join(f'<a href="#{t}">{t}</a>' for t in TASK_SECONDS)+'</nav>']
    for task in TASK_SECONDS:
        f = all_main[all_main.task == task]
        rows = []
        for muscle, short, zh in zip(MUSCLES, SHORT, ZH):
            row = {'肌群': short+' '+zh}
            for contrast in CONTRASTS:
                e = f[(f.muscle == muscle) & (f.contrast == contrast)].iloc[0]
                arrow = '↑' if e.mean_log2_ratio > 0 else '↓' if e.mean_log2_ratio < 0 else '＝'
                row[contrast] = (f'{arrow} n={int(e.n)}；增{int(e.increased)}/減{int(e.decreased)}/同{int(e.exact_equal)}；'
                                 f'{e.geometric_ratio:.3f}倍 [{e.ratio_ci_low:.3f}, {e.ratio_ci_high:.3f}]')
            rows.append(row)
        body += [f'<section id="{task}"><h2>{task}：方向、個體與不確定性</h2>',
                 '<p>表中倍數是人內條件／B比值的幾何平均，方括號為其點對點95% t區間；1倍代表沒有相對差異。增／減／同僅為數值方向，沒有設定實質改變閾值。</p>', tab(pd.DataFrame(rows))]
        best = f.sort_values(['direction_consistency', 'n'], ascending=False).head(3).copy()
        items = []
        for _, e in best.iterrows():
            items.append(f"{LABELS[e.muscle]} {e.contrast}：增{int(e.increased)}、減{int(e.decreased)}、同{int(e.exact_equal)}（n={int(e.n)}）")
        body += ['<p>本任務觀察到方向較集中的前三格（事後描述、依方向比例與n排序）：'+ '；'.join(items)+'。</p>']
        common = patterns_person[patterns_person.task == task]
        counts = common.groupby('contrast').agg(common_n=('subject', 'size'), mixed_direction_people=('mixed_directions', 'sum')).reset_index()
        body += [tab(counts, {'contrast':'對比','common_n':'八肌群共同配對人數','mixed_direction_people':'同人同時有增加與降低肌群的人數'}),
                 '<p>共同集合與各肌群可用集合的方向若不同，需優先考慮樣本組成；混合方向人數只作描述，不代表交互作用成立。</p>',
                 picture(task+'_effects', task+'：各肌群平均個體 log₂(C/B) 與未校正95% t區間；零線清楚標示。'),
                 picture(task+'_patterns', task+'：肌群方向熱圖；左右比較各肌群可用配對與八肌群共同受試者。四任務共用群體色階。'),
                 picture(task+'_individual', task+'：每人每肌群的 B 對照 log₂ 比值；缺配對為NA。所有任務共用個體色階，與群體圖色階不同。'),
                 '<details><summary>四條件原始活動量：八肌群 × 每人獨立面板</summary><p>每點為該人有效試次 RMS 的平均；單位 µV，各人面板y軸獨立。只比較同人、同肌群的條件，不能比較不同面板高度推論活動水準。</p>']
        for short, zh in zip(SHORT, ZH):
            body.append(picture(task+'_absolute_'+short, task+'｜'+short+' '+zh+'：B灰、I藍、DA橘、HS綠；n為試次數。'))
        body += ['</details>', '<details><summary>每人原始 C−B 差值（µV）</summary>',
                 picture(task+'_raw_differences', task+'：保留個體原單位差值；只比較同人同肌群的條件，不作跨肌群大小推論。'), '</details>',
                 '<details><summary>完整數值、分布、方向檢定及儀器分層</summary>']
        cols = ['muscle','contrast','system','n','missing_n','mean_log2_ratio','ci_low','ci_high','median_log2_ratio','q1_log2_ratio','q3_log2_ratio','min_log2_ratio','max_log2_ratio','increased','decreased','exact_equal','p_sign','p_sign_bonferroni']
        body += [tab(effects[effects.task == task][cols]), '</details></section>']
    body += ['<h2>資料覆蓋、排除與來源選擇</h2>',
             f'<p>來源查核涵蓋{n_people}人；十二人原始同法重算狀態、獨立驗證及決策引用均已查核。不是因最新日期選輸入。歷史摘要的版本差異、處理路徑與MVC來源未建立，完全不混入本次數值。</p>',
             tab(availability), '<details><summary>逐通道拒絕原因彙整</summary>', tab(exclusions), '</details>',
             '<p>有效試次先在人×任務×條件×肌群內等權平均。各B對比獨立配對；沒有將I第1次與B第1次當配對，也沒有因成績或夾角缺值排除EMG。缺條件、缺通道、時鐘失敗與部分試次可用均保留。</p>',
             '<p>GridShot 的 Cortex 通道皆未通過原時間欄契約，不能湊成十二人結果。其餘任務各人各肌群可能只有部分有效試次；完整試次集合另作敏感度。</p>',
             '<h2>方法、單位與統計限制</h2>',
             '<p>沿用上游原fs二階 Butterworth [20/.802, 450/.802] Hz，即約24.94–561.10 Hz雙向帶通；odd pad15，不重取樣、主規格無notch。每試次任務RMS=√mean(filtered²)。GridShot取150秒，其餘20秒，沿用完整正式窗；不補時間或補零。本輪不重新濾波，也未改動上游處理。</p>',
             '<p>RMS與整流均值 mean(abs(filtered)) 是不同定義；目前沒有已驗證正規化平均振幅。因此正式主要結果保留缺口，而非依顯著性改指標。正式 %MVC 一旦成立，C−B才可稱「%MVC百分點」；本報告的log₂比值無單位、原差值為µV。</p>',
             '<p>Vicon 任務第一樣本起點沿已封存研究者確認。Cortex用(start−1)/motion_fs−trigger_index/analog_fs定位原EMG時間欄，研究者確認沒有觸發延遲／漂移紀錄，因此仍暫定。研究者指定工作簿的 Sensor Name 分頁明列肌肉位置與 Vicon／Cortex 對應，已核對全部有效通道，見sensor_mapping.csv與來源hash；這是貼點對應文件，不是每次錄製的獨立現場查核。每人只使用一套儀器，儀器與受試者群組固定重疊，只能分層描述，無法分離儀器、受試者及批次效果，也不能證明跨儀器一致。未取得獨立核定批次欄；instrument_participant_batch.csv列出來源資料夾供追溯，資料夾日期不直接當實驗批次。</p>',
             '<p>個體C/B只在正且有限、同單位B與C成立時估計，不加任何常數。未取得生理噪音下限，正B仍可能接近噪音；所有比值標NO_VALIDATED_NOISE_FLOOR並保留B原值，不能宣稱已排除近零不穩問題。當B受到噪音主導，比值可能失真。</p>',
             '<p>均值區間為 mean(log₂(C/B)) ± t(n−1, .975)×SD/√n；以受試者為獨立單位，未做bootstrap。小樣本需獨立受試者及均值常態近似；偏態／單人影響以原始分布、median、IQR及逐人留一揭露，未依常態檢定結果選方法。區間為pointwise，非96項同時信賴區間。</p>',
             '<p>精確雙側符號檢定以個體原值方向為準，精確相等者不進符號分母，虛無假設為非零差值正向機率=0.5。無需分布對稱，但仍依賴獨立受試者；它不檢定平均差。固定4×8×3=96項 Bonferroni，n&lt;3不估均值區間。原始振幅未作跨人、跨肌群大小比較；沒有實質改變閾值，不稱生理重要改變。</p>',
             '<p>API與實作語意參照 <a href="https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.binomtest.html">SciPy精確二項檢定</a>及 <a href="https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.ttest_1samp.html">SciPy均值信賴區間</a>。這些文件支持函式定義，不能代替實驗方法核可。</p>',
             '<p>不將不同肌群%MVC相加、不解讀成肌力比例；活動增加不直接代表疲勞、負擔或效率降低，降低亦不直接代表改善。沒有本輪峰值、振幅斜率、頻率或中介分析。</p>',
             '<p>舊MedFreq依固定候選與既有語意查核，是median_frequency_slope，回歸自變數為資料列索引；未建立每列時間就不能稱Hz/秒，也不能稱單一中位頻率。舊iMVCslope為振幅趨勢斜率；本輪均不納入。</p>',
             '<h2>穩健性：個體、品質與處理規格</h2>',
             '<p>預先固定五種敏感度：歷史notch、去頭尾0.5秒、整流均值、每條件全部預期試次有效，以及移除既有possible_flatline（連續常數≥0.01秒）的試次。原主集合不變，不以振幅離群旗標或結果刪人。每種敏感度先重新人內彙整與配對，再另與主集合的共同人比較，以區分集合改變與處理值改變。</p>']
    sens = sensitivity[sensitivity.system == 'All'].copy()
    summary = sens.groupby('variant').agg(comparisons=('contrast','size'), n_min=('n','min'), n_max=('n','max'),
                                           changed_membership=('membership_changed','sum'), reversed_direction=('direction_reversed','sum'),
                                           common_set_reversal=('common_direction_reversed','sum')).reset_index()
    body += [tab(summary), '<details><summary>完整敏感度數值</summary>', tab(sens), '</details>',
             '<p>逐人留一結果只辨識影響，沒有據此刪除任何人；受一人影響或濾波翻向的格子不宜作穩定候選。</p>',
             '<h2>後續「夾角—EMG—表現」候選</h2>',
             '<p>建議先限定一個振幅指標家族：待MVC來源核可後的任務RMS／MVC參考（須重新明確命名與驗證）；目前能使用的是同人同肌群RMS及其B對照log₂比值。不要同時把RMS、整流均值、峰值、原始差與比值全部當獨立機制放入小樣本模型。</p>',
             '<p>下表按最差配對覆蓋率→notch方向穩定比例→平均個體方向一致比例排序，不使用p值。候選三通道是本批探索性篩選，不能於同批或後續報告假稱獨立驗證。這個排序也不能代替解剖學目的；若前三者高度相關，應按預定機制保留其中一個，少量擴充而非全部納入。</p>', tab(ranking),
             '<details><summary>指標冗餘：RMS與整流均值的同人B比值</summary>', tab(metric_red), '</details>',
             '<details><summary>肌群間冗餘：同任務共同B對比的Spearman相關</summary>', tab(muscle_red), '</details>',
             '<p>冗餘相關把每人的三個B對比並列，只作描述、無p值；共享B且同人重複，相關不代表獨立樣本證據。未建立頻率與斜率的正式定義／時鐘之前，不推薦加入。跨任務保持分開，不將四任務合成一個活動量。</p>',
             '<h2>尚待補齊的實驗事實與驗收界線</h2>',
             '<p>本輪已補：八通道貼點位置與跨儀器通道對應（指定工作簿Sensor Name分頁）。剩餘缺口：①MVC有效收縮時段、每通道分母來源與核可規則；②Cortex觸發參數與任務窗的延遲／漂移驗證（研究者確認無紀錄）；③可依據的B噪音下限及實質改變閾值。沒有這些依據，不對正規化主要結論或生理重要性作推斷。</p>',
             '<p>全部原始來源已重核hash；這只驗證檔案身分。獨立上游驗證是十二人選定來源與有效通道的90項實作核對，非每條波形的獨立重濾；本輪另核對人內彙整／配對與既存報告相符。方法判定仍provisional，沒有替研究者簽核。</p>',
             '<h2>可重跑與產物索引</h2>',
             '<p>重跑命令見RUN.ps1；來源參照與雜湊見config.json、input_archives.json、inputs_before.json／inputs_after.json、raw_source_recheck.json、code_version.json。所有輸入唯讀；本階段拒絕覆寫，原始資料與舊封存未改。</p>']
    links = ['primary_normalized_unavailable.csv','trial_channel_activity.csv','subject_condition_activity.csv','paired_subject_contrasts.csv',
             'paired_effects.csv','pair_missingness.csv','subject_task_availability.csv','exclusion_reasons.csv','paired_sensitivity.csv',
             'leave_one_subject_out.csv','common_pattern_subjects.csv','common_pattern_effects.csv','candidate_ranking.csv',
             'metric_redundancy.csv','muscle_redundancy.csv','instrument_participant_batch.csv','sensor_mapping.csv','researcher_supplement.json','CHECKS.json','run.json','SPEC.md','config.json','RUN.ps1','source_selection.json']
    body.append('<ul>'+''.join(f'<li><a href="{n}">{n}</a></li>' for n in links)+'</ul>')
    body.append('<details><summary>肌群名稱與縮寫</summary>'+tab(pd.DataFrame({'縮寫':SHORT,'肌群':ZH,'source_channel_name':MUSCLES}))+'</details>')
    css = '''body{font-family:"Microsoft JhengHei",sans-serif;max-width:1380px;margin:36px auto;padding:0 24px;color:#19232d;line-height:1.75}h1{font-size:30px}h2{border-bottom:2px solid #d5e0e8;padding-top:28px}p{max-width:1150px}.notice{border-left:6px solid #c47b18;background:#fff7e6;padding:18px 24px}.scroll{overflow-x:auto;margin:18px 0}table{border-collapse:collapse;font-size:13px;width:100%}th,td{border-bottom:1px solid #d5e0e8;padding:9px;text-align:left;white-space:nowrap}th{background:#edf3f7}img{max-width:100%;height:auto}figure{margin:28px 0}figcaption{font-size:13px;color:#435362}summary{cursor:pointer;font-weight:bold;padding:10px;background:#edf3f7}details{margin:18px 0}nav{background:#edf3f7;padding:15px;position:sticky;top:0}a{color:#0065a3}'''
    text = '<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Asymmetry 條件與肌群活動</title><style>'+css+'</style></head><body>'+''.join(body)+'</body></html>'
    (out/'REPORT.html').write_text(text, encoding='utf-8')
    return dict(paired_n_min=int(all_main.n.min()), paired_n_max=int(all_main.n.max()),
                sign_test_bonferroni_below_005=sign_hits, pointwise_ci_excludes_zero=intervals_clear,
                leave_one_out_direction_reversals=int(reversals.sum()), notch_direction_reversals=notch_reversals,
                exploratory_candidates=ranking.loc[ranking.candidate, 'muscle'].tolist())
