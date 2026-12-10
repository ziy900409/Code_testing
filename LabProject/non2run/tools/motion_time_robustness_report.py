"""Chinese, non-inferential presentation of every prespecified robustness branch."""
from collections import Counter,defaultdict
import html
from pathlib import Path
import numpy as np
from motion_time_robustness_io import dump,load,write,save_table


def build_report(out,data,rows,c,phase):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','figure.constrained_layout.use':True})
    folder=out/'figures';folder.mkdir();manifest=[]
    def save(fig,name,title,source_table):
        fig.suptitle(title+' | PROVISIONAL')
        for ax in fig.axes:
            if not ax.get_title() and not ax.lines and not ax.images and not ax.collections:ax.set_axis_off()
        for ext in ('png','svg'):fig.savefig(folder/(name+'.'+ext),dpi=130)
        plt.close(fig)
        with Image.open(folder/(name+'.png')) as im:
            if np.asarray(im).std()<1:raise AssertionError('BLANK_FIGURE')
        manifest.append(dict(id=name,title=title,png='figures/'+name+'.png',svg='figures/'+name+'.svg',source_table=source_table,nonblank=True))
    valid=[r for r in rows if r['status']=='COMPUTED_PROVISIONAL'];ts=c['baseline']['thresholds_mm_s']
    facts=dict(recordings=len(rows),cache_computable=len(valid),original_not_available=len(rows)-len(valid),
        not_estimable_rows=len(data['not_estimable_reasons']),phase=phase)
    grouped=defaultdict(list)
    for r in valid:grouped[r['task'],r['system'],r['fs']].append(r)
    if phase=='primary':
        distributions=[]
        fig,axes=plt.subplots(max(1,(len(grouped)+3)//4),4,figsize=(17,4*max(1,(len(grouped)+3)//4)),squeeze=False)
        for ax,(task,system,fs) in zip(axes.flat,sorted(grouped)):
            speeds=[]
            for row in grouped[task,system,fs]:
                with np.load(out/'trials'/row['job_id']/'speed.npz',allow_pickle=False) as z:speeds.append(z['speed_mm_s'].copy())
            joined=np.concatenate(speeds);maximum=float(joined.max())
            edges=np.expm1(np.linspace(0,np.log1p(maximum if maximum else 1.),201));edges[-1]=max(edges[-1],maximum)
            counts,_=np.histogram(joined,bins=edges)
            assert int(counts.sum())==len(joined),'SPEED_DISTRIBUTION_COVERAGE'
            distributions.append(dict(task=task,system=system,fs=fs,recording_ids=[r['job_id'] for r in grouped[task,system,fs]],
                edges_mm_s=edges.tolist(),counts=counts.tolist(),interval_count=len(joined),weight='SPEED_INTERVALS_WITHIN_TASK_SYSTEM_NATIVE_FS'))
            ax.step(edges[1:],np.cumsum(counts)/len(joined),where='post')
            for t in ts:ax.axvline(t,ls='--',lw=.6,label=str(t))
            ax.set_xscale('symlog',linthresh=1);ax.set_ylim(0,1);ax.set_xlabel('Speed mm/s');ax.set_ylabel('Interval-weighted empirical CDF')
            ax.set_title(task+' / '+system+' / '+str(fs)+' Hz');ax.legend(title='T mm/s',fontsize=6,ncol=3)
        dump(out/'speed_distributions.json',distributions)
        save(fig,'speed_distributions','All speed intervals and six operational thresholds','speed_distributions.json')
        comparisons=data['mask_comparisons']
        facts['threshold_pair_comparisons']=len(comparisons)
        facts['comparisons_with_any_state_difference']=sum(r['disagreement_intervals']>0 for r in comparisons)
        facts['moving_state_absent_in_both']=sum(r['states']['moving']['status']=='ABSENT_IN_BOTH' for r in comparisons)
        facts['segment_components']=sum(r['component_count'] for r in data['segment_components_index'])
        counts=Counter()
        for r in comparisons:counts.update(r['component_counts'])
        facts['segment_component_types']=dict(counts)
        facts['order_comparisons']={}
        for metric in c['baseline']['candidate_metrics']:
            rr=[r for r in data['recording_order_comparisons'] if r['metric']==metric]
            pairs={tuple((r['job_a'],r['job_b'])) for r in rr}
            reversals={tuple((r['job_a'],r['job_b'])) for r in rr if r['status']=='ORDER_REVERSED'}
            nonnumerical={tuple((r['job_a'],r['job_b'])) for r in rr if r['status']=='ORDER_REVERSED' and not r['numerical_near_zero_a'] and not r['numerical_near_zero_b']}
            facts['order_comparisons'][metric]=dict(setting_comparison_statuses=dict(Counter(r['status'] for r in rr)),unique_recording_pairs=len(pairs),pairs_with_any_order_reversal=len(reversals),pairs_with_reversal_away_from_numerical_zero=len(nonnumerical),
                interpretation='DESCRIPTIVE_REUSED_PAIRS_NOT_INDEPENDENT_SAMPLE_SIZE')
        final=[r for r in data['rule_stages'] if r['stage']=='FINAL_AFTER_MINIMUM']
        facts['recording_threshold_cases_with_gap_additions']=sum(r['added_by_gap']>0 for r in final)
        facts['recording_threshold_cases_with_island_removals']=sum(r['removed_after_minimum']>0 for r in final)
        facts['rule_pairs_with_state_difference']=sum(r['disagreement_intervals']>0 for r in data['rule_comparisons'])
        fig,axes=plt.subplots(max(1,(len(grouped)+3)//4),4,figsize=(17,4*max(1,(len(grouped)+3)//4)),squeeze=False)
        for ax,(task,system,fs) in zip(axes.flat,sorted(grouped)):
            values=np.full((6,6),np.nan);nvals=np.zeros((6,6),int)
            for i,ta in enumerate(ts):
                for j,tb in enumerate(ts):
                    if j<=i:continue
                    vals=[r['disagreement_fraction'] for r in comparisons if r['task']==task and r['system']==system and r['fs']==fs and r['threshold_a_mm_s']==ta and r['threshold_b_mm_s']==tb]
                    if vals:values[i,j]=np.median(vals);nvals[i,j]=len(vals)
            ax.imshow(values,vmin=0,vmax=1,cmap='magma');ax.set_title(task+' / '+system+' / '+str(fs)+' Hz')
            ax.set_xticks(range(6),ts);ax.set_yticks(range(6),ts);ax.set_xlabel('Threshold B mm/s');ax.set_ylabel('Threshold A mm/s')
            for i in range(6):
                for j in range(i+1,6):
                    if nvals[i,j]:ax.text(j,i,f'{values[i,j]:.2f}\nn={nvals[i,j]}',ha='center',va='center',fontsize=6,color='white')
        save(fig,'threshold_disagreement','Median setting disagreement per recording (not accuracy)','mask_comparisons.csv')
        grid=c['phase_primary']['rule_grid']
        for threshold in ts:
            fig,axes=plt.subplots(max(1,(len(grouped)+3)//4),4,figsize=(17,4*max(1,(len(grouped)+3)//4)),squeeze=False)
            for ax,(task,system,fs) in zip(axes.flat,sorted(grouped)):
                values=np.full((4,4),np.nan)
                for i,minimum in enumerate(grid['minimum_move_s']):
                    for j,gap in enumerate(grid['merge_low_gap_s']):
                        rr=[r for r in data['rule_comparisons'] if r['task']==task and r['system']==system and r['fs']==fs and r['threshold_mm_s']==threshold and r['minimum_move_s']==minimum and r['merge_low_gap_s']==gap]
                        values[i,j]=np.median([r['disagreement_fraction'] for r in rr]) if rr else 0.
                im=ax.imshow(values,vmin=0,vmax=1,cmap='magma')
                ax.set_title(task+' / '+system+' / '+str(fs)+' Hz'+'; n='+str(len(grouped[task,system,fs])))
                ax.set_xticks(range(4),grid['merge_low_gap_s']);ax.set_yticks(range(4),grid['minimum_move_s'])
                ax.set_xlabel('Low gap merge s');ax.set_ylabel('Minimum move s')
                for i in range(4):
                    for j in range(4):ax.text(j,i,f'{values[i,j]:.3f}',ha='center',va='center',color='white',fontsize=7)
            fig.colorbar(im,ax=list(axes.flat),fraction=.015,pad=.02,label='Median state disagreement vs baseline')
            save(fig,f'rule_grid_T{threshold:g}','Rule grid; T='+str(threshold)+' mm/s (not accuracy)','rule_comparisons.csv')
        fig,axes=plt.subplots(max(1,(len(grouped)+3)//4),4,figsize=(17,4*max(1,(len(grouped)+3)//4)),squeeze=False)
        for ax,(task,system,fs) in zip(axes.flat,sorted(grouped)):
            for width in c['phase_primary']['near_threshold']['relative_half_widths']:
                vals=[]
                for threshold in ts:
                    rr=[r['near_fraction'] for r in data['near_threshold'] if r['task']==task and r['system']==system and r['fs']==fs and r['threshold_mm_s']==threshold and r['relative_half_width']==width]
                    vals.append(np.median(rr) if rr else np.nan)
                ax.plot(ts,vals,'o-',label='r='+str(width))
            ax.set_title(task+' / '+system+' / '+str(fs)+' Hz'+'; n='+str(len(grouped[task,system,fs])))
            ax.set_xlabel('Threshold mm/s');ax.set_ylabel('Median fraction in closed band');ax.legend(fontsize=7)
        save(fig,'near_threshold','Assumed bands; denominator is all speed intervals','near_threshold.csv')
        for metric in c['baseline']['candidate_metrics']:
            fig,axes=plt.subplots(max(1,(len(grouped)+3)//4),4,figsize=(17,4*max(1,(len(grouped)+3)//4)),squeeze=False)
            for ax,(task,system,fs) in zip(axes.flat,sorted(grouped)):
                for key,style in [('repeatability_available','o-'),('repeatability_common','s--')]:
                    ys=[];ns=[]
                    for t in ts:
                        rr=[r for r in data[key] if r['task']==task and r['system']==system and r['fs']==fs and r['metric']==metric and r['threshold_mm_s']==t and r['sample_sd'] is not None]
                        ys.append(float(np.median([r['sample_sd'] for r in rr])) if rr else np.nan);ns.append(len(rr))
                    ax.plot(ts,ys,style,label=key.replace('repeatability_',''))
                    for t,y,n in zip(ts,ys,ns):
                        if np.isfinite(y):ax.annotate('n='+str(n),(t,y),fontsize=6)
                ax.set_title(task+' / '+system+' / '+str(fs)+' Hz');ax.set_xlabel('Threshold mm/s');ax.set_ylabel('Median group sample SD');ax.legend(fontsize=7)
            save(fig,'repeatability_'+metric,'Recording variation: '+metric+' (not measurement error)','repeatability_available.csv')
        selected=[sorted(grouped[k],key=lambda r:r['job_id'])[0] for k in sorted(grouped)]
        # Additional examples are selected by fixed degeneracy/split reasons, not outcomes.
        cases=[]
        for predicate in (lambda r:r['degeneracy']['a']!='MIXED' or r['degeneracy']['b']!='MIXED',lambda r:r['component_counts']['SPLIT_IN_B']>0):
            hits=[r for r in comparisons if predicate(r)]
            if hits:
                job=sorted(hits,key=lambda r:(r['task'],r['system'],r['job_id']))[0]['job_id']
                rr=next(r for r in valid if r['job_id']==job)
                if job not in {x['job_id'] for x in selected}:selected.append(rr)
        from motion_time_robustness_masks import stage_masks
        for k,r in enumerate(selected):
            with np.load(out/'trials'/r['job_id']/'speed.npz',allow_pickle=False) as z:s=z['speed_mm_s'];fs=float(z['fs']);lo=int(z['raw_indices'][0])
            x=(lo+np.arange(len(s)))/fs;fig,axes=plt.subplots(7,1,sharex=True,figsize=(12,10))
            axes[0].plot(x,s,lw=.5);axes[0].set_ylabel('mm/s')
            rulefig,ruleaxes=plt.subplots(6,1,sharex=True,figsize=(12,9))
            for j,t in enumerate(ts):
                zz=stage_masks(s,fs,t,c['baseline']['minimum_move_s'],c['baseline']['merge_low_gap_s'],lo,include_segments=False)
                fullx=np.r_[x,(lo+len(s))/fs]
                axes[j+1].step(fullx,np.r_[zz['masks']['final'],zz['masks']['final'][-1]],where='post',lw=.5);axes[j+1].set_ylabel('T='+str(t))
                for label in ('raw','after_gap','final'):ruleaxes[j].step(fullx,np.r_[zz['masks'][label],zz['masks'][label][-1]],where='post',label=label,lw=.65,alpha=.7)
                ruleaxes[j].set_ylabel('T='+str(t));ruleaxes[j].legend(fontsize=6,loc='upper right')
            axes[-1].set_xlabel('Original sample / native fs (s)');ruleaxes[-1].set_xlabel('Original sample / native fs (s)')
            name=f'example_{k+1:02}';save(fig,name,r['task']+' / '+r['system']+' | same-recording hypotheses','baseline_summaries.csv')
            save(rulefig,name+'_stages','Raw / gap merge / minimum move; all six T','rule_stages.csv')
            cases.append(dict(figure=name,job_id=r['job_id'],selection='FIRST_BY_TASK_SYSTEM_SOURCE_ORDER_OR_PRESPECIFIED_DEGENERACY_SPLIT'))
        dump(out/'examples.json',cases)
    else:
        facts['filter_statuses']=dict(Counter(r['status'] for r in data['filter_sensitivity']))
        facts['marker_cases_with_state_difference']=sum(r['comparison']['disagreement_intervals']>0 for r in data['marker_sensitivity'])
        facts['filter_cases_with_state_difference']=sum(r['comparison']['disagreement_intervals']>0 for r in data['filter_sensitivity'] if r['status']=='COMPUTED_PROVISIONAL')
        for name in ('marker_sensitivity','filter_sensitivity'):
            fig,axes=plt.subplots(max(1,(len(grouped)+3)//4),4,figsize=(17,4*max(1,(len(grouped)+3)//4)),squeeze=False)
            for ax,(task,system,fs) in zip(axes.flat,sorted(grouped)):
                rr=[r for r in data[name] if r['task']==task and r['system']==system and r['fs']==fs and r['status']=='COMPUTED_PROVISIONAL']
                ids=sorted({str(r.get('marker_subset',r.get('filter_id'))) for r in rr})
                for bid in ids:
                    ys=[]
                    for t in ts:
                        vals=[r['comparison']['disagreement_fraction'] for r in rr if r['threshold_mm_s']==t and str(r.get('marker_subset',r.get('filter_id')))==bid]
                        ys.append(float(np.median(vals)) if vals else np.nan)
                    ax.plot(ts,ys,'o-',label=bid,ms=3)
                ax.set_title(task+' / '+system+' / '+str(fs)+' Hz');ax.set_xlabel('Threshold mm/s');ax.set_ylabel('Median state disagreement');ax.legend(fontsize=6)
            save(fig,name,'One-factor setting dependence (not tracking error)',name+'.csv')
        fig,axes=plt.subplots(max(1,(len(grouped)+3)//4),4,figsize=(17,4*max(1,(len(grouped)+3)//4)),squeeze=False)
        for ax,(task,system,fs) in zip(axes.flat,sorted(grouped)):
            for t in ts:
                vals=[]
                for binid in range(3):
                    rr=[r['low_speed_fraction'] for r in data['time_bins'] if r['task']==task and r['system']==system and r['fs']==fs and r['threshold_mm_s']==t and r['bin_index']==binid and r['low_speed_fraction'] is not None]
                    vals.append(float(np.median(rr)) if rr else np.nan)
                ax.plot((1,2,3),vals,'o-',label='T='+str(t))
            ax.set_title(task+' / '+system+' / '+str(fs)+' Hz');ax.set_xlabel('Within-recording third');ax.set_ylabel('Median low-speed fraction');ax.legend(fontsize=6)
        save(fig,'time_bins','Global-mask slices (not fatigue or learning)','time_bins.csv')
    dump(out/'facts.json',facts);dump(out/'figure_manifest.json',manifest)
    save_table(out,'method_judgement',[dict(metric=m,method_status='PROVISIONAL',researcher_status_judge=None,
        retention_judgement='NOT_ASSESSED_NO_RESEARCH_CRITERIA',independent_reference_status='NOT_ESTABLISHED') for m in c['baseline']['candidate_metrics']])
    text='# 動作時間結構：既有資料穩健性診斷\n\n'
    text+=f'階段：{phase}；母集合{len(rows)}筆，原速度可算{len(valid)}筆，原不可估{len(rows)-len(valid)}筆。所有原不可估原因保留。\n\n'
    text+='工程與來源已通過事前驗收；本報告只描述操作設定間差異，沒有獨立物理真值。兩項方法PROVISIONAL，研究者status.judge留白，八項Score關聯維持未評估。\n\n'
    text+='## 執行結果（由表格產生）\n\n```json\n'+__import__('json').dumps(facts,ensure_ascii=False,indent=2)+'\n```\n\n'
    text+='## 判讀範圍\n\n'
    text+='低速比例與移動段速度中位數保留原定義；完整六門檻、規則網格及所有分支並列，無主要T、無窄範圍挑選。設定敏感可來自操作定義，不能直接當作演算法錯誤或量測不準。\n\n'
    text+='分段重疊與邊界delta只比較同錄製同速度軸；split／merge保留全部重疊關係，不硬配事件。兩側均無某狀態時Jaccard為null，另列退化，不能把空集合一致說成有辨識能力。\n\n'
    text+='排序翻轉同時提供精確符號與接近工程數值零的旗標；這不是最小研究重要差異。配對在門檻間及錄製間重複使用，不是獨立樣本，不作p值、ICC或因果推論。\n\n'
    text+='重複錄製sample SD使用錄製層級等權值及ddof=1；AVAILABLE及COMMON_ALL_THRESHOLDS並列，單次及無值均不可估，不填0。GridShot無重複時不推論重複性。\n\n'
    text+='時間三段只切global mask，不重分段或濾波；不推論疲勞／學習。兩標記差異可能含旋轉與標記位置影響，不能全當追蹤誤差；不擴大三標記主集合。濾波分支一次讀原始座標，不重濾已濾波速度，不重採樣。\n\n'
    text+='本輪能提供有條件保留探索、限制用途或不建議主要使用的證據；研究容忍度仍null，不能自動簽核主要指標可用，也不能打開Score閘門。\n\n'
    text+='## 全部資料與重播\n\n'
    text+='JSON／CSV含完整母集合、狀態、來源單位與原始索引；逐錄製NPZ保存速度與packbits masks，segment_components索引保留全部圖分量。資料表名稱見下列連結。\n\n'
    for name in data:text+=f'- [{name}.csv]({name}.csv) · [{name}.json]({name}.json)\n'
    text+='\n設定、來源及工程版本見analysis_config.json、references.json、code_version.json；RUN.ps1使用凍結code及新的輸出目錄；FINAL_HASHES.json保護全部bytes，封存後驗證另建新階段。\n'
    write(out/'REPORT.md',text)
    links=''.join('<li><a href="'+html.escape(m['png'])+'">'+html.escape(m['title'])+'</a> · <a href="'+html.escape(m['svg'])+'">SVG</a></li>' for m in manifest)
    write(out/'REPORT.html','<!doctype html><meta charset="utf-8"><title>既有資料穩健性診斷</title><style>body{max-width:1200px;margin:2em auto;font:17px sans-serif}pre{white-space:pre-wrap;line-height:1.55}</style><pre>'+html.escape(text)+'</pre><ul>'+links+'</ul>')
    return facts
