"""Independent read-only checks and a study-local explanatory report. No real defaults."""
import argparse,html,math,sys,traceback
from pathlib import Path
import ezc3d
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from reproduction_io import dump,load,new_archive,provenance,seal,sha,source,verify_archive


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);root=a.data_root.absolute()
    try:prior=source(root,str(a.input.absolute().relative_to(root)));out=new_archive(root,a.output)
    except Exception:print('REJECTED_BEFORE_START');return 2
    try:
        verify_archive(prior);prior_hash=sha(prior/'FINAL_HASHES.json');code=provenance()
        records=load(prior/'diagnostics.json');rows=[];checks=[]
        for r in records:
            raw_path=source(root,r['source']['path']);assert sha(raw_path)==r['source']['sha256']
            c=ezc3d.c3d(str(raw_path));assert c['parameters']['POINT']['UNITS']['value']==['mm']
            lo,hi=r['raw_indices'];indices=r['source']['indices']
            original=c['data']['points'][:3,indices,lo:hi].transpose(2,1,0)
            with np.load(prior/'trials'/r['trial']/'diagnostic_signals.npz') as z:
                g=z['relative_raw'].copy();f=z['relative_filtered'].copy();local=z['body_relative'].copy();times=z['times'].copy()
            np.testing.assert_array_equal(g,original[:,0]-original[:,1])
            n=len(f);mx=math.fsum(map(float,f[:,0]))/n;my=math.fsum(map(float,f[:,1]))/n
            vx=math.fsum((float(v)-mx)**2 for v in f[:,0])/(n-1)
            vy=math.fsum((float(v)-my)**2 for v in f[:,1])/(n-1)
            cv=math.fsum((float(x)-mx)*(float(y)-my) for x,y in f[:,:2])/(n-1)
            scalar_area=math.pi*5.99*math.sqrt(vx*vy-cv*cv)
            np.testing.assert_allclose(scalar_area,r['formal_area'],rtol=1e-10,atol=1e-9)
            # Independent scalar within/between trace; matrices are checked separately in the driver.
            for block in r['blocks']:
                groups=np.floor(times/block['seconds']).astype(int);between=0.
                for key in sorted(set(groups)):
                    v=f[groups==key,:2];sx=math.fsum(map(float,v[:,0]))/len(v);sy=math.fsum(map(float,v[:,1]))/len(v)
                    between+=len(v)*((sx-mx)**2+(sy-my)**2)
                share=between/((n-1)*(vx+vy))
                np.testing.assert_allclose(share,block['between_trace_share'],rtol=1e-10,atol=1e-10)
            body_check='UNAVAILABLE'
            if r['body_frame']['status']=='AVAILABLE':
                ps=[c['data']['points'][:3,r['mouse_markers'][k]['index'],lo:hi].T for k in ('M1','M2','M3')]
                x=ps[1]-ps[0];x/=np.linalg.norm(x,axis=1)[:,None]
                y=np.cross(x,ps[2]-ps[0]);y/=np.linalg.norm(y,axis=1)[:,None];z=np.cross(x,y)
                independent=np.column_stack([np.sum(axis*g,axis=1) for axis in (x,y,z)])
                np.testing.assert_allclose(local,independent,atol=1e-8,rtol=1e-10);body_check='PASS'
            checks.append(dict(trial=r['trial'],source_hash=True,raw_vector=True,unit_mm=True,scalar_area=True,
                all_block_trace_partitions=True,independent_body=body_check))
            rows.append(dict(subject=r['subject'],condition=r['condition'],capture_trial=r['capture_trial'],trial=r['trial'],
                formal_area=r['formal_area'],raw_area=r['raw_unfiltered_area_diagnostic'],
                raw_filtered_difference_percent=100*(r['raw_over_filtered_area']-1),
                body_global_trace_percent=100*r['body_frame']['body_over_global_trace'] if body_check=='PASS' else None,
                body_plane_area_diagnostic=r['body_frame'].get('body_plane_area_diagnostic'),
                raw_distance_mean=float(np.mean(np.linalg.norm(g,axis=1))),
                raw_distance_std=float(np.std(np.linalg.norm(g,axis=1),ddof=1)),
                between_1s_trace_percent=100*r['blocks'][0]['between_trace_share'],
                max_raw_relative_step=r['steps']['relative_raw']['max'],target=r['is_target']))
        table=pd.DataFrame(rows);table.to_csv(out/'independently_checked_trials.csv',index=False,encoding='utf-8-sig')
        groups=[]
        for (person,condition),part in table.groupby(['subject','condition'],sort=True):
            groups.append(dict(subject=person,condition=condition,n=len(part),
                mean_area=float(part.formal_area.mean()),min_area=float(part.formal_area.min()),max_area=float(part.formal_area.max()),
                raw_filtered_difference_percent_min=float(part.raw_filtered_difference_percent.min()),
                raw_filtered_difference_percent_max=float(part.raw_filtered_difference_percent.max()),
                body_global_trace_percent_min=float(part.body_global_trace_percent.min()),
                body_global_trace_percent_max=float(part.body_global_trace_percent.max()),
                raw_distance_mean=float(part.raw_distance_mean.mean()),raw_distance_std_mean=float(part.raw_distance_std.mean()),
                max_trial_sum_share=float(part.formal_area.max()/part.formal_area.sum()),target=bool(part.target.all())))
        gt=pd.DataFrame(groups);gt.to_csv(out/'group_diagnosis.csv',index=False,encoding='utf-8-sig')
        display=gt[['subject','condition','n','mean_area','min_area','max_area','body_global_trace_percent_min',
                    'body_global_trace_percent_max','raw_distance_mean','raw_distance_std_mean']].copy()
        display.columns=['Subject','Condition','n','Mean area','Min area','Max area','Body/global trace % min','Body/global trace % max','Mean distance','Mean distance SD']
        display=display.map(lambda v:f'{v:.4g}' if isinstance(v,(float,np.floating)) else str(v))
        fig=Figure(figsize=(18,5),layout='constrained');ax=fig.subplots();ax.axis('off')
        tab=ax.table(cellText=display.values,colLabels=display.columns,loc='center',cellLoc='center')
        tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.8)
        ax.set_title('All four conditions of the specified subjects. Formal area mm²; raw distance mm. Body frame: diagnostic only.')
        fig.savefig(out/'controls.png',dpi=150);fig.clear()
        text=['<h1>LargeFlick：指定高面積條件的診斷結論</h1>',
            '<p><b>平均重算一致；三組均為三次試次持續偏高，並非單次錯誤平均。</b>全域XY的長弧形相對向量，是目前最明確的資料特徵。換成隨滑鼠三點轉動的座標作探針後，3D總變異大幅減少；支持座標方向變化是重要貢獻，不能直接讀成手指在滑鼠上滑動同樣大的面積。</p>',
            '<p>正式指標是20秒的 M2 − R.M.Finger1 全域XY covariance橢圓面積。相減消除共同平移；整組一起旋轉時，此向量的全域方向仍會改變。此處只比較座標表達；不把mouse-frame結果改成正式結果。</p>',
            '<h2>各指定條件</h2>']
        for r in groups:
            if not r['target']:continue
            part=table[(table.subject==r['subject'])&(table.condition==r['condition'])].sort_values('capture_trial')
            text+=['<h3>'+html.escape(r['subject']+' / '+r['condition'])+'</h3>',
                f"<p>等權平均 {r['mean_area']:.2f} mm²；三次面積："+'、'.join(f'{v:.2f}' for v in part.formal_area)+' mm²。'+
                f"最大單次占三次總面積 {100*r['max_trial_sum_share']:.1f}%。三點mouse-frame的3D總變異／global為 {r['body_global_trace_percent_min']:.2f}–{r['body_global_trace_percent_max']:.2f}%；這是總變異(trace)比例，絕非面積或旋轉因果百分比。原始比濾波面積高 {r['raw_filtered_difference_percent_min']:.3f}–{r['raw_filtered_difference_percent_max']:.3f}%，不支持濾波把面積放大。</p>"]
        text+=['<h2>固定對照</h2><img style="width:100%;max-width:1800px" src="controls.png">',
            '<p>對照事先固定為這兩人的全部四條件、及舊封存相同條件全部受試者；原始診斷階段保留完整配對表。此圖用同兩人的四條件看整體量級，不據此排除任何試次。</p>',
            '<h2>追蹤與缺失的判定界線</h2>',
            '<p>九次主要標記在正式窗內無負residual或非有限座標；仍有小幅逐幀雜訊與滑鼠點間距離波動。沒有獨立的錯標／硬體異常閾值，故不能據此宣稱所有追蹤均無誤，也不將跳點旗標等同故障。軌跡與距離圖支持反覆方向變化；實際動作成因、握持與硬體原因需錄影或採集紀錄確認。</p>',
            '<p>相對向量長度、mouse-frame探針、短區塊均值分解皆是診斷；不修改正式20秒窗、濾波、試次權重、納入規則或p值。三個標記的局部座標對幾何／追蹤雜訊敏感，尚非已核可的替代研究指標。</p>',
            '<h2>證據</h2><ul><li><a href="../'+html.escape(prior.name)+'/REPORT.html">逐試次六面板圖、原始診斷與來源鏈</a></li><li><a href="group_diagnosis.csv">各組可追溯數值表</a></li><li><a href="independently_checked_trials.csv">逐試次獨立重算表</a></li></ul>']
        (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font-family:Arial,sans-serif;max-width:1800px;margin:30px;line-height:1.6}</style>'+''.join(text),encoding='utf-8',newline='\n')
        verify_archive(prior,prior_hash);run=load(prior/'run.json');verify_archive(root/run['prior_batch']['path'],run['prior_batch']['seal_sha256'])
        dump(out/'CHECKS.json',checks);dump(out/'run.json',dict(provenance=code,prior_path=prior.relative_to(root).as_posix(),
            prior_seal_sha256=prior_hash,independent_checks_passed=True,formal_archive_unchanged=True,method_judge='PROVISIONAL_DIAGNOSTIC_ONLY'))
        seal(out);print('INDEPENDENT_DIAGNOSTIC_INTERPRETATION_SEALED');return 0
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_INTERPRETATION_STAGE');return 1


if __name__=='__main__':raise SystemExit(main())
