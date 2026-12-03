"""Prespecified filter/edge and transparent complete-cell sensitivity; no selection."""
import numpy as np
import pandas as pd
from emg_cohort_analysis import condition_cells,contrasts,fit_within


def sensitivities(frame,effects,models):
    outputs=[]; angle=[]
    variants=[('historic_notch','historic_notch_rms'),('trim_edges_halfsecond','edge_trim_rms'),
              ('mean_rectified','mean_rectified'),('raw_MVC_reference_ratio','raw_MVC_reference_ratio_percent'),
              ('complete_condition_trials','rms')]
    for label,column in variants:
        f=frame.copy()
        if label=='complete_condition_trials':
            valid=f[f.status=='VALID_RAW_AMPLITUDE']
            counts=valid.groupby(['subject','task','muscle','condition']).trial.transform('size')
            required=np.where(valid.task=='GridShot',1,3)
            f=f.loc[valid.index[counts.to_numpy()==required]].copy()
        f['rms']=f[column]
        f=f[(f.status!='VALID_RAW_AMPLITUDE')|(f.rms.notna()&(f.rms>0))].copy()
        if label=='raw_MVC_reference_ratio': f['unit']='raw_reference_ratio'
        cells=condition_cells(f); pairs,e=contrasts(cells)
        e['sensitivity']=label
        main=effects[['task','muscle','contrast','system','n','mean_log2_ratio']].rename(columns={'n':'main_n','mean_log2_ratio':'main_log2_ratio'})
        e=e.merge(main,on=['task','muscle','contrast','system'],how='left')
        e['log2_difference_from_main']=e.mean_log2_ratio-e.main_log2_ratio
        outputs.extend(e.to_dict('records'))
        for (task,muscle),g in f[(f.status=='VALID_RAW_AMPLITUDE')&f.angle_mean_degrees.notna()].groupby(['task','muscle']):
            row,_=fit_within(g.reset_index(drop=True)); row.update(task=task,muscle=muscle,sensitivity=label)
            angle.append(row)
    return pd.DataFrame(outputs),pd.DataFrame(angle)
