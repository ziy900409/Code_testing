"""Package a sealed analysis with generated sensitivity interpretation; no refitting."""
import argparse
import html
from pathlib import Path
import shutil
import sys
import traceback
import numpy as np
import pandas as pd
from reproduction_io import new_archive,seal,verify_archive,source,sha,load,provenance
from emg_cohort_run import save


def publish(root,analysis,out):
    verify_archive(analysis); digest=sha(analysis/'FINAL_HASHES.json')
    for path in sorted(analysis.rglob('*')):
        if not path.is_file() or path.name=='FINAL_HASHES.json':continue
        rel=path.relative_to(analysis); target=out/rel
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    f=pd.read_csv(analysis/'paired_sensitivity.csv')
    f=f[(f.system=='All')&(f.sensitivity=='historic_notch')&(f.status=='EXPLORATORY')].copy()
    f['main_ratio']=2**f.main_log2_ratio;f['notch_ratio']=2**f.mean_log2_ratio
    f['direction_reversed']=f.mean_log2_ratio*f.main_log2_ratio<0
    selected=f.loc[f.log2_difference_from_main.abs().nlargest(6).index,
        ['task','muscle','contrast','n','main_ratio','notch_ratio','direction_reversed','log2_difference_from_main']]
    note='''<div class="notice"><strong>濾波敏感度會影響方向，不能把主圖的每個增減當成穩定肌群適應。</strong>
<p>下表按主規格與歷史notch規格差異最大者列出，屬事後敏感度摘要。兩種規格都沒有產生多重比較校正後的B對照證據；部分方向會翻轉，應待頻譜／雜訊來源及方法判定補足後再作生理詮釋。主分析沒有依這些結果改選方法。</p>'''
    note+=selected.to_html(index=False,float_format=lambda x:f'{x:.4g}',border=0)
    note+='</div>'
    text=(analysis/'REPORT.html').read_text(encoding='utf-8')
    text=text.replace('<h2>方法、證據與可信度</h2>',note+'<h2>方法、證據與可信度</h2>',1)
    legend='<p>角度—EMG散點圖顏色：<span style="color:#343a40">● B</span>、<span style="color:#0072b2">● I</span>、<span style="color:#d55e00">● DA</span>、<span style="color:#009e73">● HS</span>。線為模型的人內條件調整斜率；散點為試次，推論仍以受試者cluster為單位。</p>'
    text=text.replace('<h3>同一人夾角與 EMG</h3>','<h3>同一人夾角與 EMG</h3>'+legend)
    (out/'REPORT.html').write_text(text,encoding='utf-8')
    save(out/'publication_provenance.json',dict(analysis_stage=analysis.relative_to(root).as_posix(),analysis_seal=digest,
        changes='Generated notch sensitivity interpretation and condition color legend; no data, estimates or inclusion changed',
        code=provenance()))
    shutil.copyfile(Path(__file__),out/Path(__file__).name)
    verify_archive(analysis,digest)
    run=load(out/'run.json'); run['publication_source']=dict(path=analysis.relative_to(root).as_posix(),seal=digest)
    save(out/'run.json',run)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--analysis-stage',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.data_root).resolve();out=new_archive(root,Path(a.output))
    try:publish(root,source(root,a.analysis_stage),out);seal(out);print('SEALED_FINAL_EMG_REPORT')
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_PUBLICATION_SEE_FAILURE');return 1
    return 0


if __name__=='__main__':sys.exit(main())
