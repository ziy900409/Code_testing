"""Independent reader/filter/window audit; writes only a new study stage."""
import argparse
import gc
from pathlib import Path
import sys
import traceback
import ezc3d
import numpy as np
import pandas as pd
from scipy import signal
from emg_cohort import FloatC3D,PARAMETERS
from emg_cohort_run import save
from reproduction_io import new_archive,seal,verify_archive,source,sha,load,snapshot,provenance


def run(root,raw,out):
    verify_archive(raw); raw_seal=sha(raw/'FINAL_HASHES.json')
    rows=load(raw/'trial_lineage.json'); metrics=load(raw/'trial_channel_results.json'); checks=[]
    for subject in sorted({j['subject'] for j in rows}):
        # Source selection is based on size, independent of QC or findings.
        j=min((j for j in rows if j['subject']==subject),key=lambda j:(j['motion_source']['size'],j['motion_source']['path']))
        path=source(root,j['motion_source']['path']); oracle=ezc3d.c3d(str(path)); c=FloatC3D(path)
        differences=[]
        for i in range(c.nc):
            if j['system']=='Vicon' and not ('.IM EMG' in c.labels[i] and not c.labels[i].startswith('Sensor')): continue
            y=c.channel(i); expected=oracle['data']['analogs'][0,i]
            differences.append(float(np.max(abs(y-expected))))
        clock=bool(c.fm==oracle['header']['points']['frame_rate'] and c.fa==oracle['header']['analogs']['frame_rate'])
        checks.append(dict(subject=subject,check='independent_ezc3d_reader',motion_path=j['motion_source']['path'],
            source_sha256=sha(path),selection='smallest motion file per subject, no QC selection',
            max_absolute_difference=max(differences),clocks_equal=clock,passed=max(differences)<1e-10 and clock))
        del oracle; c.close(); gc.collect()
        selected=[r for r in metrics if r['trial']==j['trial'] and r['status']=='VALID_RAW_AMPLITUDE']
        if j['system']=='Vicon':
            c=FloatC3D(path); stream=None
        else:
            stream=pd.read_csv(source(root,j['emg_source']['path'])); c=None
        for r in selected:
            lo,hi=r['raw_start'],r['raw_stop']; fs=r['rate_hz']
            if c:
                idx=c.labels.index(r['raw_channel']); x=c.channel(idx)[lo:hi]
                boundary_ok=lo==0 and hi==round(r['duration_seconds']*c.fa)
            else:
                idx=list(stream.columns).index(r['raw_channel']); ts=stream.iloc[:,idx-1].to_numpy(float)
                start,stop=j['emg_interval_seconds']
                ids=np.flatnonzero(np.isfinite(ts)&(ts>=start)&(ts<stop))
                boundary_ok=bool(len(ids) and ids[0]==lo and ids[-1]+1==hi and np.array_equal(ids,np.arange(lo,hi)))
                x=stream[r['raw_channel']].to_numpy(float)[lo:hi]
            b,a=signal.butter(2,PARAMETERS['bandpass_hz'],btype='bandpass',fs=fs)
            independently_filtered=signal.filtfilt(b,a,x,padtype='odd',padlen=15)
            value=float(np.linalg.norm(independently_filtered)/np.sqrt(len(x)))
            relative_error=abs(value-r['rms'])/r['rms']
            checks.append(dict(subject=subject,trial=r['trial'],muscle=r['muscle'],check='BA_filter_and_interval',
                relative_error=relative_error,boundaries_equal=boundary_ok,passed=relative_error<1e-8 and boundary_ok))
        if c:c.close()
        print('INDEPENDENT_READER_CHECKPOINT',flush=True)
    before=load(raw/'inputs_after.json'); after={name:snapshot(source(root,name)) for name in before}
    save(out/'source_recheck.json',dict(unchanged=before==after,files=len(after),observed=after))
    if before!=after:raise ValueError('SOURCE_CHANGED_SINCE_RAW_PROCESSING')
    verify_archive(raw,raw_seal)
    save(out/'independent_checks.json',checks);save(out/'code_version.json',provenance())
    save(out/'run.json',dict(status='PASS' if all(x['passed'] for x in checks) else 'FAIL',
        source_invariance=True,raw_seal=raw_seal,checks=len(checks),passed=sum(x['passed'] for x in checks),
        method_approval=False,scope='Twelve independent source reader checks and valid channels of selected files; not every raw waveform independently filtered'))
    if not all(x['passed'] for x in checks):raise ValueError('INDEPENDENT_CHECK_FAILED')


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--raw-stage',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.data_root).resolve();out=new_archive(root,Path(a.output))
    try:run(root,source(root,a.raw_stage),out);seal(out);print('SEALED_INDEPENDENT_VALIDATION')
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');print('INCOMPLETE_VALIDATION_SEE_FAILURE');return 1
    return 0


if __name__=='__main__':sys.exit(main())
