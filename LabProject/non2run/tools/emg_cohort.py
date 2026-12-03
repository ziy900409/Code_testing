"""Explicit native-rate EMG estimands. No participant paths or method approval."""
import struct
from pathlib import Path
import numpy as np
from scipy import signal, stats

MUSCLES = ('Extensor Carpi Radialis', 'Flexor Carpi Radialis', 'Triceps Brachii',
           'Extensor Carpi Ulnaris', '1st Dorsal Interosseous', 'Abductor Digiti Quinti',
           'Extensor Indicis', 'Biceps Brachii')
PREFIXES = ('ExtRad', 'FleRad', 'Triceps', 'ExtUlnar', 'DorInter', 'AbdDigMin', 'ExtInd', 'Biceps')
CSV_NAMES = ('Mini sensor 1: EMG 1','Mini sensor 2: EMG 2','Mini sensor 3: EMG 3',
             'Quattro sensor 4: EMG.A 4','Quattro sensor 4: EMG.B 4',
             'Quattro sensor 4: EMG.C 4','Quattro sensor 4: EMG.D 4','Avanti sensor 5: EMG 5')
TASK_SECONDS = dict(GridShot=150, LargeFlick=20, SmallFlick=20, SmallTrack=20)
NOTCH = dict(Vicon=[[49,51],[99.5,100.5],[149.5,150.5],[199.5,200.5],
    [249.5,250.5],[299.5,300.5],[349.5,350.5],[295,297],[369,371],[73,75],[399,401]],
    Cortex=[[59,61],[295.5,296.5],[369.5,370.5],[179,181],[299,301],[419,421]])
PARAMETERS = dict(bandpass_hz=[20/.802,450/.802],order=2,padtype='odd',padlen=15,
    resampling=False,main_notch=False,mvc_window_seconds=.5,clock_jitter_samples=.05,
    paired_family=96,angle_family=32,method_status='provisional')


class FloatC3D:
    """Intel float32 C3D mmap reader, rejects unsupported representations."""
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open('rb') as f:
            h=f.read(512)
            if h[1]!=80: raise ValueError('C3D_BAD_SIGNATURE')
            f.seek((h[0]-1)*512); ph=f.read(4)
            if ph[3]!=84: raise ValueError('C3D_NOT_INTEL')
            f.seek((h[0]-1)*512); b=f.read(ph[2]*512)
        groups={}; raw=[]; pos=4
        while pos+2<len(b):
            size,gid=struct.unpack_from('<bb',b,pos)
            if not size or not gid: break
            name=b[pos+2:pos+2+abs(size)].decode('latin1').strip()
            ptr=pos+2+abs(size); jump=struct.unpack_from('<h',b,ptr)[0]; data=ptr+2
            if gid<0: groups[-gid]=name
            else:
                typ,ndim=struct.unpack_from('<bB',b,data); dims=list(b[data+2:data+2+ndim]); begin=data+2+ndim
                count=int(np.prod(dims)) if dims else 1
                if typ==-1:
                    width=dims[0] if dims else 1
                    val=[b[i:i+width].decode('latin1').rstrip(' \x00') for i in range(begin,begin+count,width)] if width else []
                elif typ in (1,2,4):
                    val=np.frombuffer(b,dtype={1:'i1',2:'<i2',4:'<f4'}[typ],count=count,offset=begin).tolist()
                else: raise ValueError('C3D_UNSUPPORTED_PARAMETER')
                raw.append((gid,name,val))
            if jump==0: break
            if jump<2: raise ValueError('C3D_BAD_PARAMETER_LINK')
            pos=ptr+jump
        self.p={groups[g]+':'+n:v for g,n,v in raw}
        self.np,self.na,self.first,last=struct.unpack_from('<4H',h,2)
        scale=struct.unpack_from('<f',h,12)[0]
        block,ratio=struct.unpack_from('<HH',h,16)
        self.fm=struct.unpack_from('<f',h,20)[0]
        if scale>=0 or self.fm<=0: raise ValueError('C3D_NOT_FLOAT_OR_BAD_CLOCK')
        self.frames=last-self.first+1
        self.nc=int(self.p['ANALOG:USED'][0]); self.fa=float(self.p['ANALOG:RATE'][0])
        self.ratio=ratio
        if self.na!=ratio*self.nc or not np.isclose(self.fa,self.fm*ratio): raise ValueError('C3D_CLOCK_DISAGREEMENT')
        if int(self.p['POINT:USED'][0])!=self.np: raise ValueError('C3D_POINT_COUNT_DISAGREEMENT')
        self.labels=sum((self.p.get('ANALOG:LABELS'+s,[]) for s in ('','2','3')),[])
        self.units=sum((self.p.get('ANALOG:UNITS'+s,[]) for s in ('','2','3')),[])
        if len(self.labels)!=self.nc or len(self.units)!=self.nc: raise ValueError('C3D_CHANNEL_COUNT_DISAGREEMENT')
        self.data=np.memmap(self.path,dtype='<f4',mode='r',offset=(block-1)*512,
            shape=(self.frames,4*self.np+self.na))

    def channel(self, index):
        raw=self.data[:,4*self.np:].reshape(self.frames,self.ratio,self.nc)[:,:,index].reshape(-1).astype(float)
        offset=self.p['ANALOG:OFFSET'][index]
        scale=self.p['ANALOG:SCALE'][index]; general=self.p['ANALOG:GEN_SCALE'][0]
        return (raw-offset)*scale*general

    def close(self):
        self.data._mmap.close()


def segment_indices(fs, count, start, duration):
    if not np.isfinite([fs,start,duration]).all() or fs<=0 or start<0 or duration<=0:
        raise ValueError('INVALID_WINDOW')
    lo=int(np.ceil(start*fs-1e-8)); hi=int(np.ceil((start+duration)*fs-1e-8))
    if lo<0 or hi>count or hi<=lo: raise ValueError('INSUFFICIENT_DURATION')
    return lo,hi


def task_emg_start(start_1based, motion_rate, trigger_index, analog_rate):
    if int(start_1based)!=start_1based or start_1based<1: raise ValueError('INVALID_STAGE_START')
    return (start_1based-1)/motion_rate-trigger_index/analog_rate


def signal_qc(x, fs):
    x=np.asarray(x,float); finite=np.isfinite(x)
    if not len(x) or not finite.all(): raise ValueError('NONFINITE_OR_EMPTY_SIGNAL')
    if not np.any(x): raise ValueError('ALL_ZERO_SIGNAL')
    if np.ptp(x)==0: raise ValueError('CONSTANT_SIGNAL')
    changes=np.r_[0,np.flatnonzero(np.diff(x)!=0)+1,len(x)]
    run=int(np.max(np.diff(changes)))
    raw_rms=float(np.sqrt(np.mean(x*x)))
    return dict(raw_rms=raw_rms,raw_min=float(x.min()),raw_max=float(x.max()),
        zero_fraction=float(np.mean(x==0)),longest_constant_run=run,
        possible_flatline=run/fs>=.01,extreme_fraction=float(np.mean((x==x.min())|(x==x.max()))),
        peak_to_rms=float(np.max(abs(x))/raw_rms),adc_clipping='unknown_no_rail_evidence')


def bandpassed(x,fs):
    if not np.isfinite(fs) or fs<=2*PARAMETERS['bandpass_hz'][1]: raise ValueError('FS_BELOW_BANDPASS_NYQUIST')
    if len(x)<=15 or not np.isfinite(x).all(): raise ValueError('BAD_FILTER_INPUT')
    sos=signal.butter(2,PARAMETERS['bandpass_hz'],btype='bandpass',fs=fs,output='sos')
    return signal.sosfiltfilt(sos,np.asarray(x,float),padtype='odd',padlen=15)


def amplitude(x,fs,system):
    qc=signal_qc(x,fs); y=bandpassed(x,fs)
    rms=float(np.sqrt(np.mean(y*y)))
    if rms<=0 or not np.isfinite(rms): raise ValueError('INVALID_FILTERED_AMPLITUDE')
    z=y.copy()
    for cutoff in NOTCH[system]:
        z=signal.sosfiltfilt(signal.butter(2,cutoff,btype='bandstop',fs=fs,output='sos'),z,padlen=15)
    k=int(round(.5*fs))
    qc.update(rms=rms,mean_rectified=float(np.mean(abs(y))),
        historic_notch_rms=float(np.sqrt(np.mean(z*z))),
        edge_trim_rms=float(np.sqrt(np.mean(y[k:-k]**2))) if len(y)>2*k else None,
        bandpass_power_fraction=float(np.mean(y*y)/np.mean(np.asarray(x)**2)))
    return qc,y


def mvc_reference(y,fs):
    width=int(round(.5*fs))
    if width<1 or len(y)<width or not np.isfinite(y).all(): raise ValueError('INVALID_MVC_SUPPORT')
    s=np.r_[0,np.cumsum(np.asarray(y,float)**2)]
    means=(s[width:]-s[:-width])/width
    at=int(np.argmax(means)); value=float(np.sqrt(max(0,means[at])))
    if value<=0 or not np.isfinite(value): raise ValueError('INVALID_MVC_DENOMINATOR')
    return dict(value=value,raw_start=at,raw_stop=at+width,window_seconds=width/fs)


def reference_ratio(value,denominator):
    if not np.isfinite([value,denominator]).all() or value<0 or denominator<=0:
        raise ValueError('INVALID_MVC_DENOMINATOR')
    return 100*value/denominator


def paired_effect(log2_ratios):
    d=np.asarray(log2_ratios,float); n=len(d)
    if n<3 or not np.isfinite(d).all(): raise ValueError('INSUFFICIENT_PAIRS')
    mean=float(d.mean()); sd=float(d.std(ddof=1)); se=sd/np.sqrt(n)
    half=float(stats.t.ppf(.975,n-1)*se)
    signs=2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1
    p=float(np.mean(abs((signs*d).mean(axis=1))>=abs(mean)-1e-12))
    return dict(n=n,mean_log2_ratio=mean,ci_low=mean-half,ci_high=mean+half,
        geometric_ratio=2**mean,ratio_ci_low=2**(mean-half),ratio_ci_high=2**(mean+half),
        dz=mean/sd if sd>0 else None,p=p,p_bonferroni=min(1.,p*96),
        loo_min=float(min(np.delete(d,i).mean() for i in range(n))),
        loo_max=float(max(np.delete(d,i).mean() for i in range(n))))
