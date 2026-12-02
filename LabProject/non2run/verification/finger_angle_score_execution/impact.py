"""Measured alternatives on invented geometry, never research observations."""
from pathlib import Path
import sys
import numpy as np
from scipy.signal import butter,sosfiltfilt

HERE=Path(__file__).resolve().parent;UNIT=HERE.parents[1]
sys.path[:0]=[str(UNIT/'tools'),str(UNIT/'tests')]
from test_finger_angle_score import fixture,calculate
from kinematic_angles import angle_between
from reproduction_io import dump


def main():
    f=fixture(30,2200);f['start_1based']=101
    t=np.arange(2200)/100
    f['points'][:,3,1]+=.8*np.sin(2*np.pi*30*t)+.3*np.sin(2*np.pi*.5*t)
    f['points'][:100,3,1]+=5
    main=calculate(f)
    raw=f['points'][100:2100]
    unfiltered=angle_between(raw[:,1]-raw[:,0],raw[:,3]-raw[:,2])
    sos=butter(2,10/.802,fs=100,output='sos')
    full=sosfiltfilt(sos,f['points'],axis=0,padtype='odd',padlen=9)[100:2100]
    full_angle=angle_between(full[:,1]-full[:,0],full[:,3]-full[:,2])
    ignored=angle_between(main['filtered'][:,1]-main['filtered'][:,0],main['filtered'][:,2]-main['filtered'][:,1])
    result=dict(assumption='Invented coordinates, sample rate, oscillation and outside-window discontinuity; not study magnitudes.',
        primary_mean=main['mean_angle'],primary_time_sd=main['sd_angle'],maximum=float(main['angles'].max()),
        no_filter_mean=float(unfiltered.mean()),filter_full_before_crop_mean=float(full_angle.mean()),
        fourth_ignored_mean=float(ignored.mean()),fourth_ignored_mean_difference=float(ignored.mean()-main['mean_angle']))
    dump(HERE/'IMPACT.json',result)
    print('SYNTHETIC_ANGLE_IMPACT_SAVED')


if __name__=='__main__':main()
