"""Standard-library fallback: detector needs psutil, which is intentionally not installed."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from reproduction_io import dump


def main():
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(n,ctypes.c_ulonglong) for n in
            ('total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended')]]
    m=Memory();m.length=ctypes.sizeof(Memory)
    ok=ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    disk=shutil.disk_usage(HERE)
    gpu=shutil.which('nvidia-smi')
    gpu_info=None
    if gpu:
        p=subprocess.run([gpu,'--query-gpu=name,memory.total','--format=csv,noheader'],capture_output=True,text=True)
        gpu_info=p.stdout.strip() if p.returncode==0 else 'UNAVAILABLE'
    dump(HERE/'RESOURCES.json',dict(logical_cpu=os.cpu_count(),memory=dict(total=m.total_phys,available=m.avail_phys) if ok else None,
        disk=dict(total=disk.total,free=disk.free),gpu=gpu_info,detector_fallback='psutil absent; no dependency installed',
        strategy='Sequential trial reads, release C3D and GC per trial; independent scalar checks per trial. No GPU or parallel full-signal retention.'))
    print('RESOURCE_CHECK_SAVED')


if __name__=='__main__':main()
