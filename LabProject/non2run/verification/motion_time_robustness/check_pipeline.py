"""Pure-synthetic end-to-end CLI/replay test; no study files are opened."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

UNIT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(UNIT/'tools'))
from motion_time_robustness_io import configuration,sha,load,dump,verify_archive,new_archive,seal
from io_fixture import build


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--smoke-output',type=Path,default=Path(__file__).parent/'io_engineering/smoke.json');a=ap.parse_args()
    a.output.mkdir(exist_ok=False)
    scratch=Path(tempfile.mkdtemp(prefix='motion_robustness_pipeline_')).resolve()
    root=scratch/'synthetic_study';root.mkdir();outside=scratch/'outside_checkout';outside.mkdir()
    code_sources=[p for p in (UNIT/'tools').glob('motion_time_robustness*.py') if not p.name.endswith('_engineering.py')]
    code_sources += [UNIT/'tests/test_motion_time_robustness_io.py',Path(__file__),Path(__file__).with_name('io_fixture.py'),Path(__file__).with_name('analysis_config.json')]
    start_hashes={p.relative_to(UNIT).as_posix():sha(p) for p in code_sources}
    c,rows=build(root,configuration());config=scratch/'config.json';dump(config,c)
    gate=new_archive(scratch,scratch/'fixture_engineering')
    dump(gate/'run.json',dict(status='PASS_MOTION_TIME_ROBUSTNESS_ENGINEERING',sources=start_hashes,
        fixture_provenance='Fictional sealed source fixture for IO acceptance only; never used with study data.'))
    seal(gate)
    entry=UNIT/'tools/motion_time_robustness_run.py';steps=[];made={}
    def run(name,mode,options,script=entry):
        out=root/'6.Reproducibility'/name
        cmd=[sys.executable,'-B',str(script),mode,'--data-root',str(root),'--config',str(config),'--output',str(out),*map(str,options)]
        p=subprocess.run(cmd,cwd=outside,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (a.output/(name+'.log')).write_text(p.stdout+p.stderr,encoding='utf-8')
        if p.returncode:
            failure=out/'failure.txt'
            if failure.exists():(a.output/(name+'_failure.txt')).write_bytes(failure.read_bytes())
            raise AssertionError('PIPELINE_'+name+'_EXIT_'+str(p.returncode)+' scratch='+str(scratch))
        h=sha(out/'FINAL_HASHES.json');verify_archive(out,h)
        r=load(out/'run.json');steps.append(dict(name=name,status=r['status'],exit_code=p.returncode,seal_sha256=h))
        made[name]=(out.relative_to(root).as_posix(),h,out)
        print(name,r['status'],flush=True)
    run('preflight','preflight',['--engineering',gate])
    for phase in ('primary','secondary'):
        p,h,_=made['preflight'];run(phase,'analyze',['--phase',phase,'--preflight',p,'--preflight-seal',h])
        p,h,path=made[phase]
        # Replay validator from frozen tools, while cwd is outside the checkout.
        run(phase+'_validation','validate',['--report',p,'--report-seal',h],path/'code/tools/motion_time_robustness_run.py')
        package=load(path/'code_version.json')['files']
        required=['tests/test_motion_time_robustness_io.py','verification/motion_time_robustness/io_fixture.py',
            'tools/motion_time_robustness_validate.py','verification/motion_time_robustness/analysis_config.json']
        assert all(k in package for k in required),'FROZEN_REQUIRED_FILES'
        assert load(path/'run.json')['recordings']==len(rows),'FULL_MOTHER_SET'
    options=[]
    for role in ('primary','secondary','primary_validation','secondary_validation'):
        p,h,_=made[role];options+=['--'+role.replace('_','-'),p,'--'+role.replace('_','-')+'-seal',h]
    run('delivery','delivery',options)
    end_hashes={p.relative_to(UNIT).as_posix():sha(p) for p in code_sources}
    assert start_hashes==end_hashes,'CODE_CHANGED_DURING_SMOKE'
    proof=dict(status='PASS_MOTION_TIME_ROBUSTNESS_SYNTHETIC_SMOKE',sources=end_hashes,steps=steps,sealed_stages=steps,
        frozen_validation=True,synthetic_recordings=len(rows),temporary_preflight_gate_used=True,
        independence_limits='Synthetic cache fixture shares old C3D writer/filter. Postseal masks, statistics and BA signals use separate arithmetic. Not physical truth.')
    dump(a.output/'run.json',proof)
    dump(a.smoke_output,proof)
    print('PASS_SYNTHETIC_PIPELINE',flush=True)


if __name__=='__main__':main()
