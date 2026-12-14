"""One serialized pipeline with actual process exit status; no automatic restart or extension."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone
import json
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def pipeline(run):
    cfg=read(run/'metadata.json')['config'];record=dict(status='running',started_UTC=datetime.now(timezone.utc).isoformat(),phases=[])
    write(run/'pipeline.json',record)
    phases=[('smoke','scripts/run_response_native_anchor.py',['--stage','smoke'],True),
            ('replay','scripts/run_response_native_anchor.py',['--stage','replay'],True),
            ('full','scripts/run_response_native_anchor.py',['--stage','full'],True),
            ('analysis','scripts/run_response_native_anchor.py',['--analyze'],False),
            ('audit','scripts/audit_response_native_anchor.py',[],False),
            ('curation','scripts/curate_response_native_anchor.py',[],False)]
    for name,script,args,gpu in phases:
        env=dict(os.environ);env.update(CUDA_VISIBLE_DEVICES=str(cfg['budget']['physical_GPU']) if gpu else '',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
        env['PYTORCH_CUDA_ALLOC_CONF']=cfg['runtime_allocator_config'];command=[sys.executable,script,'--run',str(run),*args]
        m=read(run/'metadata.json');left=cfg['budget']['GPU_total_seconds_including_all_attempts']-sum(v.get('elapsed_seconds',0) for v in m['stages'].values())
        cap=max(1,left) if gpu else cfg['budget']['CPU_analysis_seconds' if name=='analysis' else 'CPU_audit_seconds']
        phase=dict(name=name,status='running',command=command,timeout_seconds=cap,started_UTC=datetime.now(timezone.utc).isoformat());record['phases'].append(phase);write(run/'pipeline.json',record)
        print(dict(phase=name,status='started'),flush=True);start=time.monotonic()
        try:
            with (run/('pipeline_'+name+'.log')).open('x') as log:
                result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=cap)
            phase.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,wall_seconds=time.monotonic()-start)
        except BaseException as e:
            phase.update(status='failed',error_type=type(e).__name__,error=str(e),wall_seconds=time.monotonic()-start)
        write(run/'pipeline.json',record)
        print(dict(phase=name,status=phase['status'],exit_code=phase.get('exit_code')),flush=True)
        if phase['status']!='completed':
            record.update(status='failed',completed_UTC=datetime.now(timezone.utc).isoformat());write(run/'pipeline.json',record);raise SystemExit(1)
    record.update(status='completed',completed_UTC=datetime.now(timezone.utc).isoformat());write(run/'pipeline.json',record);print(dict(status='completed'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();pipeline(a.run.resolve())
