"""Run unchanged computations under an explicitly recorded allocator setting."""
import argparse
import os
from pathlib import Path
import run_response_target_intervention as original


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--stage',choices=['smoke','replay_zero','replay_common','full','analyze'],required=True);a=p.parse_args();run=a.run.resolve()
    m=original.read(run/'metadata.json')
    environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','PYTORCH_CUDA_ALLOC_CONF','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']}
    if a.stage!='analyze':assert environment['PYTORCH_CUDA_ALLOC_CONF']==m['config']['runtime_allocator_config']
    else:assert environment['CUDA_VISIBLE_DEVICES']==''
    path=run/(a.stage+'_environment.json');assert not path.exists();original.write(path,environment)
    if a.stage=='analyze':original.analyze(run)
    else:original.execute(run,a.stage)
