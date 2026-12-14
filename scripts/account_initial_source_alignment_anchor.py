"""Add the archived untrained source anchor to the same loss decomposition."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,o):
    with Path(p).open('x') as f:json.dump(o,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60sCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,60)
    previous=ROOT/'experiments/results/realized_source_target_alignment_20261026.json';a=json.loads(previous.read_text())
    parent=ROOT/'experiments/runs/20261025T040249_017306Z_source_independent_support_control'
    pr=ROOT/'experiments/runs/20261025T054134_079082Z_source_non_target_identity_control'
    inputs={str(p):sha(p) for p in [previous,parent/'seen_comparison_scores.npz',pr/'non_target_assignments.npz']}
    for p in [parent/'seen_comparison_scores.npz',pr/'non_target_assignments.npz']:assert inputs[str(p)]==a['input_hashes'][str(p)]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_initial_source_alignment_anchor');run.mkdir();shutil.copy2(__file__,run/'source.py')
    write(run/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),script_sha256=sha(__file__),input_hashes=inputs,
        scope='One pretraining-free cached baseline bank,all same12800source-Aallocations. Determine whether current source alignment is newly gained or retained relative to the originalsourceanchor. Not a target-domainjointbaseline.',
        outputs='Same original/permuted/mean KL and alignment decomposition as the completedX/P/Naccounting;report all differences,no new fit,threshold,CIorcheckpointselection.',
        budget=dict(CPU_seconds=60,host_RSS_MiB=128,GPU_seconds=0),posthoc=True,goal_complete=False))
    with np.load(pr/'non_target_assignments.npz') as z:
        frames=z['frames'];pos=2*np.arange(512)+(frames.reshape(512,2)!=0).argmin(1)
        d=z['original_directions'][pos].reshape(-1,5).astype(float);idx=z['coordinate_indices'][pos].reshape(-1,5)
    z=4*d;z-=z.max(1,keepdims=True);q=np.exp(z);q/=q.sum(1,keepdims=True);qp=np.take_along_axis(q,idx,1)
    y=np.tile(np.repeat(np.arange(5),5),512);r=np.arange(12800);bar=np.repeat(((1-q[r,y])/4)[:,None],5,axis=1);bar[r,y]=q[r,y]
    with np.load(parent/'seen_comparison_scores.npz') as cache:score=cache['baseline'].reshape(-1,5)
    assert score.shape==(12800,5);s=8*score;s-=s.max(1,keepdims=True);lp=s-np.log(np.exp(s).sum(1,keepdims=True))
    hq=-(q*np.log(q)).sum(1);hb=-(bar*np.log(bar)).sum(1);gap=hb-hq
    ku=(bar*(np.log(bar)-lp)).sum(1);kr=(q*(np.log(q)-lp)).sum(1);kp=(qp*(np.log(qp)-lp)).sum(1)
    ar=((q-bar)*lp).sum(1);ap=((qp-bar)*lp).sum(1)
    error=max(float(abs(kr-ku-gap+ar).max()),float(abs(kp-ku-gap+ap).max()));assert error<1e-12
    scalar=math.fsum(math.fsum((float(q[i,j])-float(bar[i,j]))*float(lp[i,j]) for j in range(5)) for i in range(12800))/12800
    assert abs(scalar-float(ar.mean()))<1e-12
    anchor=dict(shared_mean_target_KL=float(ku.mean()),original_KL=float(kr.mean()),permuted_KL=float(kp.mean()),
        original_alignment=float(ar.mean()),permuted_alignment=float(ap.mean()),raw8_CE=float(-lp[r,y].mean()),source_correct=int((score.argmax(1)==y).sum()))
    differences={n:{k:float(v[k]-anchor[k]) for k in anchor} for n,v in a['summary'].items()}
    peak=int(next(t for t in Path('/proc/self/status').read_text().splitlines() if t.startswith('VmHWM:')).split()[1])/1024
    elapsed=time.monotonic()-start;assert elapsed<=60 and peak<=128 and 'torch' not in sys.modules
    out=dict(status='completed_scalar_replayed_initial_source_anchor',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        input_hashes=inputs,script_sha256=sha(__file__),anchor=anchor,source_program_minus_anchor=differences,
        max_loss_identity_error=error,CPU_wall_seconds=elapsed,peak_host_RSS_MiB=peak,
        scope='ArchivedoriginalCLIPsourcevisualreadout;not jointtargetCoOp+LoRA andnot an independently sampled validation set. These are fixed mean component differences,not a causal mediation fraction.',
        posthoc=True,new_neural_fits=0,new_model_forwards=0,new_readouts=0,GPU_seconds=0,
        independent_confirmation=False,new_method_claim=False,causal_mechanism_identified=False,goal_complete=False)
    write(run/'accounting.json',out);write(ROOT/'experiments/results/initial_source_alignment_anchor_20261026.json',out)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(out,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
