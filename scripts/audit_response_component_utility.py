"""Reconstruct every cached prediction without production centering/decomposition helpers."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import signal
import sys
import time
import numpy as np
from response_component_utility import ROOT,read,write,sha,check,bound

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];bound(cfg['budget']['CPU_audit_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and m['status']=='completed_pending_audit';check(run,m)
    assert sha(run/'summary.json')==m['summary_sha256'] and sha(run/'outputs.json')==m['outputs_sha256']
    inputs={x['task_id']:x for x in read(run/'inputs.json')};result=read(run/'summary.json');outputs=read(run/'outputs.json')
    episodes={x['task_id']:x for x in result['episodes']};small={x['task_id']:x for x in result['same_student_episodes']};splits=read(run/'splits.json')
    maxerr=0.;events=0;identity=0
    for out in outputs:
        tid=out['task_id'];item=inputs[tid];assert sha(run/out['path'])==out['sha256']
        with np.load(item['native']) as z:n=z['native_logits'][25:].astype(float)
        with np.load(item['members']) as z:t,h,l=[z[k].astype(float) for k in ['original','fixed_high','fixed_low']]
        nc=n-n.sum(-1,keepdims=True)/5;nu=nc/np.sqrt(np.einsum('ij,ij->i',nc,nc))[:,None]
        d=np.sqrt(np.sum((t-t.sum(-1,keepdims=True)/5)**2,axis=-1))
        # Uncentered teacher components have identical pairwise margins and hence predictions.
        independent={'native':np.broadcast_to(nu[None],t.shape),
                     'full':nu[None]+t/d[...,None],
                     'retained':nu[None]+(h+l)/(2*d[...,None]),
                     'change':nu[None]+(2*t-h-l)/(2*d[...,None])}
        truth=np.arange(75)//15
        with np.load(run/out['path']) as z:
            for k,v in independent.items():
                expected=(v-v.mean(-1,keepdims=True))/2
                maxerr=max(maxerr,float(np.max(np.abs(expected-z[k]))));assert np.max(np.abs(expected-z[k]))<1e-12
                np.testing.assert_array_equal(v.argmax(-1),z[k].argmax(-1));events+=v.shape[0]*v.shape[1]
                for ep,ids in [(episodes[tid],np.arange(75))]+([(small[tid],np.array(splits[tid]['E'])-25)] if tid in small else []):
                    correct=v[:,ids].argmax(-1)==truth[ids]
                    assert abs(correct.mean()*100-ep['accuracy_pp'][k])<1e-12
                    assert int(correct.sum())==ep['counts'][k]['correct_fold_events']
        for ep in [episodes[tid]]+([small[tid]] if tid in small else []):
            c=ep['contrasts_pp'];assert abs(c['shapley_change']+c['shapley_retained']-c['full_minus_native'])<1e-12
            assert abs(c['interaction']-(c['full_minus_retained']-c['change_minus_native']))<1e-12;identity+=1
    a=dict(status='passed',actual_teacher_functions=5,tasks=64,overlapping_E35_tasks=16,predictions_reconstructed=events,
           scalar_margin_equivalent_max_error=maxerr,interaction_and_sum_identities=identity,
           historical_and_same_E_baselines_reproduced=True,command=[sys.executable,*sys.argv],CPU_seconds=time.monotonic()-start,
           peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=0,
           scope='Numerical cache/score/prediction audit,not semantic grounding,clinical counterfactual validity or independent replication.')
    assert a['peak_host_RSS_bytes']<cfg['budget']['host_memory_GiB']*2**30
    write(run/'audit.json',a);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'),completed_UTC=datetime.now(timezone.utc).isoformat())
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(a,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
