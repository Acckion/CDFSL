"""Post-outcome allocation reference; frozen predictions, zero training."""
import argparse
from datetime import datetime,timezone
import itertools
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from response_component_utility import ROOT,read,write,sha,bound,check
CONFIG=ROOT/'experiments/configs/response_partition_reference.json'

def moments(values,labels,counts=None):
    N=len(values);ne=35 if N==75 else 2;nu=N-ne
    if counts is None:
        return np.zeros(values.shape[1]),N/(ne*nu)*values.var(0,ddof=1)
    expectation=np.zeros(values.shape[1]);variance=np.zeros_like(expectation)
    for label,k in enumerate(counts):
        v=values[labels==label];size=len(v)
        expectation+=k*v.mean(0)
        variance+=k*(1-k/size)*v.var(0,ddof=1)
    return N/(ne*nu)*expectation-values.sum(0)/nu,(N/(ne*nu))**2*variance

def smoke():
    v=np.array([[0,1],[1,-1],[-1,2],[2,-2],[0,0],[1,1]],dtype=float);y=np.repeat([0,1],3)
    for counts in [None,[1,1]]:
        options=list(itertools.combinations(range(6),2)) if counts is None else [(a,b) for a in range(3) for b in range(3,6)]
        actual=np.array([v[list(e)].mean(0)-np.delete(v,list(e),0).mean(0) for e in options])
        mean,var=moments(v,y,counts)
        np.testing.assert_allclose(actual.mean(0),mean,atol=1e-15,rtol=0)
        np.testing.assert_allclose(actual.var(0),var,atol=1e-15,rtol=0)
    return dict(exhaustive_tiny_population_uniform_and_class_conditioned_moments=True)

def prepare():
    start=time.monotonic();cfg=read(CONFIG);bound(cfg['budget']['CPU_prepare_seconds']);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    source=ROOT/cfg['source_run'];pm=read(source/'metadata.json');assert pm['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    s=read(source/'summary.json');splits=read(source/'splits.json');outs={x['task_id']:x for x in read(source/'outputs.json')}
    tasks=[x for x in read(source/'tasks.json') if x['task_id'] in splits];assert len(tasks)==16
    events=[];masks=[];parents=[source/f for f in ['metadata.json','audit.json','summary.json','splits.json','outputs.json','tasks.json']]
    for task in tasks:
        tid=task['task_id'];item=outs[tid];p=source/item['path'];assert sha(p)==item['sha256'];parents.append(p)
        with np.load(p) as z:c={k:(z[k].argmax(-1)==np.arange(75)//15).astype(np.int16) for k in ['native','full','retained','change']}
        # Integer event totals overfivefunctions; actualper-imageeffect is20*events percentagepoints.
        events.append(np.stack([(c[a]-c[b]).sum(0) for a,b in [('full','retained'),('change','native'),('full','native')]],axis=1))
        mask=np.zeros(75,dtype=bool);mask[np.array(splits[tid]['E'])-25]=True;assert mask.sum()==35;masks.append(mask)
    ev=np.array(events,dtype=np.int16);mask=np.array(masks);assert ev.shape==(16,75,3)
    sm=smoke();run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_partition_reference');run.mkdir()
    np.savez_compressed(run/'inputs.npz',events=ev,observed_E=mask);write(run/'tasks.json',tasks)
    sources=['scripts/response_partition_reference.py','scripts/response_component_utility.py',str(CONFIG.relative_to(ROOT)),
             'docs/literature/response_partition_scope_20261022.json','AGENTS.md','docs/EXPERIMENT_RULES.md']
    for f in sources:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    (run/'git-status.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    m=dict(status='post_outcome_registered_before_reference_draws',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
           source_hashes={f:sha(ROOT/f) for f in sources},parent_hashes={str(p):sha(p) for p in parents},
           artifacts={f:sha(run/f) for f in ['inputs.npz','tasks.json','git-status.txt','git.diff']},smoke=sm,
           prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,GPU_seconds=0,new_fits=0)
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run.relative_to(ROOT),flush=True)

def packet(run):
    with np.load(run/'inputs.npz') as z:return z['events'],z['observed_E']

def simulate(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];bound(cfg['budget']['CPU_analysis_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and m['status']=='post_outcome_registered_before_reference_draws';check(run,m)
    events,observed=packet(run);T,N,K=events.shape;draws=cfg['statistics']['draws'];batch=cfg['statistics']['batch_size'];rng=np.random.default_rng(cfg['statistics']['seed'])
    y=np.arange(75)//15;refs={};mom={};samples={};observed_gap=np.array([20*(v[sel].mean(0)-v[~sel].mean(0)) for v,sel in zip(events,observed)])
    for kind in cfg['statistics']['references']:
        ref=np.empty((draws,T,K));first=np.empty((20,T,75),dtype=bool);means=[];variances=[]
        for t,(values,sel) in enumerate(zip(events,observed)):
            counts=np.bincount(y[sel],minlength=5) if kind=='fixed_observed_class_counts' else None
            mu,var=moments(values,y,counts);means.append(20*mu);variances.append(400*var)
            for begin in range(0,draws,batch):
                size=min(batch,draws-begin);assignment=np.zeros((size,N),dtype=bool)
                if counts is None:
                    ids=np.argpartition(rng.random((size,N)),34,axis=1)[:,:35]
                    np.put_along_axis(assignment,ids,True,axis=1)
                else:
                    for label,k in enumerate(counts):
                        if k:
                            ids=np.argpartition(rng.random((size,15)),int(k)-1,axis=1)[:,:k]+15*label
                            np.put_along_axis(assignment,ids,True,axis=1)
                assert np.all(assignment.sum(1)==35)
                if counts is not None:np.testing.assert_array_equal(assignment.reshape(size,5,15).sum(-1),np.broadcast_to(counts,(size,5)))
                esum=assignment.astype(float)@values
                ref[begin:begin+size,t]=20*(esum/35-(values.sum(0)-esum)/40)
                if begin==0:first[:,t]=assignment[:20]
        refs[kind]=ref;mom[kind]=(np.array(means),np.array(variances));samples[kind]=first
    def report(subset):
        obs=observed_gap[subset].mean(0);answer={}
        for kind,ref in refs.items():
            vals=ref[:,subset].mean(1);mu=mom[kind][0][subset].mean(0);var=mom[kind][1][subset].sum(0)/len(subset)**2
            answer[kind]={name:dict(observed_gap_pp=float(obs[i]),analytic_reference_mean_pp=float(mu[i]),analytic_reference_SD_pp=float(np.sqrt(var[i])),
              MC_mean_pp=float(vals[:,i].mean()),MC_SD_pp=float(vals[:,i].std()),central95_reference_range_pp=np.quantile(vals[:,i],[.025,.975]).tolist(),
              two_sided_tail_fraction_plus_one=float((1+np.sum(np.abs(vals[:,i]-mu[i])>=abs(obs[i]-mu[i])-1e-12))/(len(vals)+1))) for i,name in enumerate(cfg['contrasts'])}
        return answer
    tasks=read(run/'tasks.json');result=dict(status='completed_pending_audit',timing=cfg['timing'],macro=report(np.arange(16)),
        by_dataset={d:report(np.array([i for i,t in enumerate(tasks) if t['dataset']==d])) for d in cfg['datasets']},
        per_episode=[dict(task_id=t['task_id'],dataset=t['dataset'],E_class_counts=np.bincount(y[observed[i]],minlength=5).tolist(),
          observed_gap_pp=dict(zip(cfg['contrasts'],observed_gap[i].tolist()))) for i,t in enumerate(tasks)],
        scope=cfg['limits'],new_method_claim=False,new_fits=0,GPU_seconds=0,student_refits_on_alternative_splits=0)
    np.savez_compressed(run/'reference_draws.npz',**refs);np.savez_compressed(run/'audit_first20_assignments.npz',**samples)
    write(run/'summary.json',result);m.update(status='completed_pending_audit',analysis_command=[sys.executable,*sys.argv],CPU_analysis_seconds=time.monotonic()-start,
        output_hashes={f:sha(run/f) for f in ['summary.json','reference_draws.npz','audit_first20_assignments.npz']},peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    assert m['peak_host_RSS_bytes']<cfg['budget']['host_memory_GiB']*2**30
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json_dumps(result['macro']),flush=True)

def json_dumps(x):
    import json
    return json.dumps(x,ensure_ascii=False)

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];bound(cfg['budget']['CPU_audit_seconds']);check(run,m)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and m['status']=='completed_pending_audit'
    for f,h in m['output_hashes'].items():assert sha(run/f)==h
    ev,ob=packet(run);y=np.arange(75)//15;err=0.;mean_SE=[];var_relative=[]
    with np.load(run/'reference_draws.npz') as refs,np.load(run/'audit_first20_assignments.npz') as masks:
        for kind in cfg['statistics']['references']:
            arr=refs[kind];sel=masks[kind];np.testing.assert_array_equal(sel.sum(-1),np.full((20,16),35))
            for t in range(16):
                for b in range(20):
                    selected=[j for j in range(75) if sel[b,t,j]];left=[j for j in range(75) if not sel[b,t,j]]
                    expected=np.array([20*(sum(int(ev[t,j,k]) for j in selected)/35-sum(int(ev[t,j,k]) for j in left)/40) for k in range(3)])
                    err=max(err,float(np.max(np.abs(expected-arr[b,t]))));np.testing.assert_allclose(expected,arr[b,t],atol=1e-12,rtol=0)
                counts=np.bincount(y[ob[t]],minlength=5) if kind=='fixed_observed_class_counts' else None
                mu,var=moments(ev[t],y,counts);mu*=20;var*=400
                if counts is not None:np.testing.assert_array_equal(sel[:,t].reshape(20,5,15).sum(-1),np.broadcast_to(counts,(20,5)))
                active=var>0
                mean_SE.extend((np.abs(arr[:,t].mean(0)[active]-mu[active])/np.sqrt(var[active]/len(arr))).tolist())
                var_relative.extend((np.abs(arr[:,t].var(0)[active]/var[active]-1)).tolist())
    assert max(mean_SE)<cfg['statistics']['moment_audit_mean_SE_tolerance']
    assert max(var_relative)<cfg['statistics']['moment_audit_relative_variance_tolerance']
    a=dict(status='passed',scalar_reconstructions=20*16*2*3,max_scalar_error=err,max_mean_error_in_MC_SE=max(mean_SE),max_relative_variance_error=max(var_relative),
        tiny_exhaustive_moment_checks=smoke(),CPU_seconds=time.monotonic()-start,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        command=[sys.executable,*sys.argv],GPU_seconds=0,new_fits=0,scope='Finite-population formulas andMonteCarlonumerics,not validity afteradaptive discovery or any neural training claim.')
    assert a['peak_host_RSS_bytes']<cfg['budget']['host_memory_GiB']*2**30
    write(run/'audit.json',a);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(a,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--audit',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    prepare() if a.prepare else (audit(a.run.resolve()) if a.audit else simulate(a.run.resolve()))
