"""Extend the archived source margin audit to common-label controls; no fits."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/shared_label_critical_comparisons.json'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def unit(z):
    z=z-z.mean(1,keepdims=True)
    n=np.linalg.norm(z,axis=1,keepdims=True)
    assert np.isfinite(z).all() and (n>1e-12).all()
    return z/n
def summarize(a,mask,total):
    count=int(mask.sum())
    if not count:return dict(count=0)
    out={k:float(v[mask].mean()) for k,v in a.items()
         if k not in ['correct','rival_excluded_still_wrong']}
    out.update(count=count,correct=int(a['correct'][mask].sum()),
        rival_excluded_still_wrong=int(a['rival_excluded_still_wrong'][mask].sum()),
        contribution_to_global_MSE_reduction=float(a['MSE_reduction'][mask].sum()/total))
    return out
def proc_memory():
    lines={k:v.strip() for k,v in (x.split(':',1) for x in Path('/proc/self/status').read_text().splitlines() if ':' in x)}
    return {k:int(lines[k].split()[0])*1024 for k in ['VmRSS','VmHWM']}

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_wall_seconds'])
    parent=ROOT/cfg['parent_run'];old_analysis=read(parent/'source_analysis.json')
    old_local=read(ROOT/cfg['previous_localization'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_shared_label_critical_comparisons');run.mkdir()
    inputs=[CONFIG,Path(__file__),parent/'source_scores.npz',parent/'source_analysis.json',
            ROOT/cfg['previous_localization'],ROOT/cfg['previous_fidelity'],ROOT/'docs/EXPERIMENT_RULES.md']
    pins={str(p):sha(p) for p in inputs}
    write(run/'registration.json',dict(status='registered_after_exposed_aggregate_before_commonlabel_pair_disaggregation',
        UTC=datetime.now(timezone.utc).isoformat(),config=cfg,input_hashes=pins,
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,initial_memory=proc_memory(),
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        new_GPU_seconds=0,new_fits=0,goal_complete=False))
    shutil.copy2(__file__,run/Path(__file__).name)
    truth=np.repeat(np.arange(5),5);idx=np.arange(25)
    arrays={sp:{m:{} for m in cfg['protocol']['methods']} for sp in cfg['protocol']['splits']}
    flags={sp:[] for sp in arrays};rows=[];maxerr=0.;scalarerr=0.;checks=0
    with np.load(parent/'source_scores.npz') as bank:
        for old in old_analysis['rows']:
            tid,sp=old['task_id'],old['split']
            z={m:unit(bank[tid+'__'+m]) for m in cfg['protocol']['methods']}
            b,t=z['baseline'],z['Qwen']
            flags[sp].append(np.stack([b.argmax(1)==truth,t.argmax(1)==truth],axis=1))
            comp=b.copy();comp[idx,truth]=-np.inf;rival=comp.argmax(1)
            axis=np.zeros_like(b);axis[idx,truth]=1/np.sqrt(2);axis[idx,rival]=-1/np.sqrt(2)
            bmse=np.mean((b-t)**2,axis=1);bt=b[idx,truth]-b[idx,rival];tt=t[idx,truth]-t[idx,rival]
            bp=(bt-tt)**2/10;counts={}
            for m,s in z.items():
                residual=s-t;loss=np.mean(residual**2,axis=1)
                margin=s[idx,truth]-s[idx,rival];dot=(residual*axis).sum(1)
                pair=(margin-tt)**2/10
                orth=np.mean((residual-dot[:,None]*axis)**2,axis=1)
                maxerr=max(maxerr,float(np.max(abs(pair+orth-loss))))
                assert np.max(abs(pair-dot**2/5))<1e-13
                other=s.copy();other[idx,truth]=-np.inf;worst=s[idx,truth]-other.max(1)
                good=s.argmax(1)==truth
                assert np.array_equal(good,worst>0)
                values=dict(MSE=loss,baseline_MSE=bmse,MSE_reduction=bmse-loss,
                    pair_MSE=pair,orthogonal_MSE=orth,pair_MSE_reduction=bp-pair,
                    orthogonal_MSE_reduction=(bmse-bp)-orth,
                    fixed_rival_margin=margin,fixed_rival_margin_change=margin-bt,
                    worst_margin=worst,correct=good,
                    rival_excluded_still_wrong=(margin>0)&~good)
                assert int(good.sum())==old['counts'][m]
                assert abs(loss.mean()-old['teacher_direction_MSE'][m])<1e-13
                counts[m]=int(good.sum());checks+=1
                for i in range(25):
                    y,r=int(truth[i]),int(rival[i]);scalar_pair=((float(s[i,y])-float(t[i,y]))-(float(s[i,r])-float(t[i,r])))**2/10
                    scalar_loss=sum((float(s[i,j])-float(t[i,j]))**2 for j in range(5))/5
                    scalarerr=max(scalarerr,abs(scalar_pair-pair[i]),abs(scalar_loss-loss[i]))
                    assert int(good[i])==int(float(s[i,y])>max(float(s[i,j]) for j in range(5) if j!=y))
                for k,v in values.items():arrays[sp][m].setdefault(k,[]).append(v)
            rows.append(dict(task_id=tid,split=sp,counts=counts))
    results={};data={};paired={}
    for sp in arrays:
        bt=np.concatenate(flags[sp]);n=len(bt)
        masks={'B'+str(b)+'_T'+str(t):(bt[:,0]==b)&(bt[:,1]==t) for b in [0,1] for t in [0,1]}
        data[sp]={m:{k:np.concatenate(v) for k,v in a.items()} for m,a in arrays[sp].items()}
        out={}
        for m,a in data[sp].items():
            cohorts={cell:dict(all=summarize(a,mask,n),current_correct=summarize(a,mask&a['correct'],n),
                current_wrong=summarize(a,mask&~a['correct'],n)) for cell,mask in masks.items()}
            out[m]=dict(global_summary=summarize(a,np.ones(n,bool),n),cohorts=cohorts)
        results[sp]=out
        paired[sp]={}
        for ref in ['baseline','labels','teacher','shared_label_shuffle']:
            new,old=data[sp]['shared_label_teacher'],data[sp][ref]
            cells={}
            for cell,mask in {'all':np.ones(n,bool),**masks}.items():
                wins=mask&new['correct']&~old['correct'];losses=mask&~new['correct']&old['correct']
                cells[cell]=dict(n=int(mask.sum()),wins=int(wins.sum()),losses=int(losses.sum()),
                    new_correct=int((mask&new['correct']).sum()),reference_correct=int((mask&old['correct']).sum()),
                    new_pair_positive=int((mask&(new['fixed_rival_margin']>0)).sum()),
                    reference_pair_positive=int((mask&(old['fixed_rival_margin']>0)).sum()),
                    new_passes_pair_still_wrong=int((mask&new['rival_excluded_still_wrong']).sum()),
                    reference_passes_pair_still_wrong=int((mask&old['rival_excluded_still_wrong']).sum()),
                    mean_changes={k:float((new[k]-old[k])[mask].mean()) if mask.any() else None for k in
                        ['MSE','pair_MSE','orthogonal_MSE','fixed_rival_margin','worst_margin']},
                    losses_still_behind_original_rival=int((losses&(new['fixed_rival_margin']<=0)).sum()),
                    losses_pass_original_rival_but_other_wins=int((losses&new['rival_excluded_still_wrong']).sum()))
                assert cells[cell]['wins']-cells[cell]['losses']==cells[cell]['new_correct']-cells[cell]['reference_correct']
            paired[sp][ref]=cells
    old_replays=0
    def compare(new,old):
        nonlocal old_replays
        if isinstance(old,dict):
            for k,v in old.items():compare(new[k],v)
        else:
            assert abs(float(new)-float(old))<1e-12,(new,old)
            old_replays+=1
    for sp in results:
        for m in old_local['results'][sp]:compare(results[sp][m],old_local['results'][sp][m])
    assert checks==1568 and scalarerr<1e-13 and maxerr<1e-13
    for p,h in pins.items():assert sha(Path(p))==h,p
    memory=proc_memory();assert memory['VmHWM']<=cfg['budget']['host_RSS_MiB']*1024**2
    np.savez_compressed(run/'per_row_metrics.npz',**{sp+'__'+m+'__'+k:v for sp,methods in data.items() for m,metrics in methods.items() for k,v in metrics.items()})
    result=dict(status='completed_commonlabel_extension_and_all_old_localization_replays',
        UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),results=results,paired=paired,rows=rows,
        archived_count_MSE_checks=checks,old_localization_scalar_values_replayed=old_replays,
        scalar_pair_loss_max_error=scalarerr,projection_identity_max_error=maxerr,
        input_hashes=pins,per_row_metrics_sha256=sha(run/'per_row_metrics.npz'),memory=memory,
        CPU_seconds=time.monotonic()-start,new_GPU_seconds=0,new_fits=0,new_model_forwards=0,
        independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'analysis.json',result)
    write(ROOT/'experiments/results/shared_label_critical_comparisons_20261024.json',{k:v for k,v in result.items() if k not in ['rows','input_hashes']})
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=result['status'],run=result['run'],CPU_seconds=result['CPU_seconds'],
        old_scalar_replays=old_replays,validation_pairs=paired['validation']),ensure_ascii=False))

if __name__=='__main__':main()
