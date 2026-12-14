"""Evaluate one fixed tangent-information probe on all80same episodes."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
from run_tangent_information_diagnostic import read,write,rows
from tangent_information import kernels
from layer_information import centered_kernel_ridge,rbf_ridge,linear_ridge


def bootstrap(x,datasets):
    rng=np.random.default_rng(2090);indices=[]
    for d in datasets:
        ids=np.arange(d*20,(d+1)*20);indices.append(rng.choice(ids,(4000,20)))
    return np.quantile(np.asarray(x)[np.concatenate(indices,axis=1)].mean(1),[.025,.975]).tolist()


def summarize(run):
    begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['stages']['full']['status']=='completed'
    tasks=read(run/'tasks.json');lookup={r['task_id']:r for r in rows(run/'full_tasks.jsonl')};ys=np.repeat(np.arange(5),5);yq=np.repeat(np.arange(5),15);results=[]
    scoresdir=run/'scores';scoresdir.mkdir(exist_ok=False)
    ordered=[next(t for t in tasks if t['dataset']==d and t['episode_id']==eid) for d in cfg['datasets'] for eid in cfg['episode_ids']]
    for t in ordered:
        row=lookup[t['task_id']]
        with np.load(run/row['output']) as z,np.load(t['cached']['output']) as old:
            kk=kernels(z['F'],z['a'],z['delta'],z['logits'],cfg['random_head_seeds']);scores={k:centered_kernel_ridge(v,ys,1.) for k,v in kk.items()}
            scores['native']=z['logits'];scores['frozen']=linear_ridge(old['frozen_F'],ys,1.);scores['RBF']=rbf_ridge(z['F'],ys,1.)[0]
            scores['random_mean']=np.mean([scores['random_'+str(s)] for s in cfg['random_head_seeds']],axis=0)
            for name,v in scores.items():assert v.shape==(100,5) and np.isfinite(v).all()
            accuracy={k:float(100*np.mean(v[25:].argmax(1)==yq)) for k,v in scores.items()}
            p=scoresdir/(t['task_id']+'.npz');np.savez_compressed(p,**scores)
            results.append(dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],accuracy_pp=accuracy,scores=str(p.relative_to(run))))
    macro={k:float(np.mean([r['accuracy_pp'][k] for r in results])) for k in results[0]['accuracy_pp']}
    by_dataset={d:{k:float(np.mean([r['accuracy_pp'][k] for r in results if r['dataset']==d])) for k in macro} for d in cfg['datasets']}
    references=['native','F','content','sensitivity','crosshead','random_mean','proxy','entropy','RBF'];comparisons={}
    for ref in references:
        delta=[r['accuracy_pp']['tangent']-r['accuracy_pp'][ref] for r in results]
        comparisons[ref]=dict(delta_pp=float(np.mean(delta)),paired_95_pp=bootstrap(delta,range(4)),per_episode_pp=delta)
    gates={ref:comp['delta_pp']>=(1. if ref in ('native','F') else .5) and comp['paired_95_pp'][0]>0 for ref,comp in comparisons.items()}
    domain_delta=[r['tangent']-r['native'] for r in by_dataset.values()]
    gates['positive_domains']=sum(d>0 for d in domain_delta)>=2;gates['no_domain_loss_over_one_pp']=min(domain_delta)>=-1.
    s=dict(status='fixed_gate_evaluated_pending_independent_audit',run=str(run),config=cfg,per_episode=results,macro_accuracy_pp=macro,by_dataset=by_dataset,comparisons=comparisons,gates=gates,continue_gate_met=all(gates.values()),
           GPU_seconds_including_smoke=sum(s['elapsed_seconds'] for s in m['stages'].values()),CPU_summary_seconds=time.monotonic()-begin,new_fits=0,query_label_tuning=False,target_unlabeled_adaptation=False)
    write(run/'summary.json',s);print(json.dumps({k:s[k] for k in ['macro_accuracy_pp','gates','continue_gate_met','CPU_summary_seconds']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();summarize(a.run.resolve())
