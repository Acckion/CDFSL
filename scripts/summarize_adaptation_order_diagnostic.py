"""Evaluate the one fixed prefix-order candidate against matched update counts."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
from run_adaptation_order_diagnostic import read,write,rows
from layer_information import linear_ridge


def metric(values,labels):
    x=np.asarray(values,dtype=np.float64);mx=x.max(1);lse=np.log(np.exp(x-mx[:,None]).sum(1))+mx
    return dict(accuracy_pp=float(100*np.mean(x.argmax(1)==labels)),NLL=float(np.mean(lse-x[np.arange(len(labels)),labels])))


def bootstrap(a):
    a=np.asarray(a).reshape(4,2);rng=np.random.default_rng(2090);ix=rng.integers(0,2,size=(4000,4,2));sample=a[np.arange(4)[None,:,None],ix].mean((1,2));return np.quantile(sample,[.025,.975]).tolist()


def summarize(run):
    begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['stages']['full']['status']=='completed'
    tasks=read(run/'tasks.json');allrows=rows(run/'full_conditions.jsonl');report=[];ys=np.repeat(np.arange(5),5);yq=np.repeat(np.arange(5),15);predictions={}
    for t in tasks:
        rec=dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],conditions={})
        for cond in ['baseline',*cfg['conditions']]:
            if cond=='baseline':path=Path(t['cached']['output']);lkey,fkey='native_logits','adapted_F'
            else:path=run/next(r['output'] for r in allrows if r['task_id']==t['task_id'] and r['condition']==cond);lkey,fkey='logits','F'
            with np.load(path) as z:
                logits=z[lkey];f=z[fkey];ridge=linear_ridge(f,ys,1.)
                result=dict(support=metric(logits[:25],ys),query=metric(logits[25:],yq),ridge_support=metric(ridge[:25],ys),ridge_query=metric(ridge[25:],yq))
                rec['conditions'][cond]=result;predictions[t['task_id']+'_'+cond]=ridge
        report.append(rec)
    by_dataset={d:{c:float(np.mean([r['conditions'][c]['query']['accuracy_pp'] for r in report if r['dataset']==d])) for c in ['baseline',*cfg['conditions']]} for d in cfg['datasets']}
    macro={c:float(np.mean([r[c] for r in by_dataset.values()])) for c in ['baseline',*cfg['conditions']]}
    comparisons={};ordered=[next(r for r in report if r['dataset']==d and r['episode_id']==eid) for d in cfg['datasets'] for eid in cfg['episode_ids']]
    for c in ['baseline','tail','spread']:
        delta=[r['conditions']['prefix']['query']['accuracy_pp']-r['conditions'][c]['query']['accuracy_pp'] for r in ordered];comparisons[c]=dict(delta_pp=float(np.mean(delta)),paired_95_pp=bootstrap(delta),per_episode_pp=delta)
    gains=[r['prefix']-r['baseline'] for r in by_dataset.values()]
    gates=dict(baseline_gain=comparisons['baseline']['delta_pp']>=1. and comparisons['baseline']['paired_95_pp'][0]>0,
               matched_count_controls=all(comparisons[c]['delta_pp']>=.5 and comparisons[c]['paired_95_pp'][0]>0 for c in ['tail','spread']),
               two_positive_domains=sum(v>0 for v in gains)>=2,no_domain_loss_over_one_pp=min(gains)>=-1.)
    ridge_macro={c:float(np.mean([r['conditions'][c]['ridge_query']['accuracy_pp'] for r in report])) for c in ['baseline',*cfg['conditions']]}
    np.savez_compressed(run/'ridge_scores.npz',**predictions)
    result=dict(status='fixed_gate_evaluated_pending_independent_audit',run=str(run),config=cfg,per_episode=report,by_dataset=by_dataset,macro_accuracy_pp=macro,ridge_macro_accuracy_pp=ridge_macro,
                comparisons=comparisons,gates=gates,continue_gate_met=all(gates.values()),GPU_seconds_including_smoke=sum(s['elapsed_seconds'] for s in m['stages'].values()),
                CPU_summary_seconds=time.monotonic()-begin,query_label_tuning=False,target_unlabeled_adaptation=False)
    write(run/'summary.json',result);print(json.dumps({k:result[k] for k in ['macro_accuracy_pp','ridge_macro_accuracy_pp','comparisons','gates','continue_gate_met']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();summarize(a.run.resolve())
