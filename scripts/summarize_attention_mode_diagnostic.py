"""Classify the preregistered attention-mode gate without selecting a new setting."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from run_attention_mode_diagnostic import read,write,rows


def metrics(logits, labels):
    values=logits.astype(np.float64)
    lse=np.log(np.exp(values-values.max(1,keepdims=True)).sum(1))+values.max(1)
    return dict(accuracy_pp=float(100*np.mean(values.argmax(1)==labels)),NLL=float(np.mean(lse-values[np.arange(len(labels)),labels])))


def paired_ci(values):
    a=np.asarray(values,dtype=np.float64).reshape(4,2)
    rng=np.random.default_rng(2090);index=rng.integers(0,2,size=(4000,4,2))
    b=a[np.arange(4)[None,:,None],index].mean((1,2))
    return np.quantile(b,[.025,.975]).tolist()


def summarize(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['stages']['full']['status']=='completed'
    tasks=read(run/'tasks.json');lookup={r['task_id']:r for r in rows(run/'full_conditions.jsonl')};per=[]
    for t in tasks:
        with np.load(run/lookup[t['task_id']]['output']) as z:
            record=dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],conditions={})
            for kind in cfg['models']:
                for cond in cfg['conditions']:
                    key=f'{kind}_{cond}';logits=z[key+'_logits']
                    result=dict(support=metrics(logits[:25],np.repeat(np.arange(5),5)),query=metrics(logits[25:],np.repeat(np.arange(5),15)))
                    result['query_prediction_change_fraction']=float(np.mean(logits[25:].argmax(1)!=z[f'{kind}_native_logits'][25:].argmax(1)))
                    result['CLS_row_changed_fraction']=float(np.mean(z[key+'_scales'][:,0]!=1))
                    record['conditions'][key]=result
            per.append(record)
    by_dataset={}
    for d in cfg['datasets']:
        subset=[r for r in per if r['dataset']==d]
        by_dataset[d]={key:float(np.mean([r['conditions'][key]['query']['accuracy_pp'] for r in subset])) for key in per[0]['conditions']}
    macro={key:float(np.mean([v[key] for v in by_dataset.values()])) for key in per[0]['conditions']}
    comparisons={}
    ordered=[next(r for r in per if r['dataset']==d and r['episode_id']==eid) for d in cfg['datasets'] for eid in cfg['episode_ids']]
    for cond in cfg['conditions']:
        if cond=='high':continue
        key='trained_'+cond;delta=[r['conditions']['trained_high']['query']['accuracy_pp']-r['conditions'][key]['query']['accuracy_pp'] for r in ordered]
        comparisons[key]=dict(delta_pp=float(np.mean(delta)),paired_95_pp=paired_ci(delta),per_episode_pp=delta)
    domain_delta=[v['trained_high']-v['trained_native'] for v in by_dataset.values()]
    gates=dict(primary_gain=comparisons['trained_native']['delta_pp']>=1.,positive_paired_native=comparisons['trained_native']['paired_95_pp'][0]>0,
               controls_gain=all(comparisons['trained_'+c]['delta_pp']>=.5 and comparisons['trained_'+c]['paired_95_pp'][0]>0 for c in ('low','random','uniform')),
               three_positive_domains=sum(v>0 for v in domain_delta)>=3,no_domain_loss_over_one_pp=min(domain_delta)>=-1.)
    nll={kind:{cond:{split:float(np.mean([r['conditions'][f'{kind}_{cond}'][split]['NLL'] for r in per])) for split in ('support','query')} for cond in cfg['conditions']} for kind in cfg['models']}
    result=dict(status='fixed_gate_evaluated_pending_independent_audit',run=str(run),config=cfg,per_episode=per,by_dataset=by_dataset,macro_accuracy_pp=macro,NLL=nll,
                comparisons=comparisons,gates=gates,continue_gate_met=all(gates.values()),
                GPU_seconds_including_smoke=m['prior_GPU_seconds']+sum(s['elapsed_seconds'] for s in m['stages'].values()),CPU_summary_seconds=time.monotonic()-start,
                limits=cfg['limits'],new_fits=0)
    write(run/'summary.json',result);print(json.dumps(dict(macro=macro,gates=gates,continue_gate_met=result['continue_gate_met'],NLL=nll)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();summarize(a.run.resolve())
