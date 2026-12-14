"""Fixed support-only readouts and paired gates for native-pixel information."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from layer_information import linear_ridge


def summarize(run):
    started=time.monotonic();meta=json.loads((run/'metadata.json').read_text());cfg=meta['config'];assert meta['stages']['full']['status']=='completed'
    rows=[json.loads(l) for l in (run/'full_tasks.jsonl').read_text().splitlines()];episodes=[];labels=np.repeat(np.arange(5),5);y=np.repeat(np.arange(5),15)
    for r in rows:
        with np.load(run/r['output']) as d:
            a,f,h,u=[d[k].astype(float) for k in ['adapted_native','frozen_native','frozen_real448','frozen_up448']]
            def cat(x,z):return np.concatenate([x,z],axis=1)/np.sqrt(2)
            scores={'joint':d['joint_logits'],'adapted_ridge':linear_ridge(a,labels),
                    'real_ridge':linear_ridge(h,labels),'up_ridge':linear_ridge(u,labels),
                    'real_concat':linear_ridge(cat(a,h),labels),'up_concat':linear_ridge(cat(a,u),labels),
                    'native_concat':linear_ridge(cat(a,f),labels),'duplicate':linear_ridge(cat(a,a),labels)}
        np.testing.assert_allclose(scores['duplicate'],scores['adapted_ridge'],atol=1e-10,rtol=0)
        np.testing.assert_array_equal(scores['duplicate'].argmax(1),scores['adapted_ridge'].argmax(1))
        metrics={k:{'query_accuracy':float(100*np.mean(v[25:].argmax(1)==y)),
                    'support_accuracy':float(100*np.mean(v[:25].argmax(1)==labels)),
                    'query_predictions':v[25:].argmax(1).tolist()} for k,v in scores.items()}
        np.savez_compressed(run/(r['task_id']+'_readouts.npz'),**scores)
        episodes.append({'task_id':r['task_id'],'dataset':r['dataset'],'methods':metrics})
    assert len(episodes)==8
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(episodes) if e['dataset']==d]);assert len(ids)==2
        groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    def stat(v):
        x=np.array(v,float);return {d:{'mean':round(float(x[ids].mean()),12),'paired95':np.round(np.quantile(x[draws[d]].mean(1),[.025,.975]),12).tolist()} for d,ids in groups.items()}
    stats={k:stat([e['methods'][k]['query_accuracy'] for e in episodes]) for k in episodes[0]['methods']}
    comparisons={}
    for a,b in [('real_concat','joint'),('real_concat','adapted_ridge'),('real_concat','up_concat'),('real_ridge','up_ridge'),('real_concat','native_concat')]:
        comparisons[a+'_minus_'+b]=stat([e['methods'][a]['query_accuracy']-e['methods'][b]['query_accuracy'] for e in episodes])
    gates={}
    for ref,threshold in [('joint',1),('adapted_ridge',1),('up_concat',.5)]:
        m=comparisons['real_concat_minus_'+ref]['macro'];gates['beats_'+ref]=m['mean']>=threshold and m['paired95'][0]>0
    c=comparisons['real_concat_minus_joint']
    gates['at_least2positive_domains']=sum(c[d]['mean']>0 for d in cfg['datasets'])>=2
    gates['no_domain_below_minus1']=min(c[d]['mean'] for d in cfg['datasets'])>=-1
    result={'status':'summarized','config':cfg,'run':str(run),'episodes':episodes,'statistics':stats,'comparisons':comparisons,
            'gate_components':{k:bool(v) for k,v in gates.items()},'continue_gate_met':bool(all(gates.values())),
            'CPU_summary_seconds':time.monotonic()-started,'query_label_tuning':False,'new_fits':0}
    (run/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    table=['| 数据集 | '+' | '.join(stats)+' |','|---|'+'---:|'*len(stats)]
    for d in [*cfg['datasets'],'macro']:table.append('| '+d+' | '+' | '.join(f"{stats[k][d]['mean']:.2f}" for k in stats)+' |')
    (run/'table.md').write_text('\n'.join(table)+'\n')
    print(json.dumps({'gate':result['continue_gate_met'],'gate_components':gates,'macro':{k:v['macro'] for k,v in stats.items()},'comparisons':comparisons},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();summarize(a.run.resolve())
