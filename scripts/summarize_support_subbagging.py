"""Recover summary after documenting cross-batch historical score differences.
Original runner, failed assertion, all thresholds and raw forward outputs are preserved.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from probe_support_subbagging import ROOT,read,write,rows,sha,prob

def summarize(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['stages']['full']['status']=='completed'
    seed=ROOT/cfg['seed_source'];fs=rows(run/'full_models.jsonl');episodes=[];truth=np.repeat(np.arange(5),15)
    for t in read(run/'tasks.json'):
        subset=[];full=[]
        for row in t['fold_rows']:
            r=next(x for x in fs if x['task_id']==t['task_id'] and x['fold']==row['fold']);assert sha(run/r['output'])==r['output_sha256']
            with np.load(run/r['output']) as f:subset.append(f['query_logits'].astype(float))
        for row in t['seed_rows']:
            assert sha(seed/row['logits'])==row['logits_sha256']
            with np.load(seed/row['logits']) as f:full.append(f['adapted'][75:].astype(float))
        subset=np.stack(subset);full=np.stack(full);assert subset.shape==full.shape==(3,75,5)
        native_root=ROOT/read(ROOT/cfg['fold_source']/'metadata.json')['config']['source_analysis']
        native_row=next(x for x in rows(native_root/'full_conditions.jsonl') if x['task_id']==t['task_id'])
        assert native_row['trained_adapters_sha256']==t['seed_rows'][0]['trained_adapters_sha256']
        with np.load(t['source_output']) as f:
            np.testing.assert_array_equal(full[0].argmax(1),f['native_logits'][25:].argmax(1))
        # Cross-cache logit equality is not claimed. Batch15 seed cache matches this probe;
        # batch10 historical native cache has identical trained tensor hashes and all predictions.
        sprob=prob(subset);fprob=prob(full)
        scores={'primary':sprob.mean(0),'full_seed0':fprob[0],'full_seed_ensemble':fprob.mean(0),
                'duplicate_subset':np.stack([sprob[0]]*3).mean(0),'secondary_mean_logits':subset.mean(0)}
        for i in range(3):scores[f'subset_member{i}']=sprob[i];scores[f'full_member{i}']=fprob[i]
        np.testing.assert_allclose(scores['duplicate_subset'],scores['subset_member0'],atol=1e-15,rtol=0)
        metric={k:float(100*np.mean(v.argmax(1)==truth)) for k,v in scores.items()}
        for kind in ['subset','full']:metric[kind+'_mean_member']=float(np.mean([metric[f'{kind}_member{i}'] for i in range(3)]))
        disagreement={kind:float(np.mean([np.mean(x[i].argmax(1)!=x[j].argmax(1)) for i,j in [(0,1),(0,2),(1,2)]])) for kind,x in [('subset',subset),('full',full)]}
        p=run/(t['task_id']+'_scores.npz');np.savez_compressed(p,**scores,subset_logits=subset,full_logits=full)
        episodes.append({'task_id':t['task_id'],'dataset':t['dataset'],'accuracy':metric,'disagreement':disagreement,'scores_sha256':sha(p)})
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(episodes) if e['dataset']==d]);assert len(ids)==2
        groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    def stat(x):
        x=np.asarray(x);return {d:{'mean':round(float(x[ids].mean()),12),'paired95':np.round(np.quantile(x[draws[d]].mean(1),[.025,.975]),12).tolist()} for d,ids in groups.items()}
    stats={k:stat([e['accuracy'][k] for e in episodes]) for k in episodes[0]['accuracy']}
    comp={ref:stat([e['accuracy']['primary']-e['accuracy'][ref] for e in episodes]) for ref in ['full_seed0','full_seed_ensemble','subset_mean_member']}
    gates={}
    for ref,threshold in [('full_seed0',1),('full_seed_ensemble',1),('subset_mean_member',.5)]:
        v=comp[ref]['macro'];gates['beats_'+ref]=v['mean']>=threshold and v['paired95'][0]>0
    gates['positive_domains']=sum(comp['full_seed0'][d]['mean']>0 for d in cfg['datasets'])>=2
    gates['worst_domain']=min(comp['full_seed0'][d]['mean'] for d in cfg['datasets'])>=-1
    result={'status':'summarized','run':str(run),'config':cfg,'episodes':episodes,'statistics':stats,'comparisons':comp,
            'gate_components':{k:bool(v) for k,v in gates.items()},'continue_gate_met':bool(all(gates.values())),
            'CPU_summary_seconds':time.monotonic()-started,'new_fits':0,'query_label_tuning':False}
    write(run/'results.json',result)
    names=['full_seed0','full_mean_member','full_seed_ensemble','subset_mean_member','primary','secondary_mean_logits']
    table=['| 数据集 | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
    for d in [*cfg['datasets'],'macro']:table.append('| '+d+' | '+' | '.join(f"{stats[k][d]['mean']:.2f}" for k in names)+' |')
    (run/'table.md').write_text('\n'.join(table)+'\n');print(json.dumps({'gate':result['continue_gate_met'],'components':gates,'comparisons':comp},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();summarize(a.run.resolve())
