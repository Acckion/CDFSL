"""Independent per-query reconstruction of shared-reference classifier and controls."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def prob(row):
    v=[float(np.exp(float(x-max(row)))) for x in row];return np.array(v)/sum(v)


def audit(run):
    start=time.monotonic();r=read(run/'results.json');meta=read(run/'metadata.json');cfg=r['config']
    for p,h in meta['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    assert sha(ROOT/cfg['development_result'])==meta['development_result_sha256']
    assert sha(ROOT/cfg['mechanism_replication_result'])==meta['mechanism_replication_result_sha256']
    source=ROOT/cfg['frozen_feature_source'];assert sha(source/'metadata.json')==meta['source_metadata_sha256']
    sm=read(source/'metadata.json')
    for p,h in sm['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    for p in sm['sources'].values():
        folder=ROOT/'datasets'/p['disk'];assert sha(folder/'novel.json')==p['index_sha256']
        assert sha(folder/'episodes_5shot_seed0.json')==p['manifest_sha256']
    old=read(ROOT/cfg['development_result']);oldrun=Path(old['run']);tasks={t['task_id']:t for t in read(oldrun/'tasks.json')}
    cached={x['task_id']:x for x in [json.loads(l) for l in (source/'full_conditions.jsonl').read_text().splitlines()]}
    oldepisodes={e['task_id']:e for e in old['episodes']};truth=np.repeat(np.arange(5),15);metrics=[];maxerror=0.;ties=[]
    for e in r['episodes']:
        t=tasks[e['task_id']];row=cached[e['task_id']];assert sha(row['output'])==row['output_sha256']==e['source_frozen_features_sha256']
        p=oldrun/(e['task_id']+'_scores.npz');assert sha(p)==e['source_scores_sha256']==oldepisodes[e['task_id']]['scores_sha256']
        with np.load(row['output']) as f:z=f['frozen_F'].astype(float)
        with np.load(p) as f:sub,full=f['subset_logits'].astype(float),f['full_logits'].astype(float)
        kept=np.zeros((3,25),bool)
        for i,x in enumerate(t['fold_rows']):kept[i,x['training_support_indices']]=True
        path=run/(e['task_id']+'.npz');assert sha(path)==e['output_sha256'];correct={k:[] for k in e['accuracy']}
        with np.load(path) as stored:
            np.testing.assert_array_equal(kept,stored['retained'])
            for q,y in enumerate(truth):
                sp=np.array([prob(sub[m,q]) for m in range(3)]).mean(0);fp=np.array([prob(full[m,q]) for m in range(3)]).mean(0)
                a,b=sorted(range(5),key=lambda c:(-sp[c],c))[:2];af,bf=sorted(range(5),key=lambda c:(-fp[c],c))[:2]
                np.testing.assert_array_equal([a,b],stored['pair'][q])
                sim=z[25+q]@z[:25].T;sim=sim.reshape(5,5);near=sim.argmax(1);far=sim.argmin(1);best=sim.max(1)
                np.testing.assert_array_equal(near,stored['nearest_ordinal'][q]);np.testing.assert_array_equal(far,stored['farthest_ordinal'][q])
                pa=np.array([prob(sub[m,q,[a,b]])[0] for m in range(3)])
                maxerror=max(maxerror,float(abs(pa-stored['pair_probability'][q]).max()));np.testing.assert_allclose(pa,stored['pair_probability'][q],atol=1e-12,rtol=0)
                ma=kept[:,a*5+near[a]];mb=kept[:,b*5+near[b]];common=ma&mb;k=int(sum(common));assert k>=1
                np.testing.assert_array_equal(common,stored['common_mask'][q]);assert k==stored['selected_count'][q]
                # The executed pair probabilities remain authoritative at numerical half ties.
                canonical=stored['pair_probability'][q]
                def decision(v):return a if v>=.5 else b
                primary=decision(canonical[common].mean())
                confidence=sorted(range(3),key=lambda j:(-abs(canonical[j]-.5),j))[:k]
                fmask=kept[:,a*5+far[a]]&kept[:,b*5+far[b]];assert sum(fmask)>=1
                ia=canonical[ma].mean();ib=(1-canonical[mb]).mean()
                preds={'primary':primary,'full_seed0':int(np.argmax(full[0,q])),
                       'full_seed_ensemble':int(fp.argmax()),'uniform_subsets':int(sp.argmax()),
                       'uniform_pair':decision(canonical.mean()),'confidence_count':decision(canonical[confidence].mean()),
                       'pair_nearest':a if best[a]>=best[b] else b,'full_seed_pair_nearest':af if best[af]>=best[bf] else bf,
                       'independent_references':a if ia>=ib else b,'farthest_references':decision(canonical[fmask].mean())}
                own=decision(pa[common].mean())
                if own!=primary:
                    assert abs(pa[common].mean()-.5)<1e-12;ties.append({'task_id':e['task_id'],'query':q,'reason':'alternative scalar softmax numerical half tie; original prediction retained'})
                for name,pred in preds.items():
                    assert pred==stored['prediction_'+name][q];correct[name].append(float(pred==y))
                options=[decision(canonical[list(c)].mean()) for c in combinations(range(3),k)]
                expected=sum(p==y for p in options)/len(options)
                assert abs(expected-stored['random_expected_correct'][q])<1e-12;correct['random_count_expected'].append(expected)
        acc={k:float(100*np.mean(v)) for k,v in correct.items()}
        for k,v in acc.items():assert abs(v-e['accuracy'][k])<1e-10
        metrics.append(acc)
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(r['episodes']) if e['dataset']==d]);groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    for ref,c in r['comparisons'].items():
        x=np.array([e['primary']-e[ref] for e in metrics])
        for d,ids in groups.items():
            assert abs(x[ids].mean()-c[d]['mean'])<1e-10
            np.testing.assert_allclose(np.quantile(x[draws[d]].mean(1),[.025,.975]),c[d]['paired95'],atol=1e-10,rtol=0)
    gates={}
    for ref in ['full_seed0','full_seed_ensemble',*cfg['strong_controls']]:
        v=r['comparisons'][ref]['macro'];gates['beats_'+ref]=v['mean']>=(1 if ref in ['full_seed0','full_seed_ensemble'] else .5) and v['paired95'][0]>0
    c=r['comparisons']['full_seed0'];gates['positive_domains']=sum(c[d]['mean']>0 for d in cfg['datasets'])>=2
    gates['worst_domain']=min(c[d]['mean'] for d in cfg['datasets'])>=-1
    assert gates==r['gate_components'] and all(gates.values())==r['continue_gate_met']
    seconds=time.monotonic()-start;assert seconds+r['CPU_seconds']<60
    out={'status':'passed','independent_scalar_pair_probability_max_error':maxerror,'selection_masks_counts_and_predictions_rebuilt':True,
         'random_selection_expectation_recomputed_exactly':True,'sources_statistics_and_gates_verified':True,
         'alternative_arithmetic_half_ties':ties,'CPU_audit_seconds':seconds,'command':[sys.executable,*sys.argv]}
    (run/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
