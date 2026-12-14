"""Independent reconstruction of support isolation, posteriors, gates and intervals."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text())


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def rank(reference,values,exclude=False):
    s=np.sort(reference);lo=np.searchsorted(s,values,'left');hi=np.searchsorted(s,values,'right')
    return (lo+hi-(1 if exclude else 0))/(2*(len(reference)-(1 if exclude else 0)))


def margins(scores):
    v=np.partition(scores,-2,axis=1)[:,-2:]
    return np.max(v,axis=1)-np.min(v,axis=1)


def beta_win(c,h):
    n=c+h+1;term=2.**(-n);total=term
    for j in range(1,c+1):term*=((n-j+1)/j);total+=term
    return total


def predict(outcome,bins,different,qbins,qdiff,jp,bp):
    allow=[];counts=[]
    for b in [0,1,None]:
        ids=different if b is None else different&(bins==b)
        c=int(np.sum(outcome[ids]==1));h=int(np.sum(outcome[ids]==-1));u=int(np.sum(outcome[ids]==0))
        probability=beta_win(c,h);allow.append(probability>.8);counts.append((c,h,u,probability))
    decisions={'J':np.zeros(len(jp),bool),'B':qdiff,'Gate':qdiff&np.array(allow[:2])[qbins],
               'confidence_only':qdiff&(qbins==1),'episode_gate':qdiff&allow[2]}
    return {k:np.where(v,bp,jp) for k,v in decisions.items()},decisions,counts


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];r=read(run/'diagnostic_results.json')
    assert not m['failures'] and all(s['status']=='completed' for s in m['stages'].values())
    assert sum(s['elapsed_seconds'] for s in m['stages'].values())<=2400
    assert r['peak_GPU_reserved_GiB']<=5
    for source,h in m['source_hashes'].items():
        assert digest(ROOT/source)==h and digest(run/Path(source).name)==h
    for source,h in m['imported_source_sha256'].items():assert digest(ROOT/'clip_baseline'/source)==h
    for source,h in m['prior_source_hashes'].items():assert digest(Path(source))==h
    for f,key in [('tasks.json','tasks_sha256'),('images.json','images_sha256'),('stage_A_results.json','stage_A_sha256')]:assert digest(run/f)==m[key]
    a=read(run/'stage_A_results.json');qy=np.repeat(np.arange(5),15);sy=np.repeat(np.arange(5),5)
    assert len(a['records'])==80
    for e in a['records']:
        jp,bp=np.array(e['J_predictions']),np.array(e['B_predictions'])
        assert int(np.sum((jp!=qy)&(bp==qy)))==e['C']
        assert int(np.sum((jp==qy)&(bp!=qy)))==e['H']
    assert sum(e['C'] for e in a['records'])==434 and sum(e['H'] for e in a['records'])==648
    assert a['continue_gate_met']==(a['macro_oracle_headroom_pp']>=2 and sum(x['oracle_headroom_pp']>=2 for x in a['per_dataset'].values())>=2)
    tasks=read(run/'tasks.json');rows=[json.loads(s) for s in (run/'full_conditions.jsonl').read_text().splitlines()]
    entries=[json.loads(s) for s in (run/'per_episode_results.jsonl').read_text().splitlines()]
    assert len(tasks)==len(entries)==8 and len(rows)==40
    lookup={(v['task_id'],v['fold']):v for v in rows};perms=np.load(run/'permutation_results.npz')
    rng=np.random.default_rng(2071);accuracies={};gain_matrix=np.empty((1000,8));informative=0;maxerror=0
    for tid,(task,e) in enumerate(zip(tasks,entries)):
        assert task['task_id']==e['task_id'] and task['episode_id'] in [0,1]
        assert digest(run/task['cache'])==task['cache_sha256']
        with np.load(run/task['cache']) as z:cache={k:z[k].astype(float) for k in z.files}
        # Reconstruct B4 using averaged branch kernels, separately from concatenation.
        kernel=sum(cache[k]@cache[k].T for k in ['F','H','I','P8','P12'])/5
        joof=np.zeros((25,5));boof=np.zeros((25,5));covered=[]
        for fold in range(5):
            held=np.arange(fold,25,5);train=np.array([i for i in range(25) if i not in held]);covered.extend(held)
            row=lookup[task['task_id'],fold]
            assert row['training_support_indices']==train.tolist() and row['held_support_indices']==held.tolist()
            assert row['steps']==100 and row['actual_training_per_class']==4 and row['logit_scale']==4
            assert row['initial_adapters_sha256']==task['initial_adapters_sha256']
            assert row['fresh_model_and_optimizers'] and row['frozen_parameters_exact']
            assert not row['excluded_labels_passed_to_model'] and not row['query_images_passed_to_model']
            assert not row['options']['use_sdr'] and row['options']['n_shot']==5 and row['options']['encoder']=='both'
            assert digest(run/row['output'])==row['output_sha256'] and digest(run/row['adapters'])==row['adapters_sha256']
            with np.load(run/row['output']) as f:joof[held]=f['J4_held_scores']
            c=np.eye(20)-np.ones((20,20))/20;target=np.eye(5)[sy[train]]
            traink=kernel[np.ix_(train,train)];cross=kernel[np.ix_(held,train)]
            coefficients=np.linalg.solve(c@traink@c+np.eye(20),target-target.mean(0))
            boof[held]=(cross-traink.mean(0)[None,:])@c@coefficients+target.mean(0)
        np.testing.assert_array_equal(np.sort(covered),np.arange(25))
        np.testing.assert_array_equal(joof,e['J4_oof_scores']);np.testing.assert_allclose(boof,e['B4_oof_scores'],atol=1e-10)
        maxerror=max(maxerror,float(np.max(np.abs(boof-np.array(e['B4_oof_scores'])))))
        jm,bm=margins(joof),margins(boof)
        jq,bq=rank(jm,jm,True),rank(bm,bm,True);bins=(bq>jq).astype(int)
        jp,bp=joof.argmax(1),boof.argmax(1);different=jp!=bp;outcome=(bp==sy).astype(int)-(jp==sy).astype(int)
        qj,qb=cache['J5'][25:],cache['B5'][25:];qjp,qbp=qj.argmax(1),qb.argmax(1)
        qjq,qbq=rank(jm,margins(qj)),rank(bm,margins(qb));qbins=(qbq>qjq).astype(int);qdiff=qjp!=qbp
        pred,switches,counts=predict(outcome,bins,different,qbins,qdiff,qjp,qbp)
        np.testing.assert_array_equal(bins,e['support_audit']['bins']);np.testing.assert_array_equal(qbins,e['query_bins'])
        informative+=counts[2][0]+counts[2][1]
        for n,p in pred.items():
            actual=e['methods'][n];np.testing.assert_array_equal(p,actual['predictions'])
            assert abs(100*np.mean(p==qy)-actual['accuracy_pct'])<1e-10
            assert int(np.sum((p==qy)&(qjp!=qy)))==actual['corrected']
            assert int(np.sum((p!=qy)&(qjp==qy)))==actual['harmed']
            assert int(np.sum(switches[n]))==actual['switch_count']
            accuracies.setdefault(n,[]).append(actual['accuracy_pct'])
        for b,(c,h,u,p) in enumerate(counts):
            assert (c,h,u)==tuple(e['permissions'][b][k] for k in ['C','H','neutral'])
            assert abs(p-e['permissions'][b]['posterior_probability'])<1e-12
        for rep in range(1000):
            shuffled=outcome.copy();ids=np.flatnonzero(different);shuffled[ids]=rng.permutation(shuffled[ids])
            np.testing.assert_array_equal(shuffled,perms['outcomes'][rep,tid])
            check,_,_=predict(shuffled,bins,different,qbins,qdiff,qjp,qbp)
            p=check['Gate'];np.testing.assert_array_equal(p,perms['predictions'][rep,tid])
            gain_matrix[rep,tid]=100*(np.mean(p==qy)-np.mean(qjp==qy))
    np.testing.assert_allclose(gain_matrix,perms['gains'],atol=1e-10)
    draws=np.load(run/'bootstrap_indices.npz');rng=np.random.default_rng(2070);all_draws=[]
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(entries) if e['dataset']==d]);assert len(ids)==2
        generated=rng.choice(ids,(4000,2),replace=True);all_draws.append(generated);np.testing.assert_array_equal(generated,draws[d])
    np.testing.assert_array_equal(np.concatenate(all_draws,axis=1),draws['macro'])
    for group,groupstats in r['statistics'].items():
        ids=np.arange(8) if group=='macro' else np.array([i for i,e in enumerate(entries) if e['dataset']==group])
        for name,stat in groupstats.items():
            x=np.array(accuracies[name]);assert abs(x[ids].mean()-stat['mean'])<1e-10
            np.testing.assert_allclose(np.quantile(x[draws[group]].mean(1),[.025,.975]),stat['bootstrap_95'],atol=1e-10)
    for key,groups in r['comparisons_pp'].items():
        other=key.removeprefix('Gate_minus_');x=np.array(accuracies['Gate'])-np.array(accuracies[other])
        for group,stat in groups.items():
            ids=np.arange(8) if group=='macro' else np.array([i for i,e in enumerate(entries) if e['dataset']==group])
            assert abs(x[ids].mean()-stat['mean'])<1e-10
            np.testing.assert_allclose(np.quantile(x[draws[group]].mean(1),[.025,.975]),stat['bootstrap_95'],atol=1e-10)
    gain=r['comparisons_pp']['Gate_minus_J']['macro'];permutation95=float(np.quantile(gain_matrix.mean(1),.95))
    assert informative==r['informative_support_audits']
    components={'informative_support_audits':informative>=20,'gain_vs_J':gain['mean']>0 and gain['bootstrap_95'][0]>0,
                'beats_permutation_95':gain['mean']>permutation95}
    for name in ['confidence_only','episode_gate']:
        s=r['comparisons_pp']['Gate_minus_'+name]['macro'];components['beats_'+name]=s['mean']>=.5 and s['bootstrap_95'][0]>0
    assert components==r['mechanism_gate_components'] and all(components.values())==r['mechanism_gate_met']
    method=bool(all(components.values()) and gain['mean']>=2 and sum(r['comparisons_pp']['Gate_minus_J'][d]['mean']>0 for d in cfg['datasets'])>=2 and all(r['comparisons_pp']['Gate_minus_J'][d]['mean']>=-1 for d in cfg['datasets']))
    assert method==r['method_gate_met']
    elapsed=time.monotonic()-start;total=elapsed+r['CPU_prepare_seconds']+r['CPU_summary_seconds'];assert total<=600
    out={'status':'passed','independent_score_and_gate_reconstruction':True,'support_isolation_all40folds':True,
         'all_hashes_and_episode_assignments':True,'all1000_permutations_reproduced':True,
         'paired_bootstraps_and_gates_recomputed':True,'max_frozen_score_error':maxerror,
         'elapsed_seconds':elapsed,'total_CPU_seconds':total,'GPU_budget_seconds':sum(s['elapsed_seconds'] for s in m['stages'].values())}
    write=run/'audit.json';write.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);audit(p.parse_args().run.resolve())
