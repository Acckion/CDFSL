"""Independent feature-space SVD audit of branch scale diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def audit(run):
    started=time.monotonic();meta=read(run/'metadata.json');r=read(run/'results.json');cfg=meta['config']
    assert read(run/'smoke.json')['status']=='passed'
    assert sha(run/'tasks.json')==meta['tasks_sha256'] and sha(run/'full_conditions.jsonl')==meta['source_conditions_sha256']
    source=ROOT/cfg['source_run'];assert sha(source/'metadata.json')==meta['source_metadata_sha256']
    for name,h in meta['source_hashes'].items(): assert sha(ROOT/name)==sha(run/Path(name).name)==h
    for name,h in meta['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/name)==h
    for p in meta['source_provenance'].values():
        folder=ROOT/'datasets'/p['disk'];assert sha(folder/'novel.json')==p['index_sha256']
        assert sha(folder/'episodes_5shot_seed0.json')==p['manifest_sha256']
    rows=[json.loads(l) for l in (run/'full_conditions.jsonl').read_text().splitlines()]
    assert len(rows)==len(r['episodes'])==80
    labels=np.repeat(np.arange(5),5);qy=np.repeat(np.arange(5),15);y=np.eye(5)[labels];ym=y.mean(0)
    max_error=0.;recomputed=[]
    for i,(row,e) in enumerate(zip(rows,r['episodes'])):
        assert row['task_id']==e['task_id'] and sha(row['output'])==row['output_sha256']==e['source_output_sha256']
        p=run/'scores'/(e['task_id']+'.npz');assert sha(p)==e['scores_sha256']
        with np.load(row['output']) as f:
            a=f['adapted_F'].astype(float);b=np.concatenate([f[k].astype(float) for k in cfg['frozen_bank']],1)/np.sqrt(5)
            ff=f['frozen_F'].astype(float);native=f['native_logits']
        ca=a-a[:25].mean(0);cb=b-b[:25].mean(0);cf=ff-ff[:25].mean(0)
        va=np.square(ca[:25]).sum()/25;vb=np.square(cb[:25]).sum()/25;vf=np.square(cf[:25]).sum()/25
        np.testing.assert_allclose([va,vb,vf],[e['scale'][k] for k in ['adapted_variance','frozen_bank_variance','frozen_global_variance']],atol=1e-13,rtol=0)
        an=ca/np.sqrt(va);bn=cb/np.sqrt(vb)
        z={'primary':np.hstack([an,bn])/np.sqrt(2),
           'adapted_scaled':an,'frozen_scaled':bn,
           'fusion_global_scaled':np.hstack([ca,cb])/np.sqrt(va+vb),
           'secondary_global_only':np.hstack([an,cf/np.sqrt(vf)])/np.sqrt(2)}
        with np.load(p) as scores:
            for name,x in z.items():
                u,s,vt=np.linalg.svd(x[:25],full_matrices=False)
                beta=(vt.T*(s/(s*s+1)))@u.T@(y-ym)
                pred=x@beta+ym
                err=float(np.max(np.abs(pred-scores[name])));max_error=max(max_error,err);assert err<1e-10
            # Reconstruct every randomized evidence kernel independently from explicit features.
            for seed in cfg['negative_control_seeds']:
                rng=np.random.default_rng(np.random.SeedSequence([seed,i]));perm=np.arange(100);perm[:25]=rng.permutation(25)
                for kind,extra in [('shuffle',b[perm]),('noise',rng.standard_normal(b.shape))]:
                    extra=extra-extra[:25].mean(0);extra/=np.sqrt(np.square(extra[:25]).sum()/25)
                    k=(an@an[:25].T+extra@extra[:25].T)/2
                    pred=k@np.linalg.solve(k[:25]+np.eye(25),y-ym)+ym
                    np.testing.assert_allclose(pred,scores[f'{kind}_{seed}'],atol=1e-10,rtol=0)
            np.testing.assert_array_equal(scores['joint'],native)
            np.testing.assert_allclose(scores['duplicate'],scores['adapted_scaled'],atol=1e-12,rtol=0)
            metrics={name:float(100*np.mean(scores[name][25:].argmax(1)==qy)) for name in scores.files}
            for kind in ['shuffle','noise']:metrics[kind+'_mean']=float(np.mean([metrics[f'{kind}_{s}'] for s in cfg['negative_control_seeds']]))
            for name,val in metrics.items():assert abs(val-e['accuracy'][name])<1e-10
            recomputed.append(metrics)
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(r['episodes']) if e['dataset']==d]);assert len(ids)==20
        groups[d]=ids;draws[d]=rng.choice(ids,(4000,20),replace=True)
    groups['macro']=np.arange(80);draws['macro']=np.hstack(list(draws.values()))
    for ref,c in r['comparisons'].items():
        x=np.array([v['primary']-v[ref] for v in recomputed])
        for d,ids in groups.items():
            assert abs(x[ids].mean()-c[d]['mean'])<1e-10
            np.testing.assert_allclose(np.percentile(x[draws[d]].mean(1),[2.5,97.5]),c[d]['paired95'],atol=1e-10,rtol=0)
    gates={}
    for k in ['joint',*cfg['strong_controls']]:
        v=r['comparisons'][k]['macro'];gates['beats_'+k]=v['mean']>=(1 if k=='joint' else .5) and v['paired95'][0]>0
    c=r['comparisons']['joint'];gates['positive_domains']=sum(c[d]['mean']>0 for d in cfg['datasets'])>=2
    gates['worst_domain']=min(c[d]['mean'] for d in cfg['datasets'])>=-1
    assert gates==r['gate_components'] and all(gates.values())==r['continue_gate_met']
    duration=time.monotonic()-started
    assert duration+meta['CPU_prepare_seconds']+meta['CPU_execution_seconds']+r['CPU_summary_seconds']+read(run/'smoke.json')['CPU_seconds']<300
    result={'status':'passed','independent_primary_and_single_branch_SVD_max_error':max_error,
            'all_random_controls_recomputed':True,'all_classifications_bootstrap_and_gates_recomputed':True,
            'same_manifest_and_source_hashes_verified':True,'imported_baseline_preserved':True,
            'CPU_audit_seconds':duration,'GPU_seconds':0,'command':[sys.executable,*sys.argv]}
    (run/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
