"""Rebuild DINO/CLIP comparisons with independent support SVD regression."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def audit(run):
    started=time.monotonic();meta=read(run/'metadata.json');result=read(run/'results.json');tasks=read(run/'tasks.json')
    rows=[json.loads(l) for l in (run/'full_tasks.jsonl').read_text().splitlines()]
    assert len(tasks)==len(rows)==len(result['episodes'])==8
    for p,h in meta['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    assert sha(ROOT/meta['config']['weights'])==meta['config']['weights_sha256']
    for p,h in meta['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    labels=np.repeat(np.arange(5),5);query_y=np.repeat(np.arange(5),15);target=np.eye(5)[labels];ym=target.mean(0);maxerror=0.
    for task,row,e in zip(tasks,rows,result['episodes']):
        assert task['task_id']==row['task_id']==e['task_id'] and row['frozen'] and not row['query_labels_passed_to_encoder']
        assert sha(run/row['output'])==row['output_sha256'] and sha(task['cached']['output'])==task['cached']['output_sha256']
        prov=meta['source_provenance'][task['dataset']];folder=ROOT/'datasets'/prov['disk']
        assert sha(folder/'novel.json')==prov['index_sha256'] and sha(folder/'episodes_5shot_seed0.json')==prov['manifest_sha256']
        with np.load(run/row['output']) as f:d,avg=f['dino'].astype(float),f['dino_avg'].astype(float)
        with np.load(task['cached']['output']) as f:a,b,j=f['adapted_F'].astype(float),f['frozen_F'].astype(float),f['native_logits']
        for z in [d,avg]:np.testing.assert_allclose(np.linalg.norm(z,axis=-1),1.,atol=2e-6,rtol=0)
        data={'CLIP_ridge':a,'DINO_ridge':d,'DINO_avg_ridge':avg,'DINO_both_ridge':np.concatenate([d,avg],1)/np.sqrt(2),
              'joint_DINO':np.concatenate([a,d],1)/np.sqrt(2),'frozenCLIP_DINO':np.concatenate([b,d],1)/np.sqrt(2),
              'duplicate_DINO':np.concatenate([d,d],1)/np.sqrt(2)}
        scores={'joint':j}
        with np.load(run/(task['task_id']+'_scores.npz')) as stored:
            for name,z in data.items():
                mean=z[:25].mean(0);U,S,Vt=np.linalg.svd(z[:25]-mean,full_matrices=False)
                beta=(Vt.T*(S/(S*S+1))[None,:])@U.T@(target-ym)
                s=(z-mean)@beta+ym;scores[name]=s
                err=float(np.max(np.abs(s-stored[name])));maxerror=max(maxerror,err);assert err<1e-10
            for name,s in scores.items():
                np.testing.assert_array_equal(s[25:].argmax(1),e['metrics'][name]['predictions'])
                assert abs(100*np.mean(s[25:].argmax(1)==query_y)-e['metrics'][name]['accuracy'])<1e-10
        assert row['peak_GPU_reserved_bytes']<=5*1024**3
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in meta['config']['datasets']:
        ids=np.array([i for i,e in enumerate(result['episodes']) if e['dataset']==d]);groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    for ref,c in result['comparisons'].items():
        x=np.array([e['metrics']['joint_DINO']['accuracy']-e['metrics'][ref]['accuracy'] for e in result['episodes']])
        for d,ids in groups.items():
            assert abs(x[ids].mean()-c[d]['mean'])<1e-10
            np.testing.assert_allclose(np.percentile(x[draws[d]].mean(1),[2.5,97.5]),c[d]['paired95'],atol=1e-10,rtol=0)
    checks={}
    for ref,t in [('joint',1),('CLIP_ridge',1),('DINO_ridge',.5),('DINO_avg_ridge',.5),('DINO_both_ridge',.5)]:
        c=result['comparisons'][ref]['macro'];checks['beats_'+ref]=c['mean']>=t and c['paired95'][0]>0
    c=result['comparisons']['joint'];domains=meta['config']['datasets']
    checks['positive_domains']=sum(c[d]['mean']>0 for d in domains)>=2;checks['worst_domain']=min(c[d]['mean'] for d in domains)>=-1
    assert checks==result['gate_components'] and all(checks.values())==result['continue_gate_met']
    gpu=sum(s['elapsed_seconds'] for s in meta['stages'].values())+sum(s['GPU_seconds'] for s in meta['prior_attempts']);assert gpu<=300
    out={'status':'passed','independent_SVD_max_error':maxerror,'same_support_and_preprocessing_provenance':True,
         'classification_and_bootstrap_gates_recomputed':True,'CLIP_baseline_preserved':True,'GPU_seconds_including_failed_smoke':gpu,
         'CPU_audit_seconds':time.monotonic()-started}
    (run/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
