"""Independent SVD ridge and data-provenance audit for resolution comparisons."""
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
    for p,h in meta['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    labels=np.repeat(np.arange(5),5);query_y=np.repeat(np.arange(5),15);target=np.eye(5)[labels];ym=target.mean(0)
    maximum_error=0.
    for task,row,e in zip(tasks,rows,result['episodes']):
        assert task['task_id']==row['task_id']==e['task_id']
        assert not row['labels_used_in_encoder_forward'] and row['new_fits']==0
        assert sha(run/row['output'])==row['output_sha256']
        for k in ['output','adapters']:assert sha(task['cached'][k])==task['cached'][k+'_sha256']
        d=meta['source_provenance'][task['dataset']];folder=ROOT/'datasets'/d['disk']
        assert sha(folder/'novel.json')==d['index_sha256'];assert sha(folder/'episodes_5shot_seed0.json')==d['manifest_sha256']
        with np.load(run/row['output']) as f:
            a,b,h,u=[f[k].astype(float) for k in ['adapted_native','frozen_native','frozen_real448','frozen_up448']]
            joint=f['joint_logits']
        with np.load(task['cached']['output']) as original:
            np.testing.assert_array_equal(joint,original['native_logits'])
            np.testing.assert_array_equal(a,original['adapted_F'])
            np.testing.assert_array_equal(b,original['frozen_F'])
        for z in [a,b,h,u]:np.testing.assert_allclose(np.linalg.norm(z,axis=1),1.,atol=2e-6,rtol=0)
        data={'adapted_ridge':a,'real_ridge':h,'up_ridge':u,'real_concat':np.concatenate([a,h],1)/np.sqrt(2),
              'up_concat':np.concatenate([a,u],1)/np.sqrt(2),'native_concat':np.concatenate([a,b],1)/np.sqrt(2),
              'duplicate':np.concatenate([a,a],1)/np.sqrt(2)}
        output={'joint':joint}
        with np.load(run/(task['task_id']+'_readouts.npz')) as stored:
            for name,z in data.items():
                mean=z[:25].mean(0);centered=z[:25]-mean
                U,S,Vt=np.linalg.svd(centered,full_matrices=False)
                beta=(Vt.T*(S/(S*S+1))[None,:])@U.T@(target-ym)
                score=(z-mean)@beta+ym;output[name]=score
                error=float(np.max(np.abs(score-stored[name])));maximum_error=max(maximum_error,error)
                assert error<1e-10
            for name,s in output.items():
                preds=s[25:].argmax(1)
                np.testing.assert_array_equal(preds,e['methods'][name]['query_predictions'])
                assert abs(100*np.mean(preds==query_y)-e['methods'][name]['query_accuracy'])<1e-10
        assert row['peak_GPU_reserved_bytes']<=5*1024**3
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in meta['config']['datasets']:
        ids=np.array([i for i,e in enumerate(result['episodes']) if e['dataset']==d]);groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    for key,stats in result['comparisons'].items():
        a,b=key.split('_minus_');v=np.array([e['methods'][a]['query_accuracy']-e['methods'][b]['query_accuracy'] for e in result['episodes']])
        for d,ids in groups.items():
            assert abs(v[ids].mean()-stats[d]['mean'])<1e-10
            np.testing.assert_allclose(np.percentile(v[draws[d]].mean(1),[2.5,97.5]),stats[d]['paired95'],atol=1e-10,rtol=0)
    expected={}
    for ref,t in [('joint',1),('adapted_ridge',1),('up_concat',.5)]:
        c=result['comparisons']['real_concat_minus_'+ref]['macro'];expected['beats_'+ref]=c['mean']>=t and c['paired95'][0]>0
    c=result['comparisons']['real_concat_minus_joint'];domains=meta['config']['datasets']
    expected['at_least2positive_domains']=sum(c[d]['mean']>0 for d in domains)>=2
    expected['no_domain_below_minus1']=min(c[d]['mean'] for d in domains)>=-1
    assert expected==result['gate_components'] and all(expected.values())==result['continue_gate_met']
    gpu=sum(s['elapsed_seconds'] for s in meta['stages'].values());assert gpu<=600
    out={'status':'passed','native_features_logits_and_data_provenance_verified':True,'independent_SVD_ridge_max_error':maximum_error,
         'all_predictions_bootstraps_and_gates_recomputed':True,'GPU_seconds':gpu,'CPU_audit_seconds':time.monotonic()-started}
    (run/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
