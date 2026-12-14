"""Independently reconstruct one full Euler episode and all fixed-pool statistics."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import signal
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()
def unit(x):return x/np.maximum(np.sqrt(np.sum(x*x,axis=-1,keepdims=True)),1e-12)
def topo_reference(m):
    def components(mask,diagonal):
        h,w=mask.shape;a=mask.ravel().tolist();parent=list(range(h*w));count=sum(a)
        def root(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
            return i
        for y in range(h):
            for x in range(w):
                i=y*w+x
                if not a[i]:continue
                for dy,dx in ([(0,1),(1,0),(1,1),(1,-1)] if diagonal else [(0,1),(1,0)]):
                    ny,nx=y+dy,x+dx
                    if 0<=ny<h and 0<=nx<w and a[ny*w+nx]:
                        ra,rb=root(i),root(ny*w+nx)
                        if ra!=rb:parent[ra]=rb;count-=1
        return count
    return components(m,True)-components(np.pad(~m,1,constant_values=True),False)+1


def reconstruct(features,tokens,array_ids,labels,cfg):
    x=unit(tokens);mu=unit(np.stack([x[:25][labels==c].mean((0,1)) for c in range(5)]));d=unit(np.stack([mu[a]-mu[b] for a,b in itertools.combinations(range(5),2)]))
    field=np.einsum('ntd,pd->npt',x,d,optimize=True);q=np.quantile(field,cfg['quantiles'],axis=2).transpose(1,2,0);bag=q.reshape(50,-1)
    def ecc(f):
        qs=np.quantile(f,cfg['quantiles'],axis=2).transpose(1,2,0);m=np.stack([f[:,:,None,:]>qs[:,:,:,None],f[:,:,None,:]<qs[:,:,:,None]],axis=2)
        masks=m.reshape(-1,7,7);e=np.array([topo_reference(v) for v in masks]);return e.reshape(50,-1)/49
    e=ecc(field);p=np.stack([np.random.default_rng(cfg['shuffle_seed']+int(i)).permutation(49) for i in array_ids]);es=ecc(np.take_along_axis(field,p[:,None,:],2))
    cn=lambda x:unit(x-x[:25].mean(0));F=unit(features);B=cn(bag);E=cn(e);ES=cn(es)
    inputs=dict(F=F,F_bag=np.c_[F,B]/np.sqrt(2),F_bag_Euler=np.c_[F,B,E]/np.sqrt(3),F_bag_shuffledEuler=np.c_[F,B,ES]/np.sqrt(3),F_bag_matched_regularization=np.c_[F,B]/np.sqrt(3),Euler_only=E,bag_only=B)
    result={};y=np.eye(5)[labels];ym=y.mean(0)
    for name,f in inputs.items():
        xm=f[:25].mean(0);s=f[:25]-xm;t=f[25:]-xm;coeff=np.linalg.solve(s@s.T+np.eye(25),y-ym);result[name]=t@s.T@coeff+ym
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert not torch.cuda.is_available();torch.set_num_threads(2)
    def timeout(*_):raise TimeoutError('Fixed90secondCPUauditcap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,90)
    assert m['stages']['smoke']['status']==m['stages']['full']['status']=='completed' and m['stages']['smoke']['completed_episodes']==2 and m['stages']['full']['completed_episodes']==200
    assert sum(s['elapsed_seconds'] for s in m['stages'].values())<=180
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
    assert sha(ROOT/cfg['source_run']/'metadata.json')==m['source_metadata_sha256']
    for n in ['episodes','source_pixels']:assert sha(run/(n+'.json'))==m[n+'_sha256']
    assert sha(ROOT/cfg['cache'])==m['cache_sha256'] and sha(ROOT/cfg['index'])==m['source_index_sha256'] and sha(m['source_array_path'])==m['source_array_sha256']
    cache=torch.load(ROOT/cfg['cache'],map_location='cpu',weights_only=False);pixels=read(run/'source_pixels.json');raw=np.load(m['source_array_path'],mmap_mode='r');episodes=read(run/'episodes.json');source_labels=cache['labels'].numpy()
    for i,h in zip(pixels['array_ids'],pixels['sha256']):assert hashlib.sha256(raw[i].tobytes()).hexdigest()==h
    for ep in episodes:
        ids=ep['support']+ep['query'];assert len(ids)==len(set(ids))==50
        np.testing.assert_array_equal(source_labels[ids],np.r_[np.repeat(ep['class_ids'],5),np.repeat(ep['class_ids'],5)])
    with np.load(run/'full_predictions.npz') as z:
        assert sha(run/'full_predictions.npz')==m['stages']['full']['prediction_sha256'];np.testing.assert_array_equal(z['episode_ids'],np.arange(200));ys=np.repeat(np.arange(5),5);np.testing.assert_array_equal(z['query_labels'],ys)
        preds={k:z[k].copy() for k in cfg['conditions']}
    assert all(v.shape==(200,25,5) and np.isfinite(v).all() for v in preds.values())
    ep=episodes[0];ids=np.array(ep['support']+ep['query']);expected=reconstruct(cache['features'].numpy()[ids].astype('float64'),cache['tokens'].numpy()[ids].astype('float64'),np.array(cache['array_ids'])[ids],ys,cfg)
    reconstruction_error=max(float(np.abs(expected[k]-preds[k][0]).max()) for k in cfg['conditions']);assert reconstruction_error<1e-8
    values={k:(v.argmax(2)==ys).mean(1)*100 for k,v in preds.items()};rows=[json.loads(x) for x in (run/'full_episodes.jsonl').read_text().splitlines()];assert len(rows)==200
    for i,r in enumerate(rows):
        assert r['episode_id']==i
        for k in cfg['conditions']:assert abs(values[k][i]-r['scores'][k])<1e-10
    rng=np.random.default_rng(cfg['bootstrap_seed']);draw=rng.integers(0,200,(4000,200));comparisons={};gates={}
    for k in cfg['gates_all_required']['primary_advantage_min_pp_over_each']:
        delta=values['F_bag_Euler']-values[k];ci=np.quantile(delta[draw].mean(1),[.025,.975]).tolist();comparisons[k]=dict(mean_delta_pp=float(delta.mean()),CI95=ci);gates[k]=float(delta.mean())>=cfg['gates_all_required']['minimum_advantage_pp'] and ci[0]>0
    summary=dict(status='audited',run=str(run.relative_to(ROOT)),config=cfg,mean_accuracy_pct={k:float(v.mean()) for k,v in values.items()},comparisons=comparisons,gates=gates,continue_gate_passed=all(gates.values()),per_episode=[dict(episode_id=i,scores={k:float(v[i]) for k,v in values.items()}) for i in range(200)],CPU_compute_seconds=sum(s['elapsed_seconds'] for s in m['stages'].values()),GPU_seconds=0,target_data_used=False,neural_fits=0)
    write(run/'summary.json',summary);audit=dict(status='passed',CPU_seconds=time.monotonic()-start,independent_real_episode_Euler_components_holes_and_linear_readout=True,first_episode_prediction_max_error=reconstruction_error,all_predictions_metrics_and_fixed_gates_reconstructed=True,all_source_pixels_and_hashes_verified=True)
    write(run/'audit.json',audit);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');m['summary_sha256']=sha(run/'summary.json');write(run/'metadata.json',m)
    print(json.dumps(dict(audit=audit,means=summary['mean_accuracy_pct'],comparisons=comparisons,gates=gates,continue_gate_passed=all(gates.values()),CPU_compute_seconds=summary['CPU_compute_seconds'])),flush=True)


if __name__=='__main__':main()
