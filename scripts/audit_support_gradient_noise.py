"""Verify per-image gradient lineage and independently reconstruct shrinkage controls."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np
from PIL import Image
from support_gradient_noise import directions

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);a=parser.parse_args();run=a.run.resolve();start=time.monotonic()
    m=read(run/'metadata.json');cfg=m['config']
    def timeout(*_):raise TimeoutError('Fixed180second CPU audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,180)
    assert m['stages']['smoke']['status']==m['stages']['full']['status']=='completed'
    assert m['stages']['smoke']['completed_tasks']==1 and m['stages']['full']['completed_tasks']==8
    assert sum(s['elapsed_seconds'] for s in m['stages'].values())<=600
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
    parent=ROOT/cfg['parent'];assert sha(parent/'metadata.json')==m['parent_metadata_sha256'] and sha(parent/'audit.json')==m['parent_audit_sha256']
    tasks={t['task_id']:t for t in read(run/'tasks.json')};images=read(run/'images.json')
    for item in images.values():
        assert sha(item['path'])==item['sha256']
        with Image.open(item['path']) as image:image.verify()
    smoke=[json.loads(s) for s in (run/'smoke_tasks.jsonl').read_text().splitlines()];rs=[json.loads(s) for s in (run/'full_tasks.jsonl').read_text().splitlines()]
    assert len(smoke)==1 and len(rs)==8
    for r in smoke+rs:
        assert sha(run/r['output'])==r['output_sha256']
        assert r['native_support_replay_bitexact'] and r['parameters_unchanged'] and r['no_assigned_gradients']
        assert not r['original_query_observations_used'] and r['relative_mean_gradient_error']<.001 and r['peak_GPU_reserved_bytes']<=5*1024**3
    records=[];max_vector_error=0.;max_mean_error=0.;unit=lambda v:v/np.sqrt(np.dot(v,v))
    for r in rs:
        t=tasks[r['task_id']];p=t['parent_gradient'];assert sha(p['output'])==p['output_sha256']
        assert r['parameter_names']==p['visual_parameter_names'] and r['parameter_shapes']==p['visual_parameter_shapes']
        with np.load(p['output']) as z:gB=z['gradient_audit_B'].copy();gC=z['gradient_audit_C'].copy();old=z['gradient_target_self'].copy();text=z['fixed_target_text'].copy()
        with np.load(run/r['output']) as z:
            g=z['individual_gradients'].astype('float64');np.testing.assert_array_equal(z['labels'],np.repeat(np.arange(5),5));np.testing.assert_array_equal(z['fixed_text'],text)
            np.testing.assert_allclose(g.mean(0),z['mean_gradient'],atol=1e-15)
        mean=g.sum(0)/25;mean_error=float(np.linalg.norm(mean-old)/np.linalg.norm(old));max_mean_error=max(max_mean_error,mean_error);assert mean_error<.001
        variants,detail=directions(g,r['parameter_shapes'])
        # Independent explicit class loop, separate sample mean/noise arithmetic.
        vv=np.zeros(884736)
        for c in range(5):
            class_g=g[c*5:(c+1)*5];class_mean=class_g.sum(0)/5
            vv+=np.sum((class_g-class_mean)**2,axis=0)/(4*125)
        pooled=np.sum((g-mean)**2,axis=0)/(24*25)
        weight=np.clip((mean**2+1e-30-vv)/(mean**2+1e-30),0,1);weight[mean==0]=0
        pw=np.clip((mean**2+1e-30-pooled)/(mean**2+1e-30),0,1);pw[mean==0]=0
        expected={'stratified':mean*weight,'raw':mean,'pooled':mean*pw}
        mag=np.zeros(884736);perm=np.zeros(884736);rng=np.random.default_rng(2160);offset=0
        for shape in r['parameter_shapes']:
            n=int(np.prod(shape));sl=slice(offset,offset+n);k=np.count_nonzero(expected['stratified'][sl]);rank=np.argsort(-abs(mean[sl]),kind='stable')
            mask=np.zeros(n);mask[rank[:k]]=1;mag[sl]=mean[sl]*mask;perm[sl]=mean[sl]*weight[sl][rng.permutation(n)];offset+=n
        expected.update(magnitude=mag,permuted=perm);assert offset==884736
        for c in cfg['conditions']:
            error=float(np.linalg.norm(variants[c]-expected[c])/max(np.linalg.norm(expected[c]),1e-30));max_vector_error=max(max_vector_error,error);assert error<1e-8
        metrics={c:float(.5*(unit(v)@unit(gB)+unit(v)@unit(gC))) for c,v in expected.items()}
        records.append(dict(task_id=r['task_id'],dataset=r['dataset'],episode_id=r['episode_id'],heldout_descent_cosine=metrics,
                            primary_retained_fraction=detail['fraction_retained'],relative_mean_gradient_error=mean_error))
        del g,variants,detail,expected
    records.sort(key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
    means={c:float(np.mean([r['heldout_descent_cosine'][c] for r in records])) for c in cfg['conditions']}
    domains={d:{c:float(np.mean([r['heldout_descent_cosine'][c] for r in records if r['dataset']==d])) for c in cfg['conditions']} for d in cfg['datasets']}
    rng=np.random.default_rng(cfg['statistics']['seed']);draw=rng.integers(0,2,(4000,4,2));comparisons={}
    for c in cfg['conditions'][1:]:
        values=np.array([r['heldout_descent_cosine']['stratified']-r['heldout_descent_cosine'][c] for r in records]).reshape(4,2)
        ci=np.quantile(values[np.arange(4)[None,:,None],draw].mean((1,2)),[.025,.975]).tolist();comparisons[c]=dict(mean_delta=float(values.mean()),CI95=ci,per_episode=values.ravel().tolist())
    g=cfg['gates_all_required'];gains=[v['stratified']-v['raw'] for v in domains.values()]
    gates=dict(above_all_controls=all(v['mean_delta']>=g['primary_minus_each_control_min_cosine'] and v['CI95'][0]>0 for v in comparisons.values()),
               two_positive_domains=sum(v>0 for v in gains)>=g['minimum_positive_domains_vs_raw'],worst_domain=min(gains)>=g['worst_domain_delta_vs_raw_min'],positive_descent=means['stratified']>0)
    summary=dict(status='audited',run=str(run.relative_to(ROOT)),config=cfg,per_episode=records,macro_descent_cosine=means,by_dataset=domains,comparisons=comparisons,gates=gates,continue_gate_passed=all(gates.values()),
                 GPU_seconds=sum(s['elapsed_seconds'] for s in m['stages'].values()),new_neural_fits=0,original_query_observations_used=False)
    write(run/'summary.json',summary)
    audit=dict(status='passed',CPU_seconds=time.monotonic()-start,input_and_parent_hashes_verified=True,raw_supportA_images_verified=len(images),all_control_vectors_independently_rebuilt=True,
               max_control_vector_relative_error=max_vector_error,max_parent_mean_gradient_relative_error=max_mean_error,summary_sha256=sha(run/'summary.json'))
    write(run/'audit.json',audit);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:summary[k] for k in ['macro_descent_cosine','comparisons','gates','continue_gate_passed','GPU_seconds']}),flush=True)


if __name__=='__main__':main()
