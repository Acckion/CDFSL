"""Recompute fixed flip-training comparisons and audit experiment lineage on CPU."""
import argparse
import hashlib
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
def probability(z):
    v=np.exp(z.astype('float64')-z.max(1,keepdims=True));return v/v.sum(1,keepdims=True)
def metric(p,y):
    return dict(accuracy_pp=float(100*np.mean(p.argmax(1)==y)),NLL=float(-np.log(p[np.arange(len(y)),y]).mean()))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);args=parser.parse_args()
    start=time.monotonic();run=args.run.resolve();m=read(run/'metadata.json');cfg=m['config'];torch.set_num_threads(2)
    def timeout(*_):raise TimeoutError('Fixed180second independent CPU audit ceiling')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds'])
    assert all(m['stages'][stage]['status']=='completed' for stage in ('smoke','full'))
    assert sum(v['elapsed_seconds'] for v in m['stages'].values())<=cfg['budget']['GPU_total_seconds_including_smoke']
    assert m['stages']['smoke']['completed_fits']==6 and m['stages']['full']['completed_fits']==10
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/cfg['source_run']/'metadata.json')==m['source_metadata_sha256']
    for name,key in [('tasks.json','tasks_sha256'),('images.json','images_sha256'),('flip_masks.npz','masks_sha256')]:assert sha(run/name)==m[key]
    with np.load(run/'flip_masks.npz') as z:
        for name,count in [('smoke',4),('full',100)]:
            actual=z[name];rng=np.random.default_rng(cfg['mask_seed'])
            expected=np.array([rng.permutation(count)<count//2 for _ in range(25)]).T
            np.testing.assert_array_equal(actual,expected)
            np.testing.assert_array_equal(actual.sum(0),np.full(25,count//2))
    tasks=read(run/'tasks.json');images=read(run/'images.json')
    from PIL import Image
    for item in images.values():
        assert sha(item['path'])==item['sha256']
        with Image.open(item['path']) as image:image.verify()
    allrows={}
    for stage in ('smoke','full'):
        rows=[json.loads(s) for s in (run/(stage+'_conditions.jsonl')).read_text().splitlines()]
        assert len(rows)==(6 if stage=='smoke' else 18)
        allrows[stage]={(r['task_id'],r['condition']):r for r in rows}
        for r in rows:
            for k in ('output','adapters','trajectory'):assert sha(run/r[k])==r[k+'_sha256']
            assert r['frozen_parameters_unchanged'] and not r['query_images_used_for_training'] and not r['query_labels_passed_to_model']
            assert r['training_support_positions']==list(range(25))
            assert r['peak_GPU_reserved_bytes']<=5*1024**3
            t=next(t for t in tasks if t['task_id']==r['task_id'])
            cp=torch.load(run/r['adapters'],map_location='cpu',weights_only=True)
            archived=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)
            assert cp['initial'].keys()==archived['initial'].keys()
            for n,p in cp['initial'].items():torch.testing.assert_close(p,archived['initial'][n],atol=0,rtol=0)
            for p in cp['trained'].values():assert torch.isfinite(p).all()
            if r['condition'] in ('baseline','replay'):
                for n,p in cp['trained'].items():torch.testing.assert_close(p,archived['trained'][n],atol=0,rtol=0)
                with np.load(run/r['output']) as a,np.load(t['cached']['output']) as b:
                    np.testing.assert_array_equal(a['canonical'],b['native_logits'])
            if r['condition'] in ('zero','replay','flip'):
                history=read(run/r['trajectory']);assert len(history)==r['steps']
                rng=np.random.RandomState(t['optimizer_seed'])
                for step,row in enumerate(history):
                    assert row['step']==step and row['permutation']==rng.permutation(25).tolist() and np.isfinite(row['loss'])
            if stage=='smoke' and r['condition']=='zero':
                other=allrows[stage][(r['task_id'],'stock')]
                stock=torch.load(run/other['adapters'],map_location='cpu',weights_only=True)['trained']
                for n,p in cp['trained'].items():torch.testing.assert_close(p,stock[n],atol=0,rtol=0)
    report=[]
    for t in tasks:
        assert len(set(t['image_keys']))==100
        info=dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],conditions={})
        for arm in ('baseline','flip'):
            r=allrows['full'][(t['task_id'],arm)]
            with np.load(run/r['output']) as z:
                a,b=probability(z['canonical']),probability(z['flipped'])
                assert a.shape==b.shape==(100,5)
                for name,p in [(arm,a),(arm+'_TTA',(a+b)/2)]:
                    info['conditions'][name]=dict(support=metric(p[:25],np.repeat(np.arange(5),5)),query=metric(p[25:],np.repeat(np.arange(5),15)))
        report.append(info)
    report=sorted(report,key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
    names=['baseline','baseline_TTA','flip','flip_TTA']
    by={d:{name:float(np.mean([r['conditions'][name]['query']['accuracy_pp'] for r in report if r['dataset']==d])) for name in names} for d in cfg['datasets']}
    macro={name:float(np.mean([v[name] for v in by.values()])) for name in names}
    rng=np.random.default_rng(cfg['statistics']['seed']);resample=rng.integers(0,2,(4000,4,2))
    comparisons={}
    for key,left,right in [('training_vs_baseline','flip','baseline'),('training_vs_TTA','flip','baseline_TTA'),('TTA_only','baseline_TTA','baseline')]:
        a=np.array([r['conditions'][left]['query']['accuracy_pp']-r['conditions'][right]['query']['accuracy_pp'] for r in report]).reshape(4,2)
        ci=np.quantile(a[np.arange(4)[None,:,None],resample].mean((1,2)),[.025,.975]).tolist()
        comparisons[key]=dict(mean_pp=float(a.mean()),CI95_pp=ci,per_episode_pp=a.ravel().tolist())
    g=cfg['gates_all_required'];a=comparisons['training_vs_baseline'];b=comparisons['training_vs_TTA'];gains=[v['flip']-v['baseline'] for v in by.values()]
    gates=dict(primary_gain=a['mean_pp']>=g['primary_minus_baseline_min_pp'] and a['CI95_pp'][0]>g['primary_minus_baseline_bootstrap_lower_strict_min_pp'],
               exceeds_inference_only_control=b['mean_pp']>=g['primary_minus_baseline_TTA_min_pp'] and b['CI95_pp'][0]>g['primary_minus_baseline_TTA_bootstrap_lower_strict_min_pp'],
               two_positive_domains=sum(x>0 for x in gains)>=g['minimum_positive_domains'],worst_domain=min(gains)>=g['worst_domain_min_pp'])
    result=dict(status='audited',run=str(run.relative_to(ROOT)),config=cfg,per_episode=report,by_dataset=by,macro_accuracy_pp=macro,comparisons=comparisons,gates=gates,continue_gate_passed=all(gates.values()),
                GPU_seconds_including_smoke=sum(s['elapsed_seconds'] for s in m['stages'].values()),peak_GPU_reserved_bytes=max(r['peak_GPU_reserved_bytes'] for rs in allrows.values() for r in rs.values()),
                query_label_tuning=False,target_unlabeled_adaptation=False,interpretation='A fixed standard augmentation control. No inference-view alternative is promoted if primary gate fails.')
    write(run/'summary.json',result)
    audit=dict(status='passed',source_and_imported_hashes_verified=True,raw_images_verified=len(images),mask_balance_and_optimizer_RNG_verified=True,stock_zero_flip_smoke_bitexact=True,archived_baseline_logits_and_two_full_replays_bitexact=True,
               initial_tensor_and_frozen_parameter_checks_verified=True,per_episode_metrics_from_raw_logits=True,CPU_seconds=time.monotonic()-start,summary_sha256=sha(run/'summary.json'))
    write(run/'audit.json',audit);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['macro_accuracy_pp','by_dataset','comparisons','gates','continue_gate_passed','GPU_seconds_including_smoke']}),flush=True)


if __name__=='__main__':main()
