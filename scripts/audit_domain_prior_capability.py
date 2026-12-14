"""Independent pixel, SVD readout, paired-statistics and provenance audit."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
from PIL import Image
import torch


def read(p):
    return json.loads(Path(p).read_text())


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def normalized_scores(x):
    x=np.asarray(x,dtype=np.float64)
    c=x-x.mean(-1,keepdims=True)
    return c/np.linalg.norm(c,axis=-1,keepdims=True)


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
    else:assert a==b


def audit(run):
    started=time.monotonic();root=Path(__file__).resolve().parents[1];m=read(run/'metadata.json');cfg=m['config']
    assert m['status']=='completed_pending_audit'
    def timeout(*_):raise TimeoutError('Independent audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds'])
    for p,h in m['source_hashes'].items():assert digest(root/p)==digest(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert digest(p)==h
    assert digest(run/'tasks.json')==m['tasks_sha256'] and digest(run/'images.json')==m['images_sha256']
    assert digest(run/'official_resnet.py')==m['official_resnet_sha256']
    assert digest(run/'weights.json')==m['weights_manifest_sha256']
    weights=read(run/'weights.json')
    for k,row in weights.items():
        assert digest(row['path'])==row['sha256']
        assert row['sha256'].startswith(cfg['checkpoints'][k].get('sha256',cfg['checkpoints'][k].get('sha256_prefix')))
    tasks=read(run/'tasks.json');images=read(run/'images.json');parents={t['task_id']:t for t in read(root/cfg['source_run']/'tasks.json')}
    assert len(tasks)==8 and len(set(t['task_id'] for t in tasks))==8
    for t in tasks:
        assert t==parents[t['task_id']]
        assert t['episode_id'] in [0,1]
        assert len(t['image_keys'])==len(set(t['image_keys']))==100
        expected=[f"{t['disk']}:{i}" for split in ['support','query'] for group in t['assignments'][split] for i in group]
        assert expected==t['image_keys']
    assert all(sum(t['dataset']==d for t in tasks)==2 for d in cfg['datasets'])
    pixel_cache={}
    for key,row in images.items():
        assert digest(row['path'])==row['sha256']
        with Image.open(row['path']) as im:
            crop=im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
            arr=np.array(crop,copy=True)
        assert hashlib.sha256(arr.tobytes()).hexdigest()==row['crop224_sha256']
        pixel_cache[key]=torch.from_numpy(arr).permute(2,0,1).float().div(255)
        if row['disk']=='ChestX':assert torch.equal(pixel_cache[key][0],pixel_cache[key][1]) and torch.equal(pixel_cache[key][1],pixel_cache[key][2])
    batches=read(run/'batch_records.json');seen=set()
    for b in batches:
        x=torch.stack([pixel_cache[k] for k in b['image_keys']])
        if b['bank'].endswith('imagenet'):
            x=x.sub(torch.tensor([.485,.456,.406])[None,:,None,None]).div(torch.tensor([.229,.224,.225])[None,:,None,None])
        assert hashlib.sha256(x.numpy().tobytes()).hexdigest()==b['input_sha256']
        for key in b['image_keys']:
            identity=(b['task_id'],b['bank'],key);assert identity not in seen;seen.add(identity)
    assert len(seen)==3200 and len(batches)==416
    result=read(run/'summary.json');assert len(result['episodes'])==8
    feature_records=read(run/'feature_records.json');score_records=read(run/'score_records.json');rows=[];max_error=0.
    y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    for task,fr,sr,oldrow in zip(tasks,feature_records,score_records,result['episodes']):
        tid=task['task_id'];assert tid==fr['task_id']==sr['task_id']==oldrow['task_id']
        assert digest(run/fr['path'])==fr['sha256'] and digest(run/sr['path'])==sr['sha256']
        with np.load(task['cached']['output']) as z:native=z['native_logits'].copy()
        with np.load(run/fr['path']) as z:
            assert set(z.files)==set(cfg['factorial_banks'])
            scores={'native':native}
            for key in z.files:
                x=np.asarray(z[key],dtype=np.float64);assert x.shape==(100,2048) and np.isfinite(x).all()
                x=x/np.sqrt((x*x).sum(1,keepdims=True));x=x-x[:25].mean(0)
                x=x/np.sqrt((x[:25]*x[:25]).sum()/25)
                u,s,vt=np.linalg.svd(x[:25],full_matrices=False)
                beta=vt.T@((s/(s*s+1))[:,None]*(u.T@y))
                scores[key+'_ridge']=x@beta+.2
                scores['J_'+key]=.5*(normalized_scores(native)+normalized_scores(scores[key+'_ridge']))
        with np.load(root/cfg['source_run']/'scores'/f'{tid}.npz') as z:
            for key in ['J_DINO_avg','J_V','J_F0']:scores[key]=z[key].copy()
            np.testing.assert_array_equal(z['native'],native)
        with np.load(run/sr['path']) as z:
            assert set(z.files)==set(scores)
            for k,value in scores.items():
                max_error=max(max_error,float(abs(value-z[k]).max()))
                np.testing.assert_allclose(value,z[k],atol=1e-9,rtol=0)
        pred={k:s[25:].argmax(1) for k,s in scores.items()};truth=np.repeat(np.arange(5),15)
        row=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],
                 counts={k:int((v==truth).sum()) for k,v in pred.items()},predictions={k:v.tolist() for k,v in pred.items()},
                 primary_corrects=int(((pred['native']!=truth)&(pred['J_B_raw']==truth)).sum()),
                 primary_breaks=int(((pred['native']==truth)&(pred['J_B_raw']!=truth)).sum()))
        compare(row,oldrow);rows.append(row)
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,2,(4000,4,2))
    def stats(f):
        data=np.array([[f(r) for r in rows if r['dataset']==d] for d in cfg['datasets']])
        boot=np.stack([data[i][draws[:,i]].mean(1)*100/75 for i in range(4)],1)
        return dict(mean_pp=float(data.mean()*100/75),CI95_pp=np.quantile(boot.mean(1),[.025,.975]).tolist(),
                    by_dataset={d:dict(mean_pp=float(data[i].mean()*100/75),CI95_pp=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,d in enumerate(cfg['datasets'])})
    acc={k:stats(lambda r:r['counts'][k]) for k in rows[0]['counts']}
    pairs={f'primary_minus_{k}':('J_B_raw',k) for k in ['native','J_I_raw','J_I_imagenet','J_DINO_avg','J_V']}
    pairs.update(raw_backbone=('B_raw_ridge','I_raw_ridge'),imagenet_backbone=('B_imagenet_ridge','I_imagenet_ridge'))
    deltas={k:stats(lambda r:r['counts'][a]-r['counts'][b]) for k,(a,b) in pairs.items()}
    gates={}
    for key,delta in deltas.items():
        chest=delta['by_dataset']['ChestX'];threshold=3 if key=='primary_minus_native' else 5 if key.endswith('backbone') else 2
        gates[key+'_gain']=chest['mean_pp']+1e-10>=threshold
        gates[key+'_CI']=chest['CI95_pp'][0]>1e-10
    compare(acc,result['accuracy']);compare(deltas,result['deltas']);compare(gates,result['gates'])
    assert all(gates.values())==result['continue_gate_met']
    assert read(run/'smoke.json')['status']=='passed'
    stage=m['stages']['extract'];assert stage['model_hashes_before']==stage['model_hashes_after']
    failed_GPU=sum(x['elapsed_seconds'] for x in m.get('failed_extract_attempts',[]))
    assert stage['elapsed_seconds']+failed_GPU<=180 and stage['peak_GPU_reserved_bytes']<=5*1024**3
    elapsed=time.monotonic()-started
    cpu=m['CPU_prepare_seconds']+m['stages']['analysis']['elapsed_seconds']+elapsed+m.get('extra_CPU_charge_upper_bound_seconds',0)
    assert cpu<=cfg['budget']['CPU_total_seconds']
    audit_result=dict(status='passed',tasks=8,independent_primal_SVDs=32,max_score_error=max_error,
                      manual_pixel_batches=len(batches),input_image_instances=800,
                      native_unchanged=True,independent_statistics=True,CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,
                      GPU_seconds=stage['elapsed_seconds']+failed_GPU,failed_GPU_seconds=failed_GPU,peak_GPU_reserved_bytes=stage['peak_GPU_reserved_bytes'],
                      command=[sys.executable,*sys.argv],auditor_sha256=digest(Path(__file__)),
                      limits='No independent rerun of every encoder forward; source/checkpoint, pixel and readout/statistical checks plus official-pool forward smoke.')
    (run/'audit.json').write_text(json.dumps(audit_result,ensure_ascii=False,indent=2)+'\n')
    m['status']='completed_audited';m['audit']=audit_result
    (run/'metadata.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
    result['status']='completed_audited';result['audit']=audit_result
    (run/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(audit_result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    audit(parser.parse_args().run.resolve())
