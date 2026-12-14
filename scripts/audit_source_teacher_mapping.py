"""Independent source-map/SVD/pixels/target-readout replay, without new GPU fits."""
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

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,(float,int)) and not isinstance(a,bool):np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
    else:assert a==b
def rowunit(x):
    x=np.asarray(x,np.float64);return x/np.sqrt((x*x).sum(1,keepdims=True))
def scoresunit(x):
    x=np.asarray(x,np.float64);x=x-x.mean(1,keepdims=True);return rowunit(x)

def audit(run):
    started=time.monotonic();root=Path(__file__).resolve().parents[1];m=read(run/'metadata.json');cfg=m['config']
    assert m['status']=='completed_pending_audit'
    def timeout(*_):raise TimeoutError('Source mapping audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds']);torch.set_num_threads(2)
    for p,h in m['source_hashes'].items():assert sha(root/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['manifest_hashes'].items():assert sha(run/p)==h
    for key in ['CLIP','DINO']:assert sha(root/cfg[key+'_weights'])==cfg[key+'_sha256']
    assert sha(run/'source_features.npz')==m['feature_sha256'] and sha(run/'batch_records.json')==m['batch_records_sha256']
    assert sha(run/'mappings.npz')==m['mappings_sha256']
    tasks=read(run/'tasks.json');images=read(run/'images.json');specs=read(run/'source_images.json');smoke=read(run/'smoke.json')
    assert len(tasks)==8 and smoke['status']=='passed' and read(run/'math_smoke.json')['status']=='passed'
    parent={t['task_id']:t for t in read(root/cfg['source_run']/'tasks.json')}
    for t in tasks:
        assert t==parent[t['task_id']] and t['episode_id'] in [0,1]
        expected=[f"{t['disk']}:{i}" for split in ['support','query'] for c in t['assignments'][split] for i in c]
        assert expected==t['image_keys'] and len(set(expected))==100
    assert all(sum(t['dataset']==d for t in tasks)==2 for d in cfg['datasets'])
    assert not set(specs['train']['class_names'])&set(specs['validation']['class_names'])
    assert not set(specs['train']['image_sha256'])&set(specs['validation']['image_sha256'])
    source_arrays={k:np.load(v['array_path'],mmap_mode='r') for k,v in specs.items()};indexes={k:read(v['index']) for k,v in specs.items()}
    for split,row in specs.items():
        old=torch.load(root/cfg['source_image_ids_run']/f'{split}_features.pt',weights_only=True,map_location='cpu')
        assert row['array_ids']==old['array_ids'] and row['class_names']==old['class_names']
    pixels={};batches=read(run/'batch_records.json')
    for b in batches:
        values=[]
        for key in b['image_keys']:
            if key not in pixels:
                if key.startswith('miniImageNet:'):
                    _,split,sid=key.split(':');i=int(sid);arr=source_arrays[split][i]
                    assert hashlib.sha256(arr.tobytes()).hexdigest()==indexes[split]['image_sha256'][i]
                    im=Image.fromarray(arr).convert('RGB')
                else:
                    assert sha(images[key]['path'])==images[key]['sha256']
                    with Image.open(images[key]['path']) as loaded:im=loaded.convert('RGB').copy()
                crop=im.resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240));pixels[key]=np.array(crop,copy=True)
                if key in images:assert hashlib.sha256(pixels[key].tobytes()).hexdigest()==images[key]['crop224_sha256']
            x=torch.from_numpy(pixels[key]).permute(2,0,1).float().div(255)
            means,stds=([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711]) if b['encoder']=='CLIP' else ([.485,.456,.406],[.229,.224,.225])
            values.append(x.sub(torch.tensor(means)[:,None,None]).div(torch.tensor(stds)[:,None,None]))
        stacked=torch.stack(values)
        assert hashlib.sha256(stacked.numpy().tobytes()).hexdigest()==b['input_sha256']
    assert len(batches)==533 and sum(len(b['image_keys']) for b in batches)==4720
    with np.load(run/'source_features.npz') as z:
        assert set(z.files)=={'train_X','train_T','validation_X','validation_T'}
        for k in z.files:
            count=2048 if k.startswith('train') else 256;dim=512 if k.endswith('X') else 768
            assert z[k].shape==(count,dim) and np.isfinite(z[k]).all()
            np.testing.assert_allclose(np.linalg.norm(z[k],axis=1),1,atol=2e-6,rtol=0)
        x,t,vx,vt=[rowunit(z[k]) for k in ['train_X','train_T','validation_X','validation_T']]
    xm=x.mean(0);tm=t.mean(0);scale=np.sqrt(((x-xm)**2).sum()/len(x));xc=(x-xm)/scale
    u,s,vs=np.linalg.svd(xc,full_matrices=False)
    def fit(y,rho):
        mean=y.mean(0);penalty=rho*len(x)/512;w=vs.T@((s/(s*s+penalty))[:,None]*(u.T@(y-mean)))
        return dict(x_mean=xm,t_mean=mean,scale=np.array(scale),W=w,penalty=np.array(penalty))
    def transform(z,model):return model['t_mean']+((z-model['x_mean'])/model['scale'])@model['W']
    validation=[]
    for rho in [.1,1,10]:
        model=fit(t,rho);validation.append(dict(rho=rho,validation_MSE=float(np.sum((transform(vx,model)-vt)**2)/len(vx))))
    rho=min(validation,key=lambda r:(r['validation_MSE'],r['rho']))['rho'];perm=np.random.default_rng(83612).permutation(2048)
    models={'PREDICT':fit(t,rho),'SHUFFLE':fit(t[perm],rho),'SELF':fit(x,rho)};max_map_error=0.
    with np.load(run/'mappings.npz') as z:
        for key,model in models.items():
            for name,value in model.items():
                error=float(np.max(np.abs(value-z[key+'_'+name])));max_map_error=max(max_map_error,error)
                np.testing.assert_allclose(value,z[key+'_'+name],atol=1e-9,rtol=0)
    diag=dict(selected_rho=rho,source_validation=validation,source_train_R2=float(1-np.sum((transform(x,models['PREDICT'])-t)**2)/np.sum((t-tm)**2)),source_validation_R2=float(1-np.sum((transform(vx,models['PREDICT'])-vt)**2)/np.sum((vt-tm)**2)),target_label_free={})
    source=read(run/'summary.json');rows=[];max_score_error=0.;y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    for task,record,old in zip(tasks,read(run/'score_records.json'),source['episodes']):
        tid=task['task_id'];assert record['task_id']==old['task_id']==tid and sha(run/record['path'])==record['sha256']
        with np.load(task['cached']['output']) as z:f0=rowunit(z['frozen_F']);native=z['native_logits'].copy()
        with np.load(root/cfg['source_run']/'features'/f'{tid}.npz') as z:teacher=rowunit(z['dino_avg'])
        predicted=transform(f0,models['PREDICT']);diag['target_label_free'][tid]=dict(R2=float(1-np.sum((predicted-teacher)**2)/np.sum((teacher-tm)**2)),MSE=float(np.sum((predicted-teacher)**2)/100))
        scores={}
        for key,model in models.items():
            z=rowunit(transform(f0,model));z=z-z[:25].mean(0);z=z/np.sqrt((z[:25]*z[:25]).sum()/25)
            uu,ss,vv=np.linalg.svd(z[:25],full_matrices=False);beta=vv.T@((ss/(ss*ss+1))[:,None]*(uu.T@y))
            scores[key+'_ridge']=z@beta+.2;scores['J_'+key]=.5*(scoresunit(native)+scoresunit(scores[key+'_ridge']))
        with np.load(root/cfg['source_run']/'scores'/f'{tid}.npz') as z:
            for k in ['native','J_F0','J_DINO_avg','J_V','DINO_avg_ridge']:scores[k]=z[k].copy()
            np.testing.assert_array_equal(native,z['native'])
        with np.load(run/record['path']) as z:
            assert set(z.files)==set(scores)
            for k,value in scores.items():
                max_score_error=max(max_score_error,float(np.max(abs(value-z[k]))));np.testing.assert_allclose(value,z[k],atol=1e-9,rtol=0)
        pred={k:v[25:].argmax(1) for k,v in scores.items()};truth=np.repeat(np.arange(5),15)
        row=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],counts={k:int(sum(v==truth)) for k,v in pred.items()},predictions={k:v.tolist() for k,v in pred.items()})
        compare(row,old);rows.append(row)
    compare(diag,source['diagnostics'])
    draws=np.random.default_rng(83611).integers(0,2,(4000,4,2))
    def stats(f):
        a=np.array([[f(r) for r in rows if r['dataset']==d] for d in cfg['datasets']]);boot=np.stack([a[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/75
        return dict(mean_pp=float(a.mean()*100/75),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].mean()*100/75) for i,d in enumerate(cfg['datasets'])})
    acc={k:stats(lambda r:r['counts'][k]) for k in rows[0]['counts']};delta={k:stats(lambda r:r['counts']['J_PREDICT']-r['counts'][k]) for k in ['native','J_F0','J_SHUFFLE','J_SELF','J_DINO_avg','J_V']};gates={}
    for k in ['native','J_F0','J_SHUFFLE','J_SELF']:
        gates[k+'_gain']=delta[k]['mean_pp']+1e-10>=(1 if k=='native' else .5);gates[k+'_CI']=delta[k]['CI95_pp'][0]>1e-10
    gates['teacher_gap']=delta['J_DINO_avg']['mean_pp']+1e-10>=-.5
    domains=list(delta['native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>1e-10 for v in domains)>=3;gates['worst_domain']=min(domains)>=-1-1e-10
    compare(acc,source['accuracy']);compare(delta,source['deltas']);compare(gates,source['gates']);assert all(gates.values())==source['continue_gate_met']
    stage=m['stages']['extract'];assert stage['model_hashes_before']==stage['model_hashes_after'] and stage['elapsed_seconds']<=300 and stage['peak_GPU_reserved_bytes']<=5*1024**3
    elapsed=time.monotonic()-started
    cpu=m['CPU_prepare_seconds']+m['stages']['analysis']['elapsed_seconds']+elapsed+m.get('environment_repair',{}).get('CPU_wall_upper_charge_seconds',0)
    assert cpu<=400
    report=dict(status='passed',tasks=8,source_images=2304,manual_pixel_batches=len(batches),manual_input_instances=4720,source_SVDs=1,target_readout_SVDs=24,
                max_mapping_error=max_map_error,max_score_error=max_score_error,independent_statistics=True,CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,
                GPU_seconds=stage['elapsed_seconds'],peak_GPU_reserved_bytes=stage['peak_GPU_reserved_bytes'],auditor_sha256=sha(Path(__file__)),command=[sys.executable,*sys.argv],
                limits='No independent rerun of all encoder forwards; archived-target parity and repeated-source smoke plus independent inputs/maps/readouts/statistics verified.')
    write=lambda p,j:Path(p).write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit']=report;write(run/'metadata.json',m)
    source['status']='completed_audited';source['audit']=report;write(run/'summary.json',source)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
