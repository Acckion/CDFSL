"""Source-only frozen feature transfer screen; no baseline modification."""
import argparse
import contextlib
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from run_observer_readout_match import processed,ridge,unit

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/source_teacher_mapping.json'

def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed resource cap {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)

def prepare():
    import torch
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);torch.set_num_threads(2)
    rng=np.random.default_rng(83610);sx=rng.normal(size=(41,7));st=rng.normal(size=(41,11));sm=fit_mapping(sx,st,1)
    xc=(sx-sm['x_mean'])/sm['scale'];u,s,vt=np.linalg.svd(xc,full_matrices=False)
    expected=vt.T@((s/(s*s+sm['penalty']))[:,None]*(u.T@(st-sm['t_mean'])))
    np.testing.assert_allclose(sm['W'],expected,atol=1e-10,rtol=0)
    np.testing.assert_allclose(map_features(sx[:2],sm),map_features(sx,sm)[:2],atol=1e-10,rtol=0)
    source=ROOT/cfg['source_run'];parent=read(source/'metadata.json')
    assert parent['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    tasks=[t for t in read(source/'tasks.json') if t['episode_id'] in cfg['episode_ids']];assert len(tasks)==8
    all_images=read(source/'images.json');images={k:all_images[k] for t in tasks for k in t['image_keys']}
    parents=[source/f for f in ['metadata.json','audit.json','tasks.json','images.json']]
    for t in tasks:
        assert sha(t['cached']['output'])==t['cached']['output_sha256']
        parents += [Path(t['cached']['output']),source/'scores'/f"{t['task_id']}.npz",source/'features'/f"{t['task_id']}.npz"]
    for r in images.values():assert sha(r['path'])==r['sha256']
    specs={}
    for split,count,classes in [('train',2048,64),('validation',256,16)]:
        cache=ROOT/cfg['source_image_ids_run']/f'{split}_features.pt';c=torch.load(cache,weights_only=True,map_location='cpu')
        ip=ROOT/'datasets/miniImageNet_source'/f'{split}_dedup_v1.json';index=read(ip)
        assert sha(ip)==c['index_sha256'] and sha(index['array_path'])==c['array_sha256']==index['array_sha256']
        assert len(c['array_ids'])==count and c['class_names']==index['class_names'] and len(c['class_names'])==classes
        specs[split]=dict(index=str(ip),index_sha256=sha(ip),array_path=index['array_path'],array_sha256=index['array_sha256'],array_ids=c['array_ids'],
                          image_sha256=[index['image_sha256'][i] for i in c['array_ids']],class_names=c['class_names'])
        parents += [cache,ip,Path(index['array_path'])]
        del c
    assert not set(specs['train']['class_names'])&set(specs['validation']['class_names'])
    assert not set(specs['train']['image_sha256'])&set(specs['validation']['image_sha256'])
    for key in ['CLIP','DINO']:assert sha(ROOT/cfg[key+'_weights'])==cfg[key+'_sha256']
    paths=['scripts/run_source_teacher_mapping.py','scripts/audit_source_teacher_mapping.py','scripts/run_observer_readout_match.py',
           'scripts/run_dino_visual_replication.py','scripts/run_atha_specificity.py','scripts/compare_adaptation.py',str(CONFIG.relative_to(ROOT)),
           'docs/literature/source_teacher_mapping_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_teacher_mapping');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images);write(run/'source_images.json',specs)
    write(run/'math_smoke.json',dict(status='passed',mapping_SVD_agreement=True,mapping_batch_independence=True))
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},
          manifest_hashes={f:sha(run/f) for f in ['tasks.json','images.json','source_images.json']},source_provenance=parent['source_provenance'],
          imported_source_sha256=parent['imported_source_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,
          numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['manifest_hashes'].items():assert sha(run/p)==h

def extract(run,m):
    import torch
    import timm
    from safetensors.torch import load_file
    from PIL import Image
    from torchvision.transforms import functional as vf,InterpolationMode
    from run_atha_specificity import new_model
    from run_dino_visual_replication import model_hash
    cfg=m['config'];check(run,m);torch.set_num_threads(2);torch.manual_seed(83611)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3 and timm.__version__=='1.0.22'
    stage=m['stages']['extract'];stage.update(torch=torch.__version__,timm=timm.__version__,GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,
          CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free,matmulTF32=False,cudnnTF32=True,new_backbone_fits=0)
    (run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']));(run/'extract-pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    for key in ['CLIP','DINO']:assert sha(ROOT/cfg[key+'_weights'])==cfg[key+'_sha256']
    tasks=read(run/'tasks.json');images=read(run/'images.json')
    state=torch.jit.load(str(ROOT/cfg['CLIP_weights']),map_location='cpu').state_dict()
    with (run/'model_setup.log').open('w') as log,contextlib.redirect_stdout(log):
        clip,params,initial,names=new_model(tasks[0],state)
    del state,initial,names
    clip.eval().requires_grad_(False)
    assert all(torch.count_nonzero(p)==0 for n,p in clip.image_encoder.named_parameters() if 'w_lora_B' in n)
    teacher=timm.create_model('vit_base_patch16_dinov3',pretrained=False);teacher.load_state_dict(load_file(str(ROOT/cfg['DINO_weights'])),strict=True)
    teacher.rope.periods=teacher.rope.periods.to(torch.bfloat16).to(torch.float32);teacher=teacher.cuda().eval().requires_grad_(False)
    def clip_hash():
        h=hashlib.sha256()
        for k,v in clip.image_encoder.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    before={'CLIP':clip_hash(),'DINO':model_hash(teacher)}
    batch_records=[]
    def crops(get_image,keys,kind):
        values=[]
        for key in keys:
            im=get_image(key);crop=vf.center_crop(vf.resize(im.convert('RGB'),[257,257],InterpolationMode.BILINEAR),[224,224])
            if key in images:assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()==images[key]['crop224_sha256']
            x=vf.to_tensor(crop)
            mean,std=([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711]) if kind=='CLIP' else ([.485,.456,.406],[.229,.224,.225])
            values.append(vf.normalize(x,mean,std))
        return torch.stack(values)
    def encode(get_image,keys,kind,label,repeat=False):
        chunks=[];size=10 if kind=='CLIP' else 8
        for lo in range(0,len(keys),size):
            ks=keys[lo:lo+size];pixels=crops(get_image,ks,kind);x=pixels.cuda()
            def forward():
                with torch.inference_mode():
                    if kind=='CLIP':
                        params.aux_container.clear()
                        with torch.amp.autocast(device_type='cuda',dtype=torch.float16):out=clip.image_encoder(x,params)
                        return torch.nn.functional.normalize(out.float(),dim=-1)
                    tokens=teacher.forward_features(x)
                    return torch.nn.functional.normalize(teacher.forward_head(tokens).float(),dim=-1)
            result=forward()
            if repeat:torch.testing.assert_close(result,forward(),rtol=0,atol=0)
            assert torch.isfinite(result).all() and torch.all(result.norm(dim=1)>0)
            chunks.append(result.cpu().numpy());batch_records.append(dict(cohort=label,encoder=kind,image_keys=ks,input_sha256=hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),smoke=repeat))
        return np.concatenate(chunks)
    def target_image(k):
        assert sha(images[k]['path'])==images[k]['sha256']
        with Image.open(images[k]['path']) as im:return im.convert('RGB').copy()
    smoke_rows=[]
    for task in tasks[::2]:
        f=encode(target_image,task['image_keys'][:10],'CLIP',task['task_id'],True)
        t=encode(target_image,task['image_keys'][:8],'DINO',task['task_id'],True)
        with np.load(task['cached']['output']) as z:np.testing.assert_array_equal(f,z['frozen_F'][:10])
        with np.load(ROOT/cfg['source_run']/'features'/f"{task['task_id']}.npz") as z:np.testing.assert_array_equal(t,z['dino_avg'][:8])
        smoke_rows.append(dict(task_id=task['task_id'],CLIP_bitexact=True,DINO_bitexact=True))
    specs=read(run/'source_images.json');arrays={k:np.load(v['array_path'],mmap_mode='r') for k,v in specs.items()};source_keys={}
    def source_image(k):
        _,split,image_id=k.split(':');i=int(image_id);row=arrays[split][i]
        assert hashlib.sha256(row.tobytes()).hexdigest()==read_indices[split]['image_sha256'][i]
        return Image.fromarray(row)
    read_indices={k:read(v['index']) for k,v in specs.items()}
    for split,v in specs.items():
        source_keys[split]=[f'miniImageNet:{split}:{i}' for i in v['array_ids']]
        for kind in ['CLIP','DINO']:encode(source_image,source_keys[split][:10],kind,split,True)
    write(run/'smoke.json',dict(status='passed',archived_features=smoke_rows,repeated_forward_bitexact=True))
    result={}
    for split,keys in source_keys.items():
        result[split+'_X']=encode(source_image,keys,'CLIP',split)
        result[split+'_T']=encode(source_image,keys,'DINO',split)
    np.savez_compressed(run/'source_features.npz',**result);write(run/'batch_records.json',batch_records)
    torch.cuda.synchronize();after={'CLIP':clip_hash(),'DINO':model_hash(teacher)};assert before==after
    stage.update(model_hashes_before=before,model_hashes_after=after,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
    assert stage['peak_GPU_reserved_bytes']<=5*1024**3
    m['feature_sha256']=sha(run/'source_features.npz');m['batch_records_sha256']=sha(run/'batch_records.json')
    return 'features_completed'

def fit_mapping(x,t,rho):
    xm=x.mean(0);tm=t.mean(0);scale=np.sqrt(np.mean(np.sum((x-xm)**2,axis=1)));xc=(x-xm)/scale
    penalty=rho*len(x)/x.shape[1];w=np.linalg.solve(xc.T@xc+penalty*np.eye(x.shape[1]),xc.T@(t-tm))
    return dict(x_mean=xm,t_mean=tm,scale=np.array(scale),W=w,penalty=np.array(penalty))
def map_features(x,model):return model['t_mean']+((x-model['x_mean'])/model['scale'])@model['W']
def rowunit(x):
    x=np.asarray(x,np.float64);return x/np.linalg.norm(x,axis=1,keepdims=True)
def summary(rows,cfg):
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,2,(4000,4,2))
    def stat(f):
        data=np.array([[f(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],int)
        boot=np.stack([data[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/600
        return dict(mean_pp=float(data.sum()*100/600),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(data[i].sum()*100/150) for i,d in enumerate(cfg['datasets'])})
    accuracy={k:stat(lambda r:r['counts'][k]) for k in rows[0]['counts']};deltas={k:stat(lambda r:r['counts']['J_PREDICT']-r['counts'][k]) for k in ['native','J_F0','J_SHUFFLE','J_SELF','J_DINO_avg','J_V']}
    gates={}
    for k in ['native','J_F0','J_SHUFFLE','J_SELF']:
        gates[k+'_gain']=deltas[k]['mean_pp']+1e-10>=(1 if k=='native' else .5);gates[k+'_CI']=deltas[k]['CI95_pp'][0]>1e-10
    gates['teacher_gap']=deltas['J_DINO_avg']['mean_pp']+1e-10>=-.5
    dom=list(deltas['native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>1e-10 for v in dom)>=3;gates['worst_domain']=min(dom)>=-1-1e-10
    return dict(accuracy=accuracy,deltas=deltas,gates=gates,continue_gate_met=all(gates.values()))

def analyze(run,m):
    check(run,m);assert sha(run/'source_features.npz')==m['feature_sha256'];cfg=m['config']
    with np.load(run/'source_features.npz') as z:data={k:rowunit(z[k]) for k in z.files}
    x,t,vx,vt=[data[k] for k in ['train_X','train_T','validation_X','validation_T']]
    candidates=[]
    for rho in [.1,1,10]:
        model=fit_mapping(x,t,rho);p=map_features(vx,model);candidates.append(dict(rho=rho,validation_MSE=float(np.mean(np.sum((p-vt)**2,axis=1)))))
    selected=min(candidates,key=lambda r:(r['validation_MSE'],r['rho']))['rho']
    perm=np.random.default_rng(83612).permutation(len(x))
    models={'PREDICT':fit_mapping(x,t,selected),'SHUFFLE':fit_mapping(x,t[perm],selected),'SELF':fit_mapping(x,x,selected)}
    np.savez_compressed(run/'mappings.npz',**{kind+'_'+k:v for kind,model in models.items() for k,v in model.items()})
    diagnostics=dict(selected_rho=selected,source_validation=candidates,source_train_R2=float(1-np.sum((map_features(x,models['PREDICT'])-t)**2)/np.sum((t-t.mean(0))**2)),source_validation_R2=float(1-np.sum((map_features(vx,models['PREDICT'])-vt)**2)/np.sum((vt-t.mean(0))**2)),target_label_free={})
    rows=[];records=[];(run/'scores').mkdir()
    for task in read(run/'tasks.json'):
        tid=task['task_id']
        with np.load(task['cached']['output']) as z:f0=z['frozen_F'].copy();native=z['native_logits'].copy()
        with np.load(ROOT/cfg['source_run']/'features'/f'{tid}.npz') as z:teacher=rowunit(z['dino_avg'])
        pred=map_features(rowunit(f0),models['PREDICT'])
        diagnostics['target_label_free'][tid]=dict(R2=float(1-np.sum((pred-teacher)**2)/np.sum((teacher-t.mean(0))**2)),MSE=float(np.mean(np.sum((pred-teacher)**2,axis=1))))
        banks={k:map_features(rowunit(f0),model) for k,model in models.items()};scores={k+'_ridge':ridge(processed(v)) for k,v in banks.items()}
        for k in banks:scores['J_'+k]=.5*(unit(native)+unit(scores[k+'_ridge']))
        with np.load(ROOT/cfg['source_run']/'scores'/f'{tid}.npz') as z:
            for k in ['native','J_F0','J_DINO_avg','J_V','DINO_avg_ridge']:scores[k]=z[k].copy()
            np.testing.assert_array_equal(native,scores['native'])
        predictions={k:v[25:].argmax(1) for k,v in scores.items()};truth=np.repeat(np.arange(5),15)
        rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],counts={k:int(sum(v==truth)) for k,v in predictions.items()},predictions={k:v.tolist() for k,v in predictions.items()}))
        path=run/'scores'/f'{tid}.npz';np.savez_compressed(path,**scores);records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
    result=summary(rows,cfg);result.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=rows,diagnostics=diagnostics)
    write(run/'mapping_diagnostics.json',diagnostics);write(run/'score_records.json',records);write(run/'summary.json',result)
    m['mappings_sha256']=sha(run/'mappings.npz');print(json.dumps(dict(accuracy={k:v['mean_pp'] for k,v in result['accuracy'].items()},gates=result['gates'],continue_gate_met=result['continue_gate_met'],diagnostics={k:v for k,v in diagnostics.items() if k!='target_label_free'})),flush=True)
    return 'completed_pending_audit'

def execute(run,stage):
    m=read(run/'metadata.json');assert m['status']=={'extract':'registered','analysis':'features_completed'}[stage]
    limit(m['config']['budget']['GPU_total_seconds' if stage=='extract' else 'CPU_analysis_max_seconds']);started=time.monotonic()
    m['stages'][stage]=dict(status='running',command=[sys.executable,*sys.argv]);write(run/'metadata.json',m)
    try:
        m['status']=(extract if stage=='extract' else analyze)(run,m);m['stages'][stage].update(status='completed',elapsed_seconds=time.monotonic()-started);write(run/'metadata.json',m)
        print(json.dumps(m['stages'][stage]),flush=True)
    except BaseException as e:
        m['status']='technical_failure';m['stages'][stage].update(status='failed',elapsed_seconds=time.monotonic()-started);m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['extract','analysis']);a=p.parse_args()
    prepare() if a.prepare else execute(a.run.resolve(),a.stage)
