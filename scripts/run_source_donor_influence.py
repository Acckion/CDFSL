"""Register and execute the bounded source-donor influence diagnosis."""
import argparse
import contextlib
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
import compare_adaptation as base
from run_atha_specificity import new_model,state_hash
from source_donor_influence import probe

ROOT=base.ROOT
CONFIG=ROOT/'experiments/configs/source_donor_influence.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]


def prepare():
    start=time.monotonic();cfg=read(CONFIG);prior=ROOT/cfg['baseline_source'];support=ROOT/cfg['support_source'];old=read(prior/'metadata.json')
    assert read(prior/'audit.json')['status']=='passed' and read(support/'independent_audit.json')['status']=='passed'
    original=read(prior/'tasks.json');caches={r['task_id']:r for r in rows(prior/'full_conditions.jsonl')}
    supports=read(support/'tasks.json');im=read(support/'images.json');tasks=[];selected={}
    for d in cfg['datasets']:
        for eid in cfg['episode_ids']:
            t=next(t for t in original if t['dataset']==d and t['episode_id']==eid)
            t['cached']=caches[t['task_id']]
            st=next(t for t in supports if t['dataset']==d and t['episode_id']==eid)
            assert st['class_ids']==t['assignments']['class_ids'] and st['supports']['A']==t['assignments']['support']
            ids=[i for name in ['A','B','C'] for row in st['supports'][name] for i in row]
            assert len(set(ids))==75 and not set(ids)&{i for row in st['query'] for i in row}
            t['support_keys']=[f'{t["disk"]}:{i}' for i in ids]
            for key in t['support_keys']:
                item=im[key];assert base.sha256(item['path'])==item['sha256']
                with Image.open(item['path']) as image:image.verify()
                selected[key]=item
            for k in ('adapters','output'):assert base.sha256(t['cached'][k])==t['cached'][k+'_sha256']
            tasks.append(t)
    source={}
    for name,key in [('train','source_train_cache'),('fresh','source_fresh_cache')]:
        p=ROOT/cfg[key];assert base.sha256(p)==cfg[key+'_sha256'];c=torch.load(p,map_location='cpu',weights_only=True)
        del c['tokens'];source[name]=c
    a,b=source['train'],source['fresh'];assert a['class_names']==b['class_names'] and len(a['class_names'])==64
    idxpath=ROOT/'datasets/miniImageNet_source/train_dedup_v1.json';idx=read(idxpath)
    assert base.sha256(idxpath)==a['index_sha256']==b['index_sha256'] and base.sha256(idx['array_path'])==a['array_sha256']==b['array_sha256']
    hashes=lambda c:{idx['image_sha256'][i] for i in c['array_ids']}
    assert not hashes(a)&hashes(b)
    f=a['features'].float().numpy().astype('float64');f=f/np.linalg.norm(f,axis=1,keepdims=True)
    proto=np.stack([f[a['labels'].numpy()==i].mean(0) for i in range(64)]);proto/=np.linalg.norm(proto,axis=1,keepdims=True)
    rng=np.random.default_rng(cfg['seeds']['source_pool']);pool=[]
    for c in range(64):pool.extend(rng.choice(np.flatnonzero(b['labels'].numpy()==c),size=2,replace=False).tolist())
    cycle=np.random.default_rng(cfg['seeds']['false_label_cycle']).permutation(64);false=np.empty(64,dtype=int);false[cycle]=np.roll(cycle,-1);assert np.all(false!=np.arange(64))
    plan=dict(false_labels=false.tolist(),random_positions=np.random.default_rng(cfg['seeds']['random_donors']).choice(128,size=cfg['source_donor_count'],replace=False).tolist(),
              donor_count=cfg['source_donor_count'],conditions=cfg['conditions'],fresh_cache_positions=pool,array_ids=[b['array_ids'][i] for i in pool],source_labels=b['labels'][pool].tolist(),
              image_sha256=[idx['image_sha256'][b['array_ids'][i]] for i in pool],source_index=str(idxpath),source_index_sha256=base.sha256(idxpath),array_path=idx['array_path'],array_sha256=idx['array_sha256'])
    array=np.load(idx['array_path'],mmap_mode='r')
    import hashlib
    for i,h in zip(plan['array_ids'],plan['image_sha256']):assert hashlib.sha256(array[i].tobytes()).hexdigest()==h
    # Different numbers of output classes do not break the shared-parameter
    # first-order identity. Verify this arithmetic before using a real GPU.
    gen=torch.Generator().manual_seed(2154)
    theta=torch.randn(4,5,dtype=torch.float64,generator=gen,requires_grad=True)
    xa=torch.randn(5,5,dtype=torch.float64,generator=gen);xd=torch.randn(7,5,dtype=torch.float64,generator=gen)
    ta=torch.randn(5,4,dtype=torch.float64,generator=gen);td=torch.randn(7,4,dtype=torch.float64,generator=gen)
    loss=lambda w,x,t,y:torch.nn.functional.cross_entropy(torch.tanh(x@w.T)@t.T,y)
    ga=torch.autograd.grad(loss(theta,xa,ta,torch.arange(5)),theta)[0]
    gd=torch.autograd.grad(loss(theta,xd,td,torch.arange(7)),theta)[0]
    h=1e-5;exact=float((ga*gd).sum());fd=float((loss(theta+h*ga,xd,td,torch.arange(7))-loss(theta-h*ga,xd,td,torch.arange(7)))/(2*h))
    assert abs(exact-fd)<1e-8
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_donor_influence');run.mkdir()
    files=['scripts/source_donor_influence.py','scripts/run_source_donor_influence.py','scripts/audit_source_donor_influence.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py',str(CONFIG.relative_to(ROOT)),'docs/literature/source_donor_influence_20261019.json'];hashes={}
    for p in files:hashes[p]=base.sha256(ROOT/p);shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',selected);write(run/'source_plan.json',plan);np.savez_compressed(run/'source_prototypes.npz',prototypes=proto)
    write(run/'CPU_smoke.json',dict(different5and7classheads_share_parameters=True,exact_gradient_dot=exact,central_derivative=fd,absolute_error=abs(exact-fd),seed=2154))
    for name,cmd in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git.diff',['git','diff','--no-ext-diff','HEAD']),('git-status.txt',['git','status','--short'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    prior_attempts=[]
    for p in cfg.get('prior_attempts',[]):
        pm=read(ROOT/p/'metadata.json')
        assert pm['status']=='failed' and all(s['status']!='running' for s in pm['stages'].values())
        prior_attempts.append(dict(run=p,metadata_sha256=base.sha256(ROOT/p/'metadata.json'),GPU_seconds=sum(s['elapsed_seconds'] for s in pm['stages'].values()),failures=pm['failures'],CPU_prepare_seconds=pm['CPU_prepare_seconds']))
    m=dict(status='registered',config=cfg,source_hashes=hashes,inputs_sha256={n:base.sha256(run/n) for n in ['tasks.json','images.json','source_plan.json','source_prototypes.npz']},prior_attempts=prior_attempts,
           baseline_metadata_sha256=base.sha256(prior/'metadata.json'),baseline_audit_sha256=base.sha256(prior/'audit.json'),support_metadata_sha256=base.sha256(support/'metadata.json'),support_audit_sha256=base.sha256(support/'independent_audit.json'),
           source_provenance=old['sources'],imported_source_sha256=old['imported_source_sha256'],weights=old['config']['weights'],weights_sha256=old['config']['weights_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],
           CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],original_query_observations_used=False,new_neural_fits=0)
    assert m['CPU_prepare_seconds']<=cfg['budget']['CPU_prepare_max_seconds'];write(run/'metadata.json',m);print(run,flush=True)


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=cfg['budget']['GPU_total_seconds_including_smoke']-sum(v['elapsed_seconds'] for v in m['stages'].values())-sum(v['GPU_seconds'] for v in m.get('prior_attempts',[]));assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed900second GPU total including smoke')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h==base.sha256(run/Path(p).name)
        for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        for n,h in m['inputs_sha256'].items():assert base.sha256(run/n)==h
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        assert base.sha256(ROOT/m['weights'])==m['weights_sha256'];clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        plan=read(run/'source_plan.json');array=np.load(plan['array_path'],mmap_mode='r');raw=torch.stack([transform(Image.fromarray(array[i])) for i in plan['array_ids']]).cuda()
        labels=np.array(plan['source_labels']);images=read(run/'images.json');tasks=read(run/'tasks.json')[:1] if stage=='smoke' else read(run/'tasks.json')
        with np.load(run/'source_prototypes.npz') as z:proto=z['prototypes'].copy()
        out=run/(stage+'_outputs');out.mkdir()
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for task in tasks:
                begin=time.monotonic();torch.cuda.reset_peak_memory_stats();xs=[]
                for key in task['support_keys']:
                    item=images[key];assert base.sha256(item['path'])==item['sha256']
                    with Image.open(item['path']) as image:xs.append(transform(image.convert('RGB')))
                x=torch.stack(xs).cuda();old=task['cached']
                for key in ('adapters','output'):assert base.sha256(old[key])==old[key+'_sha256']
                archive=torch.load(old['adapters'],map_location='cpu',weights_only=True)
                with (run/(stage+'_'+task['task_id']+'.log')).open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(task,clip_state)
                assert state_hash(initial,names)==old['initial_adapters_sha256']
                with torch.no_grad():
                    for n,p in model.named_parameters():
                        if n in names:p.copy_(archive['trained'][n])
                native=base.predict(model,params,torch.cat([x[:25],x[20:25]]),10).numpy()[:25]
                with np.load(old['output']) as z:np.testing.assert_array_equal(native,z['native_logits'][:25])
                # Unmerge FIRST; then recover original base tensors to avoid round-trip
                # merge subtraction corrupting the independently frozen base snapshot.
                model.train();base.restore(model,initial)
                with torch.no_grad():
                    for n,p in model.named_parameters():
                        if n in names:p.copy_(archive['trained'][n])
                result=probe(model,params,x,raw,proto,labels,plan,stage=='smoke')
                path=out/(task['task_id']+'.npz')
                fields=['source_features','source_plus_features','source_minus_features','targetA_features','source_response_scores','source_labels','source_false_labels','fixed_source_prototypes','fixed_target_text']
                np.savez_compressed(path,**{k:result[k] for k in fields},**{'gradient_'+k:v for k,v in result['vectors'].items()})
                row={k:v for k,v in result.items() if k not in fields+['vectors']};row.update(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],output=str(path.relative_to(run)),output_sha256=base.sha256(path),
                     native_support_replay_bitexact=True,source_adapters_sha256=old['adapters_sha256'],seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),original_query_observations_used=False,new_neural_fits=0)
                assert row['peak_GPU_reserved_bytes']<=5*1024**3
                stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_tasks']+=1;save()
                del model,params,initial,result,x,archive;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=rec['completed_tasks'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',type=Path);parser.add_argument('--stage',choices=['smoke','full']);args=parser.parse_args()
    if args.prepare:prepare()
    else:execute(args.run.resolve(),args.stage)
