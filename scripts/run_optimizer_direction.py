"""Replay native joint updates, then evaluate controlled full-joint descent geometry."""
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
from optimizer_direction import train_capture,candidates,joint_gradient,joint_loss,match

ROOT=base.ROOT
CONFIG=ROOT/'experiments/configs/optimizer_direction.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
    tasks=read(parent/'tasks.json');images=read(parent/'images.json');assert len(tasks)==8
    for t in tasks:
        for key in ('adapters','output'):assert base.sha256(t['cached'][key])==t['cached'][key+'_sha256']
        assert len(t['support_keys'])==len(set(t['support_keys']))==75
    for item in images.values():
        assert base.sha256(item['path'])==item['sha256']
        with Image.open(item['path']) as image:image.verify()
    rng=np.random.default_rng(2164);errors=[]
    for _ in range(12):
        q=rng.normal(size=17);decay=.001*rng.normal(size=17);actual=rng.normal(size=17)
        x,failed=match(q,decay,actual);assert not failed
        errors.append(float(abs(np.linalg.norm(x)-np.linalg.norm(actual))));assert errors[-1]<1e-12
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_optimizer_direction');run.mkdir()
    paths=['scripts/optimizer_direction.py','scripts/run_optimizer_direction.py','scripts/audit_optimizer_direction.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py',str(CONFIG.relative_to(ROOT)),'docs/literature/optimizer_direction_20261019.json'];hashes={}
    for p in paths:hashes[p]=base.sha256(ROOT/p);shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images);write(run/'CPU_smoke.json',dict(seed=2164,quadratic_norm_solver_cases=12,max_error=max(errors)))
    for name,cmd in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git.diff',['git','diff','--no-ext-diff','HEAD']),('git-status.txt',['git','status','--short'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=hashes,tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),parent_metadata_sha256=base.sha256(parent/'metadata.json'),parent_audit_sha256=base.sha256(parent/'audit.json'),
           source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-begin,
           stages={},failures=[],original_query_observations_used=False,new_method_fits=0)
    assert m['CPU_prepare_seconds']<=90;write(run/'metadata.json',m);print(run,flush=True)


def probe(model,params,x,before,initial,names,meta,data,smoke):
    # A native eval has merged LoRA. Unmerge before replacing base and adapters.
    model.train();base.restore(model,initial)
    with torch.no_grad():
        for n,p in model.named_parameters():
            if n in names:p.copy_(before[n])
    model.float();model.dtype=torch.float32;model.text_encoder.dtype=torch.float32;model.zero_grad(set_to_none=True);model.requires_grad_(False)
    for mod in model.modules():mod.training=False
    assert not torch.is_autocast_enabled('cuda')
    layers=[v for v in model.modules() if hasattr(v,'w_lora_A')];assert len(layers)==72 and all(not v.merged for v in layers)
    named=[(n,p) for n,p in model.named_parameters() if n in names];assert len(named)==145 and sum(p.numel() for _,p in named)==1476608
    for _,p in named:p.requires_grad_(True)
    snapshot={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    variants,checks=candidates(data,meta)
    if smoke:
        ids=np.array([0,5,10,15,20]);a,b,c=x[ids],x[25+ids],x[50+ids];y=np.arange(5)
    else:a,b,c=x[:25],x[25:50],x[50:75];y=np.repeat(np.arange(5),5)
    gradA=joint_gradient(model,params,a,y,named);fd={}
    if smoke:
        direction=gradA/np.linalg.norm(gradA);h=.001;values=[]
        for sign in [1,-1]:
            offset=0
            with torch.no_grad():
                for n,p in named:
                    nitems=p.numel();delta=torch.as_tensor(direction[offset:offset+nitems].reshape(p.shape),device=p.device,dtype=p.dtype)
                    p.copy_(snapshot[n].to(p.device)+sign*h*delta);offset+=nitems
            values.append(joint_loss(model,params,a,y))
        with torch.no_grad():
            for n,p in named:p.copy_(snapshot[n])
        numeric=(values[0]-values[1])/(2*h);exact=float(np.linalg.norm(gradA));err=abs(numeric-exact)
        assert err<=max(.0002,.01*exact),(numeric,exact,err)
        fd=dict(step=h,exact=exact,central=numeric,absolute_error=err)
    # Counterfactual directions are frozen before independent-image labels enter.
    gradB=joint_gradient(model,params,b,y,named);gradC=joint_gradient(model,params,c,y,named)
    unit=lambda v:v/np.linalg.norm(v)
    metrics={k:dict(B_cosine=float(unit(v)@unit(gradB)),C_cosine=float(unit(v)@unit(gradC)),
                    heldout_descent_cosine=float(.5*(unit(v)@unit(gradB)+unit(v)@unit(gradC))),A_cosine=float(unit(v)@unit(gradA))) for k,v in variants.items()}
    assert all(torch.equal(p.detach().cpu(),snapshot[n]) for n,p in model.named_parameters()) and all(p.grad is None for _,p in named)
    return dict(gradient_A=gradA,gradient_B=gradB,gradient_C=gradC),dict(metrics=metrics,checks=checks,finite_difference=fd,parameters_unchanged_after_probe=True,
              no_assigned_gradients=True,parameter_names=[n for n,_ in named],parameter_shapes=[list(p.shape) for _,p in named],manual_FP32_joint_forward=True)


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=cfg['budget']['GPU_total_seconds_including_smoke']-sum(s['elapsed_seconds'] for s in m['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed900secondGPUcapincludingallsmoke')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec=dict(status='running',completed_tasks=0,completed_fits=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h==base.sha256(run/Path(p).name)
        for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        assert base.sha256(ROOT/m['weights'])==m['weights_sha256'];clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json');images=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        out=run/(stage+'_outputs');out.mkdir();steps=4 if stage=='smoke' else 100
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for t in tasks:
                begin=time.monotonic();torch.cuda.reset_peak_memory_stats();xs=[]
                for key in t['support_keys']:
                    item=images[key];assert base.sha256(item['path'])==item['sha256']
                    with Image.open(item['path']) as image:xs.append(transform(image.convert('RGB')))
                x=torch.stack(xs).cuda();y=torch.arange(5,device='cuda').repeat_interleave(5);old=t['cached']
                assert base.sha256(old['adapters'])==old['adapters_sha256'];archive=torch.load(old['adapters'],map_location='cpu',weights_only=True)
                stock=None
                if stage=='smoke':
                    with (run/('smoke_'+t['task_id']+'_stock.log')).open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(t,clip_state)
                    base.train_support(model,params,x[:25],y,'joint',steps,t['optimizer_seed']);stock={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
                    del model,params,initial;gc.collect();torch.cuda.empty_cache();rec['completed_fits']+=1;save()
                with (run/(stage+'_'+t['task_id']+'.log')).open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(t,clip_state)
                assert state_hash(initial,names)==old['initial_adapters_sha256']
                before,after,data,meta=train_capture(model,params,x[:25],y,steps,t['optimizer_seed']);rec['completed_fits']+=1
                expected=stock if stage=='smoke' else archive['trained']
                for n in names:torch.testing.assert_close(after[n],expected[n],atol=0,rtol=0)
                assert all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                native=base.predict(model,params,torch.cat([x[:25],x[20:25]]),10).numpy()[:25]
                if stage=='full':
                    with np.load(old['output']) as z:np.testing.assert_array_equal(native,z['native_logits'][:25])
                grads,info=probe(model,params,x,before,initial,names,meta,data,stage=='smoke')
                path=out/(t['task_id']+'.npz');np.savez_compressed(path,**data,**grads,native_support_logits=native)
                row=dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],steps=steps,parameter_metadata=meta,output=str(path.relative_to(run)),output_sha256=base.sha256(path),
                         trained_adapters_replay_bitexact=True,initial_adapters_sha256=state_hash(initial,names),trained_adapters_sha256=state_hash(after,names),frozen_native_parameters_unchanged=True,
                         original_query_observations_used=False,new_method_fits=0,seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),**info)
                assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_tasks']+=1;save()
                del model,params,initial,before,after,data,meta,grads,info,x,archive,stock;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=rec['completed_tasks'],fits=rec['completed_fits'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
