"""Registered same-state, same-image train/eval gradient factor diagnosis."""
import argparse
import contextlib
from datetime import datetime, timezone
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
from run_atha_specificity import new_model, state_hash
from optimizer_direction import joint_gradient
from train_eval_gradient import set_flags, gradient, cosine, quality

ROOT = base.ROOT
CONFIG = ROOT / 'experiments/configs/train_eval_gradient.json'
def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def prepare():
    begin = time.monotonic(); cfg = read(CONFIG); parent = ROOT / cfg['parent']; pm = read(parent/'metadata.json')
    assert pm['status'] == 'completed_audited' and read(parent/'audit.json')['status'] == 'passed'
    tasks = read(parent/'tasks.json'); images = read(parent/'images.json')
    rows = {r['task_id']: r for r in map(json.loads, (parent/'full_tasks.jsonl').read_text().splitlines())}
    for t in tasks:
        row = rows[t['task_id']]; assert row['steps'] == 100 and row['trained_adapters_replay_bitexact']
        assert base.sha256(parent/row['output']) == row['output_sha256']
        t['gradient_parent'] = dict(path=str(parent/row['output']), sha256=row['output_sha256'], parameter_metadata=row['parameter_metadata'])
    for item in images.values():
        assert base.sha256(item['path']) == item['sha256']
        with Image.open(item['path']) as image: image.verify()
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_train_eval_gradient'); run.mkdir()
    paths = ['scripts/train_eval_gradient.py','scripts/run_train_eval_gradient.py','scripts/audit_train_eval_gradient.py',
             'scripts/optimizer_direction.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py',
             'experiments/configs/train_eval_gradient.json','docs/literature/train_eval_gradient_20261019.json']
    hashes = {}
    for p in paths:
        hashes[p] = base.sha256(ROOT/p); shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks); write(run/'images.json',images)
    for n,cmd in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git.diff',['git','diff','--no-ext-diff','HEAD']),('git-status.txt',['git','status','--short'])]:
        (run/n).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m = dict(status='registered',config=cfg,source_hashes=hashes,tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),
             parent_metadata_sha256=base.sha256(parent/'metadata.json'),parent_audit_sha256=base.sha256(parent/'audit.json'),
             imported_source_sha256=pm['imported_source_sha256'],source_provenance=pm['source_provenance'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],
             git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,
             prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-begin,stages={},failures=[],original_query_observations_used=False,new_fits=0)
    assert m['CPU_prepare_seconds'] <= 90; write(run/'metadata.json',m); print(run,flush=True)


def probe(model, params, x, names, data, meta, cfg, smoke):
    model.requires_grad_(False); model.zero_grad(set_to_none=True)
    named = [(n,p) for n,p in model.named_parameters() if n in names]
    assert [n for n,_ in named] == [v['name'] for v in meta]
    assert len(named) == 145 and sum(p.numel() for _,p in named) == 1476608
    offset = 0
    with torch.no_grad():
        for n,p in named:
            end = offset + p.numel(); p.copy_(torch.as_tensor(data['before'][offset:end].reshape(p.shape),device=p.device,dtype=p.dtype)); offset = end; p.requires_grad_(True)
    assert offset == len(data['before'])
    snapshot = {n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    ids = np.array([0,5,10,15,20]) if smoke else np.arange(25)
    a,b,c = x[ids],x[25+ids],x[50+ids]; y = torch.as_tensor(np.arange(5) if smoke else np.repeat(np.arange(5),5),device=x.device)
    checks = {}; vectors = {}; scores = {}; losses = {}; seeds = cfg['mask_seeds'][:2] if smoke else cfg['mask_seeds']
    assert params.visual_attn_drop_rate == params.text_attn_drop_rate == 0 and not params.use_sdr
    if smoke:
        for mode in ['native','eval_half']:
            set_flags(model,mode); v1,z1,l1 = gradient(model,params,a,y,named,seeds[0],wrapper=True)
            v2,z2,l2 = gradient(model,params,a,y,named,seeds[0]); np.testing.assert_array_equal(z1,z2); np.testing.assert_array_equal(v1,v2)
            checks[mode+'_wrapper_bitexact'] = True
    for condition in cfg['conditions']:
        set_flags(model,condition); vv=[];zz=[];ll=[]
        for seed in seeds if condition not in ['dropout_off','eval_half'] else seeds[:1]:
            v,z,l = gradient(model,params,a,y,named,seed); vv.append(v);zz.append(z);ll.append(l)
        vectors[condition] = np.stack(vv); scores[condition] = np.stack(zz); losses[condition] = ll
    # All A directions fixed before B/C labels enter any gradient evaluation.
    set_flags(model,'eval_half')
    for key,xx in [('B',b),('C',c)]:
        v,z,l = gradient(model,params,xx,y,named,seeds[0]); vectors['eval_half_'+key] = v; scores['eval_half_'+key] = z; losses['eval_half_'+key] = l
    v,z,l = gradient(model,params,a,y,named,seeds[0],readout='readout_float');vectors['eval_half_float_readout']=v; scores['eval_half_float_readout']=z;losses['eval_half_float_readout']=l
    v,z,l = gradient(model,params,a,y,named,seeds[-1]); np.testing.assert_array_equal(v,vectors['eval_half'][0]); checks['deterministic_repeat_bitexact']=True
    for n,p in model.named_parameters(): assert torch.equal(p.detach().cpu(),snapshot[n])
    model.float(); model.dtype = torch.float32; model.text_encoder.dtype = torch.float32
    for key,xx in [('A',a),('B',b),('C',c)]:
        v=joint_gradient(model,params,xx,y.cpu().numpy(),named,batch=5); vectors['eval_float_'+key]=v
        if not smoke:
            old=data['gradient_'+key];error=float(np.linalg.norm(v-old)/np.linalg.norm(old));assert error<=.0002,(key,error);checks['FP32_parent_'+key+'_relative_error']=error
    for n,p in model.named_parameters(): assert torch.equal(p.detach().cpu(),snapshot[n].to(p.dtype))
    assert all(p.grad is None for _,p in named); checks.update(parameters_unchanged=True,no_assigned_gradients=True)
    gB=vectors['eval_half_B']; gC=vectors['eval_half_C']; metrics={}
    for condition in cfg['conditions']:
        draws=vectors[condition].astype('float64');mean=draws.mean(0)
        item=dict(mean_gradient_quality=quality(mean,gB,gC),individual_quality=[quality(v,gB,gC) for v in draws],mean_gradient_norm=float(np.linalg.norm(mean)),mean_loss=float(np.mean(losses[condition])))
        if len(draws)>1:
            half=len(draws)//2;v1=draws[:half].mean(0);v2=draws[half:].mean(0)
            item.update(first_half_quality=quality(v1,gB,gC),last_half_quality=quality(v2,gB,gC),half_split_cosine=cosine(v1,v2),MC_standard_error_relative_L2=float(np.sqrt(draws.var(0,ddof=1).sum()/len(draws))/np.linalg.norm(mean)))
        metrics[condition]=item
    precision=dict(half_vs_FP32_eval_A_cosine=cosine(vectors['eval_half'][0],vectors['eval_float_A']),
                   half_vs_float_readout_A_cosine=cosine(vectors['eval_half'][0],vectors['eval_half_float_readout']),
                   FP32_A_native_heldout_quality=quality(vectors['eval_float_A'],gB,gC),
                   FP32_A_FP32_heldout_quality=quality(vectors['eval_float_A'],vectors['eval_float_B'],vectors['eval_float_C']))
    return {**vectors,**{'logits_'+k:v for k,v in scores.items()}},dict(metrics=metrics,precision=precision,checks=checks,parameter_metadata=meta,mask_seeds=seeds,losses=losses)


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full': assert m['stages']['smoke']['status']=='completed'
    remaining=cfg['budget']['GPU_total_seconds_including_smoke']-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0
    def timeout(*_): raise TimeoutError('Fixed900secondGPUcapincludingallsmoke')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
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
        out=run/(stage+'_outputs');out.mkdir()
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for t in tasks:
                begin=time.monotonic();torch.cuda.reset_peak_memory_stats();xs=[]
                for key in t['support_keys']:
                    item=images[key];assert base.sha256(item['path'])==item['sha256']
                    with Image.open(item['path']) as image:xs.append(transform(image.convert('RGB')))
                x=torch.stack(xs).cuda();old=t['gradient_parent'];assert base.sha256(old['path'])==old['sha256']
                with np.load(old['path']) as z:data={k:z[k].copy() for k in ['before','gradient_A','gradient_B','gradient_C']}
                with contextlib.redirect_stdout(open(run/(stage+'_'+t['task_id']+'_model.log'),'w')):model,params,initial,names=new_model(t,clip_state)
                archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);assert state_hash(initial,names)==state_hash(archive['initial'],names)
                arrays,info=probe(model,params,x,names,data,old['parameter_metadata'],cfg,stage=='smoke')
                path=out/(t['task_id']+'.npz');np.savez_compressed(path,**arrays)
                row=dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],output=str(path.relative_to(run)),output_sha256=base.sha256(path),
                         original_query_observations_used=False,new_fits=0,seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),**info)
                assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_tasks']+=1;save()
                del model,params,initial,names,data,x,archive,arrays,info;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=rec['completed_tasks'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
