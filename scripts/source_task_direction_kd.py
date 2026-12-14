"""Matched source episodic label/teacher/image-binding acquisition control."""
import argparse
import contextlib
import copy
from datetime import datetime,timezone
import gc
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from source_visual_relation_kd import ROOT,read,write,sha,check as check_parent,timer,new_model,encode,canonical_merge,digest_array
from resume_source_visual_relation_kd import PixelRows,clear_cpu,fit_one
from run_observer_readout_match import processed,ridge,unit

CONFIG=ROOT/'experiments/configs/source_task_direction_kd.json'


def task_numpy(feature,shots=5):
    n=5*shots;x=np.asarray(feature,dtype=np.float64);x=x/np.linalg.norm(x,axis=1,keepdims=True)
    x=x-x[:n].mean(0);x=x/np.sqrt(np.mean(np.square(x[:n]).sum(1)))
    y=np.eye(5)[np.repeat(np.arange(5),shots)]-.2
    return x[n:]@x[:n].T@np.linalg.solve(x[:n]@x[:n].T+np.eye(n),y)+.2


def task_torch(feature,shots=5):
    import torch
    n=5*shots;x=feature/feature.norm(dim=1,keepdim=True)
    x=x-x[:n].mean(0);x=x/torch.sqrt(x[:n].square().sum(1).mean())
    y=torch.eye(5,device=x.device,dtype=x.dtype)[torch.arange(5,device=x.device).repeat_interleave(shots)]-.2
    a=x[:n]@x[:n].T+torch.eye(n,device=x.device,dtype=x.dtype)
    return x[n:]@x[:n].T@torch.linalg.solve(a,y)+.2


def direction_torch(score):
    score=score-score.mean(1,keepdim=True);norm=score.norm(dim=1,keepdim=True)
    assert bool(torch_all_finite(norm)) and bool((norm>1e-12).all())
    return score/norm


def torch_all_finite(x):
    import torch
    return torch.isfinite(x).all()


def math_smoke():
    import torch
    rng=np.random.default_rng(20261029);x=rng.normal(size=(15,9));target=unit(rng.normal(size=(5,5)))
    z=torch.tensor(x,dtype=torch.float64,requires_grad=True);t=torch.tensor(target,dtype=torch.float64)
    score=task_torch(z,2);np.testing.assert_allclose(score.detach().numpy(),task_numpy(x,2),atol=1e-12,rtol=0)
    loss=(direction_torch(score)-t).square().mean();grad=torch.autograd.grad(loss,z)[0].numpy();errors=[]
    for i,j in [(0,0),(4,3),(10,2),(14,8)]:
        xp=x.copy();xm=x.copy();xp[i,j]+=1e-5;xm[i,j]-=1e-5
        f=lambda a:np.square(unit(task_numpy(a,2))-target).mean()
        fd=(f(xp)-f(xm))/2e-5;errors.append(abs(fd-grad[i,j]));assert abs(fd-grad[i,j])<1e-7
    one=task_numpy(np.r_[x[:10],x[10:11]],2)[0]
    np.testing.assert_allclose(one,task_numpy(x,2)[0],atol=1e-12,rtol=0)
    return dict(status='passed',numpy_torch_task_scores=True,finite_difference_gradient_max_error=max(errors),querybatch_independent=True)


def check(run,full=False):
    reg=read(run/'registration.json')
    for p,h in reg['source_hashes'].items():assert sha(p)==h,p
    for p,h in reg['manifest_hashes'].items():assert sha(run/p)==h,p
    if full:
        for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    return reg


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';cfg=read(CONFIG);start=time.monotonic();timer(cfg['budget']['CPU_prepare_seconds'])
    parent=ROOT/cfg['parent_run'];old=check_parent(parent,full=True)
    assert read(parent/'aggregate_audit.json')['status']=='passed'
    specs=read(parent/'source_images.json');spec=specs['train'];index=read(spec['index'])
    for i,name in enumerate(spec['class_names']):assert set(spec['array_ids'][32*i:32*(i+1)])<=set(index['class_indices'][name])
    assert len(spec['array_ids'])==2048 and len(spec['class_names'])==64
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_task_direction_kd');run.mkdir()
    for d in ['outputs','adapters','source_code']:(run/d).mkdir()
    for name in ['tasks.json','source_images.json','target_images.json']:shutil.copy2(parent/name,run/name)
    rng=np.random.default_rng(cfg['source']['schedule_seed']);prng=np.random.default_rng(cfg['source']['derangement_seed'])
    indices=[];permutations=[];targets=[];classes=[]
    with np.load(ROOT/cfg['source_teacher_run']/'source_qwen_features.npz') as z:teacher=z['train_V'].copy()
    for step in range(cfg['source']['steps']):
        cl=rng.choice(64,5,replace=False);rows=np.stack([rng.choice(np.arange(32*c,32*(c+1)),10,replace=False) for c in cl])
        ids=np.r_[rows[:,:5].reshape(-1),rows[:,5:].reshape(-1)]
        assert len(set(ids))==50
        permutation=np.concatenate([np.roll(np.arange(5*c,5*(c+1)),int(prng.integers(1,5))) for c in range(5)])
        assert np.all(permutation!=np.arange(25)) and np.array_equal(permutation//5,np.arange(25)//5)
        target=unit(task_numpy(teacher[ids])).astype(np.float32)
        for c in range(5):np.testing.assert_array_equal(target[permutation][5*c:5*(c+1)][np.argsort(permutation[5*c:5*(c+1)])],target[5*c:5*(c+1)])
        indices.append(ids);permutations.append(permutation);targets.append(target);classes.append(cl)
    np.savez_compressed(run/'source_schedule.npz',indices=np.array(indices),permutations=np.array(permutations),teacher_directions=np.array(targets),classes=np.array(classes))
    write(run/'math_smoke.json',math_smoke())
    files=[CONFIG,Path(__file__),ROOT/'scripts/analyze_source_task_direction_kd.py',ROOT/'scripts/audit_source_task_direction_kd.py',
           ROOT/'scripts/supervise_source_task_direction_kd.py',ROOT/'scripts/source_visual_relation_kd.py',ROOT/'scripts/resume_source_visual_relation_kd.py',
           ROOT/'scripts/compare_adaptation.py',ROOT/'scripts/run_observer_readout_match.py',ROOT/'scripts/run_support_seed_diagnostic.py',
           ROOT/'docs/EXPERIMENT_RULES.md',ROOT/'docs/literature/source_task_direction_kd_20261023.json']
    inputs={**old['input_hashes'],**{str(parent/p):h for p,h in old['pixel_file_hashes'].items()}}
    inputs.update({str(parent/'registration.json'):sha(parent/'registration.json'),str(parent/'aggregate_audit.json'):sha(parent/'aggregate_audit.json'),
                   str(ROOT/cfg['source_teacher_run']/'source_qwen_features.npz'):sha(ROOT/cfg['source_teacher_run']/'source_qwen_features.npz')})
    for f in files:shutil.copy2(f,run/'source_code'/f.name)
    for name,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'registration.json',dict(status='registered_before_new_model_outputs',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
          source_hashes={str(f):sha(f) for f in files},input_hashes=inputs,
          manifest_hashes={p:sha(run/p) for p in ['tasks.json','source_images.json','target_images.json','source_schedule.npz','math_smoke.json']},
          git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
          python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,extra_target_training_images=0,
          no_target_query_label_training_or_tuning=True,old_target_development=True,new_method_claim=False))
    write(run/'state.json',dict(status='registered',source_conditions_completed=[],target_fits_completed=0,failures=[],GPU_seconds=0))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)


def forward_chunks(model,params,pixels,chunk=5,checkpointed=True):
    import torch
    from torch.utils.checkpoint import checkpoint
    def fn(x):
        params.aux_container={}
        with torch.amp.autocast('cuda',dtype=torch.float16):out=model.image_encoder(x,params)
        return out.float()
    out=[]
    for lo in range(0,len(pixels),chunk):
        x=torch.from_numpy(np.array(pixels[lo:lo+chunk],copy=True)).cuda()
        out.append(checkpoint(fn,x,use_reentrant=False,preserve_rng_state=True) if checkpointed else fn(x))
    return torch.cat(out)


def encode_store(model,params,store):
    return np.concatenate([encode(model,params,store.rows(list(range(lo,min(lo+10,store.shape[0])))))
                           for lo in range(0,store.shape[0],10)])


def checkpoint_smoke(run,original,pixels,target):
    import torch
    import compare_adaptation as base
    model,params=new_model(original,20261023,['object']*5,run/'model_build.log')
    for n,p in model.named_parameters():p.requires_grad_(n.startswith('image_encoder.') and 'lora_' in n)
    good={};values=[]
    for enabled in [False,True]:
        model.zero_grad(set_to_none=True);base.set_seed(20261024)
        f=forward_chunks(model,params,pixels,chunk=2,checkpointed=enabled)
        pred=direction_torch(task_torch(f,1));loss=(pred-torch.from_numpy(target).cuda()).square().mean();loss.backward()
        g={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        if not enabled:good=g;reference=f.detach().cpu().numpy()
        else:
            np.testing.assert_array_equal(reference,f.detach().cpu().numpy())
            for n,v in g.items():torch.testing.assert_close(v,good[n],atol=1e-5,rtol=1e-4)
        values.append(float(loss.detach()))
        del f,pred,loss,g
    record=dict(status='passed',plain_checkpoint_features_bitexact=True,max_gradient_error=float(max((p.grad.detach().cpu()-good[n]).abs().max() for n,p in model.named_parameters() if p.requires_grad)),
                gradient_atol=1e-5,gradient_rtol=1e-4,losses=values)
    del model,params,good;clear_cpu();torch.cuda.empty_cache();return record


def source_fit(run,cfg,original,condition,store,schedule,smoke=False):
    import torch
    import compare_adaptation as base
    begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
    model,params=new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log');initial=base.snapshot(model)
    for n,p in model.named_parameters():p.requires_grad_(n.startswith('image_encoder.') and 'lora_' in n)
    names=[n for n,p in model.named_parameters() if p.requires_grad];assert len(names)==72
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['source']['lr'],weight_decay=cfg['source']['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',init_scale=256,growth_interval=2000)
    labels=unit(np.eye(5)[np.repeat(np.arange(5),5)]).astype(np.float32)
    base.set_seed(cfg['source']['dropout_seed']);losses=[];gradnorm=[]
    steps=cfg['budget']['source_smoke_steps_per_arm'] if smoke else cfg['source']['steps']
    for step in range(steps):
        pixels=store.rows(schedule['indices'][step]);target=labels if condition=='labels' else schedule['teacher_directions'][step]
        if condition=='within_class_shuffle':target=target[schedule['permutations'][step]]
        target=torch.from_numpy(np.array(target,copy=True)).cuda();opt.zero_grad(set_to_none=True)
        feature=forward_chunks(model,params,pixels);pred=direction_torch(task_torch(feature))
        loss=(pred-target).square().mean();assert bool(torch.isfinite(loss))
        scaler.scale(1000*loss).backward();scaler.unscale_(opt)
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad)
        gn=float(torch.stack([p.grad.float().square().sum() for p in model.parameters() if p.requires_grad]).sum().sqrt())
        scaler.step(opt);scaler.update();losses.append(float(loss.detach()));gradnorm.append(gn)
        del pixels,target,feature,pred,loss;params.aux_container={}
        if not smoke and (step+1)%128==0:
            write(run/f'source_{condition}_progress.json',dict(steps=step+1,planned=steps,loss=losses[-1],seconds=time.monotonic()-begin))
            print(dict(stage='source',condition=condition,steps=step+1,planned=steps),flush=True)
    trained=base.snapshot(model)
    for n in initial:
        if n not in names:torch.testing.assert_close(trained[n],initial[n],rtol=0,atol=0)
    assert any(not torch.equal(initial[n],trained[n]) for n in names if n.endswith('lora_B'))
    merged,deltas=canonical_merge(original,model)
    first=store.rows(list(range(10)));oldfeature=encode(model,params,first)
    fresh,fp=new_model(merged,0,['object']*5,run/'model_build.log');np.testing.assert_array_equal(oldfeature,encode(fresh,fp,first))
    del fresh,fp,first;clear_cpu();torch.cuda.empty_cache()
    record=dict(condition=condition,steps=steps,losses=losses,gradient_norms=gradnorm,trainable_names=names,frozen_parameters_exact=True,
                merged_feature_bitexact=True,source_query_label_targets_used=condition=='labels',source_support_labels_used=True,
                source_query_class_labels_used_for_task_sampling=True,source_query_class_labels_used_for_control_permutation=condition=='within_class_shuffle',
                target_images_passed=False,checkpointed_chunks=5,delta_records=deltas,runtime_seconds=time.monotonic()-begin,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if not smoke:
        torch.save({n:trained[n] for n in names},run/f'source_{condition}_adapter.pt');torch.save(merged,run/f'source_{condition}_canonical.pt')
        parent=ROOT/cfg['parent_run'];features={}
        for sp in ['train','validation']:
            pixelstore=PixelRows(parent/f'{sp}_pixels.npy');features[sp]=encode_store(model,params,pixelstore);pixelstore.close()
        np.savez_compressed(run/f'source_{condition}_features.npz',**features)
        record['output_hashes']={p.name:sha(p) for p in [run/f'source_{condition}_adapter.pt',run/f'source_{condition}_canonical.pt',run/f'source_{condition}_features.npz']}
        record['runtime_seconds']=time.monotonic()-begin;write(run/f'source_{condition}_record.json',record)
        del features
    del model,params,initial,trained,opt,scaler;clear_cpu();torch.cuda.empty_cache()
    return merged,record


def gpu(run):
    import torch
    import compare_adaptation as base
    cfg=check(run,full=True)['config'];state=read(run/'state.json');assert state['status']=='registered'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(cfg['budget']['GPU_physical_index']) and torch.cuda.is_available()
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info();assert free>=cfg['budget']['minimum_free_GiB']*1024**3,free
    (run/'gpu_pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (run/'nvidia_smi_start.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    write(run/'environment.json',dict(command=[sys.executable,*sys.argv],python=sys.version,torch=torch.__version__,CUDA=torch.version.cuda,
          GPU=torch.cuda.get_device_name(),visible=os.environ['CUDA_VISIBLE_DEVICES'],initial_free_bytes=free,matmul_tf32=False,cudnn_tf32=True))
    parent=ROOT/cfg['parent_run'];old=read(parent/'registration.json')['config'];original=torch.jit.load(str(ROOT/old['weights']),map_location='cpu').state_dict()
    store=PixelRows(parent/'train_pixels.npy');targetstore=PixelRows(parent/'target_pixels.npy');images=read(run/'target_images.json');tasks=read(run/'tasks.json')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    start=time.monotonic();timer(cfg['budget']['GPU_total_seconds']);state['status']='smoke_running';write(run/'state.json',state)
    model,params=new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log');first=store.rows(list(range(10)))
    f=encode(model,params,first)
    with np.load(ROOT/old['source_run']/'source_features.npz') as z:np.testing.assert_array_equal(f,z['train_X'][:10])
    np.testing.assert_array_equal(f,encode(model,params,first));del model,params,first,f;clear_cpu();torch.cuda.empty_cache()
    ids=schedule['indices'][0][[0,5,10,15,20,25,30,35,40,45]]
    with np.load(ROOT/cfg['source_teacher_run']/'source_qwen_features.npz') as z:ct=unit(task_numpy(z['train_V'][ids],1)).astype(np.float32)
    cp=checkpoint_smoke(run,original,store.rows(ids),ct);smokes=[]
    for condition in cfg['source']['conditions']:
        _,rec=source_fit(run,cfg,original,condition,store,schedule,smoke=True);smokes.append(rec)
    del _;clear_cpu()
    replay=[]
    for task in [t for t in tasks if t['episode_id']==0]:
        pixels=targetstore.rows([images[k]['row'] for k in task['image_keys']]);rec=fit_one(run,task,'baseline_replay',original,pixels,cfg)
        with np.load(run/rec['output']) as z,np.load(task['cached']['output']) as oldz:
            for k,ok in [('frozen_features','frozen_F'),('initial_logits','initial_logits'),('joint_logits','native_logits'),('joint_features','adapted_F')]:np.testing.assert_array_equal(z[k],oldz[ok])
        replay.append(dict(task_id=task['task_id'],steps=100,all_four_outputs_bitexact=True,runtime_seconds=rec['runtime_seconds']))
        del pixels
    write(run/'gpu_smoke.json',dict(status='passed',source_features_bitexact=True,checkpoint=cp,source_smokes=smokes,baseline_replays=replay,seconds=time.monotonic()-start))
    merged={};state['status']='source_running';write(run/'state.json',state)
    for condition in cfg['source']['conditions']:
        merged[condition],_=source_fit(run,cfg,original,condition,store,schedule)
        state['source_conditions_completed'].append(condition);state['GPU_seconds']=time.monotonic()-start;write(run/'state.json',state)
    store.close();records=[];state['status']='target_running';write(run/'state.json',state)
    for task in tasks:
        pixels=targetstore.rows([images[k]['row'] for k in task['image_keys']])
        for k,x in zip(task['image_keys'],pixels):assert digest_array(x)==images[k]['pixel_sha256']
        for condition in cfg['source']['conditions']:
            rec=fit_one(run,task,condition,merged[condition],pixels,cfg)
            rec.update(technical_resume=False,implementation='Reused unchanged bounded-reader fit_one;new registered source-task control.')
            records.append(rec);write(run/'target_records.json',records)
            state.update(target_fits_completed=len(records),GPU_seconds=time.monotonic()-start);write(run/'state.json',state)
            if len(records)%12==0:print(dict(stage='target',fits=len(records),planned=240,task=task['task_id']),flush=True)
        del pixels;clear_cpu()
    targetstore.close();state.update(status='gpu_complete',GPU_seconds=time.monotonic()-start,no_active_GPU_job=True);write(run/'state.json',state)
    signal.setitimer(signal.ITIMER_REAL,0);print(dict(status='gpu_complete',seconds=state['GPU_seconds']),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','gpu']);parser.add_argument('--run');args=parser.parse_args()
    if args.stage=='prepare':prepare();return
    run=ROOT/args.run
    try:gpu(run)
    except BaseException as exc:
        state=read(run/'state.json');state.update(status='gpu_failed',no_active_GPU_job=True)
        state['failures'].append(dict(type=type(exc).__name__,message=str(exc),UTC=datetime.now(timezone.utc).isoformat()));write(run/'state.json',state);raise


if __name__=='__main__':main()
