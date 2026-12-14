"""Check whether loss scaling recovers gradients without changing FP16 predictions."""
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
import torch.nn.functional as F
import compare_adaptation as base
from run_atha_specificity import new_model
from train_eval_gradient import logits,set_flags,cosine,quality

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/gradient_loss_scaling.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
    tasks=read(parent/'tasks.json');images=read(parent/'images.json');rows={x['task_id']:x for x in map(json.loads,(parent/'full_tasks.jsonl').read_text().splitlines())}
    for t in tasks:
        row=rows[t['task_id']];t['factor_parent']=dict(path=str(parent/row['output']),sha256=row['output_sha256']);assert base.sha256(t['factor_parent']['path'])==t['factor_parent']['sha256']
    for item in images.values():
        assert base.sha256(item['path'])==item['sha256']
        with Image.open(item['path']) as im:im.verify()
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_gradient_loss_scaling');run.mkdir()
    paths=['scripts/run_gradient_loss_scaling.py','scripts/audit_gradient_loss_scaling.py','scripts/audit_train_eval_gradient.py','scripts/train_eval_gradient.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py','experiments/configs/gradient_loss_scaling.json'];hashes={}
    for p in paths:hashes[p]=base.sha256(ROOT/p);shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images)
    for n,cmd in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git.diff',['git','diff','--no-ext-diff','HEAD']),('git-status.txt',['git','status','--short'])]:(run/n).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=hashes,tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),parent_metadata_sha256=base.sha256(parent/'metadata.json'),parent_audit_sha256=base.sha256(parent/'audit.json'),
           source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-begin,stages={},failures=[],new_fits=0,original_query_observations_used=False)
    assert m['CPU_prepare_seconds']<=60;write(run/'metadata.json',m);print(run,flush=True)


def grad(model,params,x,y,named,scale,full=False):
    z=logits(model,params,x,'full' if full else 'half');loss=F.cross_entropy(z,y)
    values=torch.autograd.grad(loss.float()*scale,[p for _,p in named])
    vector=np.concatenate([(v.detach().float()/scale).cpu().numpy().ravel() for v in values]);assert np.isfinite(vector).all()
    return vector,z.detach().float().cpu().numpy(),float(loss.detach())


def execute(run,stage):
    begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=180-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed180secondGPUcapincludingallsmoke')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-begin;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h==base.sha256(run/Path(p).name)
        for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        assert base.sha256(ROOT/m['weights'])==m['weights_sha256'];cs=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json');images=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        out=run/(stage+'_outputs');out.mkdir()
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for t in tasks:
                start=time.monotonic();torch.cuda.reset_peak_memory_stats();xs=[]
                keys=[t['support_keys'][i] for i in ([0,5,10,15,20] if stage=='smoke' else range(25))]
                for key in keys:
                    item=images[key];assert base.sha256(item['path'])==item['sha256']
                    with Image.open(item['path']) as im:xs.append(transform(im.convert('RGB')))
                x=torch.stack(xs).cuda();y=torch.arange(5,device='cuda') if stage=='smoke' else torch.arange(5,device='cuda').repeat_interleave(5)
                old=t['gradient_parent'];assert base.sha256(old['path'])==old['sha256']
                with np.load(old['path']) as z:before=z['before'].copy()
                with contextlib.redirect_stdout(open(run/(stage+'_'+t['task_id']+'_model.log'),'w')):model,params,initial,names=new_model(t,cs)
                model.requires_grad_(False);model.zero_grad(set_to_none=True);named=[(n,p) for n,p in model.named_parameters() if n in names];assert [n for n,_ in named]==[v['name'] for v in old['parameter_metadata']]
                offset=0
                with torch.no_grad():
                    for n,p in named:
                        end=offset+p.numel();p.copy_(torch.as_tensor(before[offset:end].reshape(p.shape),dtype=p.dtype,device=p.device));offset=end;p.requires_grad_(True)
                set_flags(model,'eval_half');snapshot={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
                raw,z1,l1=grad(model,params,x,y,named,1);scaled,z2,l2=grad(model,params,x,y,named,cfg['fixed_scale']);np.testing.assert_array_equal(z1,z2);assert l1==l2
                arrays=dict(raw=raw,scaled=scaled,logits=z1);checks=dict(forward_bitexact_across_scales=True)
                if stage=='smoke':
                    model.float();model.dtype=torch.float32;model.text_encoder.dtype=torch.float32
                    ref,_,_=grad(model,params,x,y,named,1,True);ref_scaled,_,_=grad(model,params,x,y,named,cfg['fixed_scale'],True)
                    error=float(np.linalg.norm(ref_scaled-ref)/np.linalg.norm(ref));assert error<=1e-6;checks['FP32_scale_invariance_relative_error']=error
                    arrays.update(reference=ref,reference_scaled=ref_scaled)
                else:
                    fp=t['factor_parent'];assert base.sha256(fp['path'])==fp['sha256']
                    with np.load(fp['path']) as z:
                        np.testing.assert_array_equal(raw,z['eval_half'][0]);ref=z['eval_float_A'].copy();arrays.update(reference=ref,reference_B=z['eval_float_B'],reference_C=z['eval_float_C'])
                    checks['native_parent_gradient_bitexact']=True
                for n,p in model.named_parameters():assert torch.equal(p.detach().cpu(),snapshot[n].to(p.dtype))
                assert all(p.grad is None for _,p in named);checks.update(parameters_unchanged=True,no_assigned_gradients=True)
                metric=dict(raw_reference_cosine=cosine(raw,ref),scaled_reference_cosine=cosine(scaled,ref),raw_relative_L2_error=float(np.linalg.norm(raw-ref)/np.linalg.norm(ref)),scaled_relative_L2_error=float(np.linalg.norm(scaled-ref)/np.linalg.norm(ref)),raw_zero_fraction=float(np.mean(raw==0)),scaled_zero_fraction=float(np.mean(scaled==0)))
                if stage=='full':metric.update(raw_heldout_quality=quality(raw,arrays['reference_B'],arrays['reference_C']),scaled_heldout_quality=quality(scaled,arrays['reference_B'],arrays['reference_C']))
                path=out/(t['task_id']+'.npz');np.savez_compressed(path,**arrays)
                row=dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],output=str(path.relative_to(run)),output_sha256=base.sha256(path),checks=checks,metrics=metric,parameter_metadata=old['parameter_metadata'],new_fits=0,original_query_observations_used=False,seconds=time.monotonic()-start,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_tasks']+=1;save()
                del model,params,initial,named,x,before,raw,scaled,ref,arrays,snapshot;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=rec['completed_tasks'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
