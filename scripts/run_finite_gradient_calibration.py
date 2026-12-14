"""Register all support directions before any new finite query outcomes."""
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
from run_relation_teacher_signal_utility_native import read,write,rows,timer,check
from finite_gradient_calibration import probe

ROOT=base.ROOT
CONFIG=ROOT/'experiments/configs/finite_gradient_calibration.json'


def prepare():
    start=time.monotonic();timer(90);cfg=read(CONFIG);parent=ROOT/cfg['query_run'];support=ROOT/cfg['support_run'];pm=read(parent/'metadata.json')
    for p in [parent,support]:assert read(p/'metadata.json')['status']=='completed_audited' and read(p/'audit.json')['status']=='passed'
    tasks=read(support/'tasks.json');images=read(parent/'images.json');hr={r['task_id']:r for r in rows(support/'full_records.jsonl')};parents=[p/f for p in [parent,support] for f in ['tasks.json','full_records.jsonl','metadata.json','audit.json','summary.json']];parents.append(parent/'images.json');values={}
    for t in tasks:
        tid=t['task_id'];h=support/hr[tid]['path'];q=Path(t['query_evaluation']['path']);b=Path(t['support_VJP']['path'])
        assert base.sha256(h)==hr[tid]['sha256'];assert base.sha256(q)==t['query_evaluation']['sha256'];assert base.sha256(b)==t['support_VJP']['sha256'];assert hr[tid]['parameter_metadata']==t['query_evaluation']['parameter_metadata']==t['support_VJP']['parameter_metadata']
        t['H_source']=dict(path=str(h),sha256=base.sha256(h));parents.extend([h,q,b,Path(t['cached']['adapters'])]);assert base.sha256(t['cached']['adapters'])==t['cached']['adapters_sha256']
        with np.load(h) as z:hv=z['parameter_support_gradient'].copy()
        with np.load(b) as z:cv=(z['parameter_plus']+z['parameter_minus'])/2;bv=(z['parameter_plus']-z['parameter_minus'])/2
        v=np.stack([hv,cv,bv]).astype(np.float64);v/=np.linalg.norm(v,axis=1,keepdims=True);assert np.isfinite(v).all();values[tid]=v
    assert len(tasks)==8 and len(images)==792
    for im in images.values():
        assert base.sha256(im['path'])==im['sha256']
        with Image.open(im['path']) as img:img.verify()
    paths=['scripts/run_finite_gradient_calibration.py','scripts/finite_gradient_calibration.py','scripts/audit_finite_gradient_calibration.py','scripts/run_relation_teacher_signal_utility_native.py','scripts/relation_teacher_signal_utility_native.py','scripts/relation_interaction_vjp_exact.py','scripts/relation_head_visibility.py','scripts/train_eval_gradient.py','scripts/run_atha_specificity.py','scripts/compare_adaptation.py','experiments/configs/finite_gradient_calibration.json','docs/literature/finite_gradient_calibration_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_finite_gradient_calibration');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images);np.savez(run/'locked_support_directions.npz',**values)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json','locked_support_directions.npz']},source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],stages={},failures=[]));signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def execute(run,stage):
    m=read(run/'metadata.json');assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=600-sum(s['elapsed_seconds'] for s in m['stages'].values());assert remaining>0;timer(remaining);start=time.monotonic();rec=dict(status='running',completed_tasks=0,new_tasks=0,reused_smoke=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3;rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']));clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform);tasks=read(run/'tasks.json');images=read(run/'images.json');directions=np.load(run/'locked_support_directions.npz')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        reused={r['task_id']:r for r in rows(run/'smoke_records.jsonl')} if stage=='full' else {};out=run/f'{stage}_outputs';out.mkdir()
        with (run/f'{stage}_records.jsonl').open('x') as stream:
            for t in tasks:
                tid=t['task_id']
                if tid in reused:
                    stream.write(json.dumps({**reused[tid],'reused_smoke':True})+'\n');stream.flush();rec['completed_tasks']+=1;rec['reused_smoke']+=1;save();continue
                begun=time.monotonic();xx=[]
                for key in t['image_keys']:
                    im=images[key];assert base.sha256(im['path'])==im['sha256']
                    with Image.open(im['path']) as image:xx.append(transform(image.convert('RGB')))
                x=torch.stack(xx).cuda();torch.cuda.reset_peak_memory_stats()
                with (run/f'{stage}_{tid}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(t,clip_state)
                assert state_hash(initial,names)==t['cached']['initial_adapters_sha256'];wanted=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)['trained']
                with torch.no_grad():
                    for n,p in model.named_parameters():
                        if n in names:p.copy_(wanted[n])
                assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==state_hash(wanted,names)
                with np.load(t['query_evaluation']['path']) as z:text=z['text'].copy();expected=z['raw'].copy()
                arrays,info=probe(model,params,x,text,expected,directions[tid],m['config']['relative_radii'],stage=='smoke');assert info['parameter_metadata']==t['query_evaluation']['parameter_metadata'];p=out/f'{tid}.npz';np.savez(p,**arrays);torch.cuda.synchronize();row=dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],path=str(p.relative_to(run)),sha256=base.sha256(p),checkpoint_state_sha256=state_hash(wanted,names),query_rows=list(range(25,100)),support_only_directions=True,seconds=time.monotonic()-begun,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),**info);assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_tasks']+=1;rec['new_tasks']+=1;save();del model,params,initial,arrays,x,wanted;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=rec['completed_tasks'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def loss(raw,text):
    v=raw[25:].astype(np.float64);v/=np.linalg.norm(v,axis=1,keepdims=True);z=4*v@text.astype(np.float64).T;y=np.repeat(np.arange(5),15);a=z.max(1);return float(np.mean(a+np.log(np.exp(z-a[:,None]).sum(1))-z[np.arange(75),y]))


def compute(run):
    m=read(run/'metadata.json');cfg=m['config'];rr={r['task_id']:r for r in rows(run/'full_records.jsonl')};cases=[]
    for t in read(run/'tasks.json'):
        r=rr[t['task_id']]
        with np.load(run/r['path']) as z, np.load(t['query_evaluation']['path']) as q:
            for precision in ['native','fp32']:
                g=q['parameter_query_gradient'] if precision=='native' else z['fp32_parameter_query_gradient'];gn=float(np.linalg.norm(g));l0=loss(z[precision+'_raw_zero'],z['text'])
                for j,name in enumerate(['H','C','B']):
                    pred=float(g@z['directions'][j]);pc=pred/gn
                    for k,relative in enumerate(cfg['relative_radii']):
                        h=relative*r['factor_norm'];lp=loss(z[precision+'_raw_plus'][j,k],z['text']);lm=loss(z[precision+'_raw_minus'][j,k],z['text']);central=(lp-lm)/(2*h);descent=(lm-l0)/h
                        cases.append(dict(task_id=t['task_id'],dataset=t['dataset'],precision=precision,direction=name,relative_radius=relative,h=h,query_gradient_norm=gn,loss_zero=l0,loss_plus=lp,loss_minus=lm,predicted_slope=pred,predicted_cosine=pc,central_slope=central,central_normalized_error=abs(central-pred)/gn,descent_slope=descent,descent_normalized_error=abs(descent+pred)/gn,even_response=(lp+lm-2*l0)/(2*h*gn),eligible=abs(pc)>=.02,central_sign_correct=bool(np.sign(central)==np.sign(pred)),descent_sign_correct=bool(np.sign(descent)==np.sign(-pred))))
    groups={}
    for precision in ['native','fp32']:
        groups[precision]={}
        for radius in cfg['relative_radii']:
            group=[c for c in cases if c['precision']==precision and c['relative_radius']==radius];eligible=[c for c in group if c['eligible']];metrics={}
            for kind in ['central','descent']:
                e=[c[kind+'_normalized_error'] for c in group];agreement=float(np.mean([c[kind+'_sign_correct'] for c in eligible])) if eligible else 0.;med=float(np.median(e));p90=float(np.quantile(e,.9));gates=dict(median_error_at_most_point02=med<=.02,p90_error_at_most_point1=p90<=.1,at_least8_eligible=len(eligible)>=8,sign_agreement_at_least_point8=agreement>=.8)
                metrics[kind]=dict(cases=len(group),eligible=len(eligible),median_normalized_error=med,p90_normalized_error=p90,sign_agreement=agreement,gates=gates,passed=all(gates.values()))
            metrics['mean_abs_even_response']=float(np.mean([abs(c['even_response']) for c in group]));groups[precision][str(radius)]=metrics
    return dict(status='pending_independent_audit',groups=groups,native_central_calibration_passed=all(v['central']['passed'] for v in groups['native'].values()),native_finite_descent_passed=all(v['descent']['passed'] for v in groups['native'].values()),fp32_central_calibration_passed=all(v['central']['passed'] for v in groups['fp32'].values()),fp32_finite_descent_passed=all(v['descent']['passed'] for v in groups['fp32'].values()),cases=cases)


def summarize(run):
    start=time.monotonic();timer(90);m=read(run/'metadata.json');assert m['status']=='full_completed';check(run,m);s=compute(run);write(run/'summary.json',s);m.update(status='computed_pending_audit',CPU_summary_seconds=time.monotonic()-start,summary_command=[sys.executable,*sys.argv]);write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:v for k,v in s.items() if k!='cases'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summarize(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
