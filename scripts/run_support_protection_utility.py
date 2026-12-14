"""Support-only CE derivative; evaluate fixed projection using cached query VJP."""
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
from support_protection_utility import probe
from relation_weight_geometry import unpack,recover

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/support_protection_utility.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def timer(s):
    def stop(*_):raise TimeoutError('Fixedstagebudget')
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.setitimer(signal.ITIMER_REAL,s)
def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
    assert base.sha256(ROOT/m['weights'])==m['weights_sha256']
def prepare():
    started=time.monotonic();timer(45);cfg=read(CONFIG);parent=ROOT/cfg['query_run'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed' and not read(parent/'summary.json')['teacher_B_utility_gate_passed'];tasks=read(parent/'tasks.json');rr={r['task_id']:r for r in rows(parent/'full_records.jsonl')};imagesource=read(parent/'images.json');images={};values={};parents=[parent/p for p in ['metadata.json','audit.json','summary.json','tasks.json','full_records.jsonl','images.json']]
    for t in tasks:
        tid=t['task_id'];r=rr[tid];p=parent/r['path'];assert base.sha256(p)==r['sha256'];parents.append(p);t['query_evaluation']=dict(path=str(p),sha256=r['sha256'],parameter_metadata=r['parameter_metadata'])
        with np.load(p) as z:values[tid+'__text']=z['text'].copy()
        p=Path(t['support_VJP']['path']);assert base.sha256(p)==t['support_VJP']['sha256'];parents.append(p)
        with np.load(p) as z:values[tid+'__raw']=z['raw'].copy()
        assert base.sha256(t['cached']['adapters'])==t['cached']['adapters_sha256'];parents.append(Path(t['cached']['adapters']))
        for key in t['image_keys'][:25]:
            row=imagesource[key];assert base.sha256(row['path'])==row['sha256']
            with Image.open(row['path']) as im:im.verify()
            images[key]=row
    paths=['scripts/run_support_protection_utility.py','scripts/support_protection_utility.py','scripts/audit_support_protection_utility.py','scripts/relation_teacher_signal_utility_native.py','scripts/relation_weight_geometry.py','scripts/relation_interaction_vjp_exact.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py','scripts/train_eval_gradient.py','scripts/relation_head_visibility.py','experiments/configs/support_protection_utility.json','docs/literature/support_protection_utility_20261020.json','docs/EXPERIMENT_RULES.md'];run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_protection_utility');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images);np.savez(run/'gpu_support_inputs.npz',**values)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json','gpu_support_inputs.npz']},source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv],stages={},failures=[]));signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)
def execute(run,stage):
    m=read(run/'metadata.json');assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=180-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0;timer(remaining);started=time.monotonic();rec=dict(status='running',completed_states=0,new_states=0,reused_smoke_states=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3;rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']));clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform);images=read(run/'images.json');tasks=read(run/'tasks.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        reuse={r['task_id']:r for r in rows(run/'smoke_records.jsonl')} if stage=='full' else {};out=run/f'{stage}_outputs';out.mkdir();inputs=np.load(run/'gpu_support_inputs.npz')
        with (run/f'{stage}_records.jsonl').open('x') as stream:
            for t in tasks:
                tid=t['task_id']
                if tid in reuse:
                    stream.write(json.dumps({**reuse[tid],'reused_smoke':True})+'\n');stream.flush();rec['completed_states']+=1;rec['reused_smoke_states']+=1;save();continue
                begin=time.monotonic();xx=[]
                for key in t['image_keys'][:25]:
                    row=images[key];assert base.sha256(row['path'])==row['sha256']
                    with Image.open(row['path']) as im:xx.append(transform(im.convert('RGB')))
                x=torch.stack(xx).cuda();torch.cuda.reset_peak_memory_stats()
                with (run/f'{stage}_{tid}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(t,clip_state)
                assert state_hash(initial,names)==t['cached']['initial_adapters_sha256'];archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);wanted=archive['trained']
                with torch.no_grad():
                    for n,p in model.named_parameters():
                        if n in names:p.copy_(wanted[n])
                assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==state_hash(wanted,names);arrays,info=probe(model,params,x,inputs[tid+'__text'],inputs[tid+'__raw'],stage=='smoke');assert info['parameter_metadata']==t['support_VJP']['parameter_metadata'];p=out/f'{tid}.npz';np.savez(p,**arrays);torch.cuda.synchronize();row=dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],path=str(p.relative_to(run)),sha256=base.sha256(p),checkpoint_state_sha256=state_hash(wanted,names),support_rows=list(range(25)),query_rows_used=[],steps=0,seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),**info);assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_states']+=1;rec['new_states']+=1;save();del model,params,initial,arrays,x,archive;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,states=rec['completed_states'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
def stat(cfg,tasks,values):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(83810).integers(2,size=(4000,4,2));boot=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4
    return dict(mean=float(a.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def summarize(run):
    started=time.monotonic();timer(45);m=read(run/'metadata.json');assert m['status']=='full_completed';check(run,m);cfg=m['config'];tasks=read(run/'tasks.json');rr={r['task_id']:r for r in rows(run/'full_records.jsonl')};episodes=[];old={r['task_id']:r for r in read(ROOT/cfg['query_run']/'summary.json')['episodes']}
    for t in tasks:
        tid=t['task_id'];r=rr[tid];meta=r['parameter_metadata'];state=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)['trained']
        with np.load(run/r['path']) as z:hv=z['parameter_support_gradient'].copy()
        with np.load(t['query_evaluation']['path']) as z:qv=z['parameter_query_gradient'].copy()
        with np.load(t['support_VJP']['path']) as z:cv=(z['parameter_plus']+z['parameter_minus'])/2
        h=unpack(hv,meta);q=unpack(qv,meta);c=unpack(cv,meta);vectors=[[],[],[]];max_error=0.
        for item in meta:
            if not item['name'].endswith('w_lora_A'):continue
            prefix=item['name'][:-len('w_lora_A')];ak=prefix+'w_lora_A';bk=prefix+'w_lora_B';a=state[ak].numpy().astype(np.float64);b=state[bk].numpy().astype(np.float64)
            for j,g in enumerate([h,q,c]):
                v=recover(a,b,g[ak],g[bk]);err=float(np.sqrt(v['reconstruction_error_squared']/max(v['factor_gradient_norm_squared'],1e-30)));max_error=max(max_error,err);vectors[j].extend([v['E'].reshape(-1),v['F'].reshape(-1)])
        assert max_error<=2e-4;hw,qw,cw=[np.concatenate(v) for v in vectors];hn=float(np.linalg.norm(hw));qn=float(np.linalg.norm(qw));cn=float(np.linalg.norm(cw));hc=float(hw@cw);hq=float(hw@qw);cq=float(cw@qw);alpha=min(0.,hc)/(hn*hn);safe=cw-alpha*hw;sn=float(np.linalg.norm(safe));assert sn>1e-12;hs=float(hw@safe);sq=float(safe@qw);assert hs>=-1e-10*hn*sn;raw_cos=cq/(cn*qn);safe_cos=sq/(sn*qn);assert abs(raw_cos-old[tid]['alignment']['C']['cosine'])<1e-10;loss=raw_cos-safe_cos;metrics=dict(CE_query_cosine=hq/(hn*qn),C_query_cosine=raw_cos,safeC_query_cosine=safe_cos,C_CE_cosine=hc/(hn*cn),alignment_loss=loss,C_query_inner_product=cq,safeC_query_inner_product=sq,CE_query_inner_product=hq,C_CE_inner_product=hc,safeC_CE_inner_product=hs,CE_norm=hn,C_norm=cn,safeC_norm=sn,query_norm=qn,projection_alpha=alpha,active_projection=hc<0,joint_failure=hc<0 and hq<0 and loss>0)
        episodes.append(dict(task_id=tid,dataset=t['dataset'],metrics=metrics,max_layer_factor_reconstruction_relative_error=max_error))
    metrics={name:stat(cfg,tasks,{r['task_id']:r['metrics'][name] for r in episodes}) for name in ['CE_query_cosine','C_query_cosine','safeC_query_cosine','C_CE_cosine','alignment_loss']};count=sum(r['metrics']['joint_failure'] for r in episodes);loss=metrics['alignment_loss'];gates=dict(six_joint_failures=count>=6,mean_loss_at_least_point02=loss['mean']>=.02,three_positive_domains=sum(v>0 for v in loss['by_dataset'].values())>=3,loss_CI95_lower_positive=loss['CI95'][0]>0,all_numeric_and_projection_checks=True);result=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),metrics=metrics,joint_failure_tasks=count,gates=gates,mechanism_gate_passed=all(gates.values()),episodes=episodes);write(run/'summary.json',result);m['status']='computed_pending_audit';m['CPU_summary_seconds']=time.monotonic()-started;m['summary_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summarize(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
