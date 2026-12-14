"""Fixed support objective diagnostic, using locked joint100 encoder outputs."""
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
from balanced_predictive_objective import local,probe,metric,aggregate

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/balanced_predictive_objective.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def timer(s):
    def stop(*_):raise TimeoutError('Registered stage resource cap')
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.setitimer(signal.ITIMER_REAL,s)
def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
    assert base.sha256(ROOT/m['weights'])==m['weights_sha256']


def prepare():
    begin=time.monotonic();timer(90);torch.set_num_threads(2)
    cfg=read(CONFIG);parent=ROOT/cfg['source_run'];pm=read(parent/'metadata.json')
    assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
    tasks=read(parent/'tasks.json');images=read(parent/'images.json');values={};losses={}
    assert len(tasks)==8 and {t['dataset'] for t in tasks}==set(cfg['datasets'])
    parents=[parent/p for p in ['metadata.json','audit.json','tasks.json','images.json','inputs.npz']]
    with np.load(parent/'inputs.npz') as old:
        for t in tasks:
            tid=t['task_id'];d={k:old[tid+'__'+k].copy() for k in ['support_raw','query_raw','text']}
            ll,gg,scores=local(d['support_raw'],d['query_raw'],d['text']);losses[tid]=ll
            np.testing.assert_allclose(gg['native_CE'],old[tid+'__support_raw_gradient'],atol=1e-14,rtol=1e-10)
            for k,v in d.items():values[tid+'__'+k]=v
            for k,v in gg.items():values[tid+'__gradient_'+k]=v
            parents.extend([Path(t['locus_control'][k]) for k in ['support_path','query_path']]);parents.append(Path(t['cached']['adapters']))
            for k in ['support','query']:assert base.sha256(t['locus_control'][k+'_path'])==t['locus_control'][k+'_sha256']
            assert base.sha256(t['cached']['adapters'])==t['cached']['adapters_sha256']
    for row in images.values():
        assert base.sha256(row['path'])==row['sha256']
        with Image.open(row['path']) as im:im.verify()
    paths=['scripts/balanced_predictive_objective.py','scripts/run_balanced_predictive_objective.py','scripts/audit_balanced_predictive_objective.py',
           'scripts/compare_adaptation.py','scripts/run_atha_specificity.py','scripts/atha_specificity.py','scripts/train_eval_gradient.py',
           'scripts/relation_interaction_vjp_exact.py','scripts/relation_head_visibility.py','scripts/relation_teacher_signal_utility_native.py',
           'experiments/configs/balanced_predictive_objective.json','docs/literature/balanced_predictive_objective_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_balanced_predictive_objective');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images);write(run/'local_losses.json',losses);np.savez(run/'inputs.npz',**values)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                     ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    m=dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},
           artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json','local_losses.json','inputs.npz']},
           source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,
           CUDA_build=torch.version.cuda,CPU_prepare_seconds=time.monotonic()-begin,prepare_command=[sys.executable,*sys.argv],stages={},failures=[])
    write(run/'metadata.json',m);print(json.dumps(dict(run=str(run),CPU_prepare_seconds=m['CPU_prepare_seconds'])),flush=True)


def execute(run,stage):
    begin=time.monotonic();m=read(run/'metadata.json');assert stage not in m['stages']
    assert read(run/'local_audit.json')['status']=='passed'
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=600-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0
    timer(min(120,remaining) if stage=='smoke' else remaining)
    rec=dict(status='running',command=[sys.executable,*sys.argv],completed_tasks=0,new_tasks=0);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-begin;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict();tasks=read(run/'tasks.json');images=read(run/'images.json')
        if stage=='smoke':tasks=tasks[:1]
        previous={r['task_id']:r for r in rows(run/'smoke_records.jsonl')} if stage=='full' else {}
        out=run/(stage+'_outputs');out.mkdir();inputs=np.load(run/'inputs.npz')
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False)
        with (run/(stage+'_records.jsonl')).open('x') as stream:
            for t in tasks:
                tid=t['task_id']
                if tid in previous:
                    r=dict(previous[tid],reused_smoke=True);assert base.sha256(run/r['path'])==r['sha256']
                    stream.write(json.dumps(r)+'\n');stream.flush();rec['completed_tasks']+=1;save();continue
                started=time.monotonic();torch.cuda.reset_peak_memory_stats();xx=[]
                for key in t['image_keys']:
                    row=images[key];assert base.sha256(row['path'])==row['sha256']
                    with Image.open(row['path']) as im:im.load();xx.append(transform(im.convert('RGB')))
                x=torch.stack(xx).cuda()
                with (run/(stage+'_'+tid+'.log')).open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(t,state)
                assert state_hash(initial,names)==t['cached']['initial_adapters_sha256'];del initial
                archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);trained=archive['trained'];assert state_hash(trained,names)==t['cached']['trained_adapters_sha256']
                with torch.no_grad():
                    for name,p in model.named_parameters():
                        if name in trained:p.copy_(trained[name])
                assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==t['cached']['trained_adapters_sha256']
                inp={k:inputs[tid+'__'+k] for k in ['support_raw','query_raw','text','gradient_cross_predictive','gradient_self_fitted','gradient_query_ridge']}
                arrays,info=probe(model,params,x,inp,stage=='smoke');p=out/(tid+'.npz');np.savez(p,**arrays);torch.cuda.synchronize()
                r=dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],path=str(p.relative_to(run)),sha256=base.sha256(p),
                       checkpoint_state_sha256=t['cached']['trained_adapters_sha256'],seconds=time.monotonic()-started,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),**info)
                assert r['peak_GPU_reserved_bytes']<=5*1024**3
                stream.write(json.dumps(r)+'\n');stream.flush();rec['completed_tasks']+=1;rec['new_tasks']+=1;save()
                print(json.dumps(dict(stage=stage,task_id=tid,seconds=r['seconds'])),flush=True)
                del model,params,x,archive,arrays;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,status='completed',seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summary(run):
    begin=time.monotonic();timer(45);m=read(run/'metadata.json');assert m['status']=='full_completed';check(run,m)
    tasks=read(run/'tasks.json');records={r['task_id']:r for r in rows(run/'full_records.jsonl')};episodes=[]
    for t in tasks:
        tid=t['task_id'];r=records[tid]
        with np.load(t['locus_control']['support_path']) as z:ce=z['parameter_support_gradient'].copy()
        with np.load(t['locus_control']['query_path']) as z:qnative=z['parameter_query_gradient'].copy()
        with np.load(run/r['path']) as z:
            candidates={k:z[k+'__gradient'].copy() for k in ['cross_predictive','self_fitted']};q=z['query_ridge__gradient'].copy()
        candidates['native_CE']=ce
        episodes.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],
                             query_ridge_alignment={k:metric(v,q) for k,v in candidates.items()},
                             native_head_query_alignment={k:metric(v,qnative) for k,v in candidates.items()}))
    result=aggregate(tasks,episodes,m['config']['datasets']);write(run/'summary.json',result)
    m['artifact_hashes']['summary.json']=base.sha256(run/'summary.json');m['status']='computed_pending_audit';m['CPU_summary_seconds']=time.monotonic()-begin
    m['summary_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m)
    print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path)
    p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summary(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
