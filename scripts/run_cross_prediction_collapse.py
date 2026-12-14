"""Frozen-budget CPU support-only contraction explanation."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import torch
import cross_prediction_collapse as study

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/cross_prediction_collapse.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def timer(seconds):
    def stop(*_):raise TimeoutError('Cumulative CPU180s cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)
def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h


def prepare():
    begin=time.monotonic();timer(45);cfg=read(CONFIG);parent=ROOT/cfg['source_run'];pm=read(parent/'metadata.json')
    assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
    oldtasks=read(parent/'tasks.json');tasks=[];values={}
    parents=[parent/p for p in ['metadata.json','audit.json','tasks.json']]
    prior=ROOT/cfg['previous_run'];assert read(prior/'metadata.json')['status']=='completed_audited'
    assert read(prior/'audit.json')['status']=='passed' and not read(prior/'summary.json')['predictive_objective_prerequisite_passed']
    parents.extend([prior/p for p in ['metadata.json','audit.json','summary.json']])
    for t in oldtasks:
        p=Path(t['cached']['output']);assert sha(p)==t['cached']['output_sha256'];parents.append(p)
        assert t['cached']['steps']==100 and len(t['image_keys'][:25])==25
        row={k:t[k] for k in ['task_id','dataset','episode_id','class_names','initialization_seed','optimizer_seed']}
        row.update(support_image_keys=t['image_keys'][:25],source_output=str(p),source_output_sha256=t['cached']['output_sha256'])
        with np.load(p) as z:
            for state,key in [('frozen','frozen_F'),('adapted','adapted_F')]:
                f=np.array(z[key][:25],dtype=np.float64);assert f.shape==(25,512) and np.isfinite(f).all()
                values[t['task_id']+'__'+state]=f/np.linalg.norm(f,axis=1,keepdims=True)
        tasks.append(row)
    tasks=sorted(tasks,key=lambda t:(cfg['datasets'].index(t['dataset']),t['episode_id']))
    assert {d:[t['episode_id'] for t in tasks if t['dataset']==d] for d in cfg['datasets']}=={d:list(range(20)) for d in cfg['datasets']}
    paths=['scripts/cross_prediction_collapse.py','scripts/run_cross_prediction_collapse.py','scripts/audit_cross_prediction_collapse.py',
           'scripts/balanced_predictive_objective.py','scripts/audit_balanced_predictive_objective.py','scripts/relation_interaction_vjp_exact.py',
           'scripts/relation_teacher_signal_utility_native.py','scripts/relation_head_visibility.py','scripts/train_eval_gradient.py','scripts/compare_adaptation.py',
           'experiments/configs/cross_prediction_collapse.json','docs/literature/cross_prediction_collapse_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_cross_prediction_collapse');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);np.savez(run/'support_features.npz',**values)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                     ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=25))
    m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},
           artifact_hashes={p:sha(run/p) for p in ['tasks.json','support_features.npz']},source_provenance=pm['source_provenance'],
           imported_source_sha256=pm['imported_source_sha256'],source_model_config=pm['config'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           python=sys.version,numpy=np.__version__,torch=torch.__version__,CPU_prepare_seconds=time.monotonic()-begin,prepare_command=[sys.executable,*sys.argv],failures=[])
    write(run/'metadata.json',m);print(json.dumps(dict(run=str(run),CPU_prepare_seconds=m['CPU_prepare_seconds'])),flush=True)


def compute(run):
    begin=time.monotonic();m=read(run/'metadata.json');assert m['status']=='registered';timer(180-m['CPU_prepare_seconds']);torch.set_num_threads(2)
    try:
        check(run,m);tasks=read(run/'tasks.json');features=np.load(run/'support_features.npz');outputs={};records=[];toys=[];scalechecks=[]
        # Toy identity and data/gradient forward smoke precede the80-task computation.
        for seed in range(83900,83916):
            rng=np.random.default_rng(seed);centers=rng.standard_normal((5,16))+.3
            noise=rng.standard_normal((5,5,16));noise-=noise.mean(1,keepdims=True)
            x=centers[:,None,:]+noise
            for level,alpha in study.LEVELS.items():
                point=study.contract(x.reshape(25,16),alpha);c,s,loss=study.gradients(point)
                row=dict(seed=seed,level=level,**study.describe(c,s,loss));toys.append(row)
                outputs['toy_'+str(seed)+'__'+level+'__cross']=c;outputs['toy_'+str(seed)+'__'+level+'__self']=s
        write(run/'toy.json',toys)
        for t in tasks:
            tid=t['task_id']
            for state in ['frozen','adapted']:
                x=features[tid+'__'+state];original=None
                for level,alpha in study.LEVELS.items():
                    point=study.contract(x,alpha);c,s,loss=study.gradients(point);d=study.describe(c,s,loss)
                    if level!='collapse':assert d['direction_defined']
                    prefix=tid+'__'+state+'__'+level
                    outputs[prefix+'__cross']=c;outputs[prefix+'__self']=s
                    records.append(dict(task_id=tid,dataset=t['dataset'],state=state,level=level,**study.geometry(point),**d))
                    if level=='original':original=(c,s,loss,d)
                c,s,loss=study.gradients(x*.25);oc,os,ol,od=original
                errors=[float(np.linalg.norm(g*.25-o)/np.linalg.norm(o)) for g,o in [(c,oc),(s,os)]]
                outputs[tid+'__'+state+'__scale_control__cross']=c;outputs[tid+'__'+state+'__scale_control__self']=s
                assert max(errors)<=1e-10 and all(abs(loss[k]-ol[k])<=1e-12 for k in loss)
                scalechecks.append(dict(task_id=tid,state=state,gradient_scaling_relative_error=max(errors),
                                        maximum_loss_difference=max(abs(loss[k]-ol[k]) for k in loss)))
        np.savez(run/'gradients.npz',**outputs);write(run/'records.json',records);write(run/'scale_controls.json',scalechecks)
        write(run/'summary.json',study.summarize(tasks,records,toys,scalechecks,m['config']))
        for p in ['toy.json','gradients.npz','records.json','scale_controls.json','summary.json']:m['artifact_hashes'][p]=sha(run/p)
        m['status']='computed_pending_audit';m['CPU_compute_seconds']=time.monotonic()-begin;m['compute_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m)
        print(json.dumps(dict(status=m['status'],CPU_compute_seconds=m['CPU_compute_seconds'])),flush=True)
    except BaseException as e:
        m['status']='technical_failure';m['CPU_compute_seconds']=time.monotonic()-begin;m['failures'].append(dict(type=type(e).__name__,message=str(e)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:compute(a.run.resolve())
