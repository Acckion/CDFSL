"""CPU replay of observed training support features, never query arrays."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import torch
import compare_adaptation as base
from relation_interaction_vjp_exact import local,contrast
from support_relation_interface import kernel

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/relation_training_trajectory.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def timer(seconds):
    def stop(*_):raise TimeoutError('FixedCPUstagebudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)
def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
def stats(cfg,tasks,values):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(83780).integers(2,size=(4000,4,2));boot=np.stack([a[j][draw[:,j]].mean(1) for j in range(4)]).mean(0)
    return dict(mean=float(a.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def summarize(cfg,tasks,records):
    out={}
    for condition in cfg['conditions']:
        rr={r['task_id']:r for r in records if r['condition']==condition};initial={k:r['initial'] for k,r in rr.items()};late={k:r['late'] for k,r in rr.items()};gap={k:initial[k]-late[k] for k in rr};count=sum(late[k]<=.5*initial[k] for k in rr);gg=stats(cfg,tasks,gap);gates=dict(six_attenuated=count>=6,three_positive_domains=sum(v>0 for v in gg['by_dataset'].values())>=3,gap_CI_positive=gg['CI95'][0]>0)
        out[condition]=dict(initial=stats(cfg,tasks,initial),late=stats(cfg,tasks,late),initial_minus_late=gg,attenuated_episodes=count,gates=gates,passed=all(gates.values()))
    return dict(conditions=out,primary_gate_passed=out[cfg['primary_condition']]['passed'])
def prepare():
    start=time.monotonic();timer(45);cfg=read(CONFIG);source=ROOT/cfg['source_run'];target=ROOT/cfg['target_run'];sm=read(source/'metadata.json');tm=read(target/'metadata.json');assert sm['status']==tm['status']=='completed_audited';assert read(source/'stage_A_audit.json')['status']=='passed' and read(target/'audit.json')['status']=='passed';tasks=read(target/'tasks.json');assert len(tasks)==8;lookup={t['task_id']:t for t in tasks};r=[v for v in rows(source/'A_conditions.jsonl') if v['condition'] in cfg['conditions']];assert len(r)==32;tt={v['task_id']:v for v in read(target/'output_records.json')};parents=[source/p for p in ['metadata.json','stage_A_audit.json','A_conditions.jsonl','teacher_kernels.npz']]+[target/p for p in ['metadata.json','audit.json','tasks.json','output_records.json']]
    for row in r:
        assert row['task_id'] in lookup and row['steps']==100 and row['training_support_indices']==list(range(25));assert row['options']['dropout_rate']==.25 and row['options']['aug'] is False and row['options']['use_sdr'] is False
        for key in ['trajectory','vectors']:
            p=source/row[key];assert base.sha256(p)==row[key+'_sha256'];parents.append(p)
        p=target/tt[row['task_id']]['path'];assert base.sha256(p)==tt[row['task_id']]['sha256'];parents.append(p)
    paths=['scripts/run_relation_training_trajectory.py','scripts/audit_relation_training_trajectory.py','scripts/relation_interaction_vjp_exact.py','scripts/relation_head_visibility.py','scripts/support_relation_interface.py','scripts/train_eval_gradient.py','scripts/compare_adaptation.py','experiments/configs/relation_training_trajectory.json','docs/literature/relation_training_trajectory_20261020.json','docs/EXPERIMENT_RULES.md'];run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_relation_training_trajectory');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'input_records.json',r);write(run/'target_records.json',tt)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','input_records.json','target_records.json']},source_provenance=sm['source_provenance'],imported_source_sha256=sm['imported_source_sha256'],weights=sm['weights'],weights_sha256=sm['weights_sha256'],python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],failures=[]));signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)
def compute(run):
    start=time.monotonic();timer(75);m=read(run/'metadata.json');assert m['status']=='registered';cfg=m['config'];check(run,m);torch.set_num_threads(2);source=ROOT/cfg['source_run'];target=ROOT/cfg['target_run'];tasks=read(run/'tasks.json');tt=read(run/'target_records.json');records=[];loss_error=0.;first={};targets=np.load(source/'teacher_kernels.npz')
    try:
        for r in read(run/'input_records.json'):
            tid=r['task_id'];condition=r['condition'];tr=read(source/r['trajectory'])['trajectory'];assert len(tr)==100
            with np.load(source/r['vectors']) as z:raw=z['student_raw_visual'].copy()
            assert raw.shape==(100,25,512) and raw.dtype==np.float32
            with np.load(target/tt[tid]['path']) as z:plus=z['plus'].copy();minus=z['minus'].copy()
            arm_target=targets[tid+'__'+condition];step_records=[]
            for step in cfg['steps']:
                row=tr[step];assert row['step']==step;order=np.array(row['support_permutation']);assert np.array_equal(np.sort(order),np.arange(25));x=np.empty_like(raw[step]);x[order]=raw[step]
                if step==0:
                    if tid in first:np.testing.assert_array_equal(x,first[tid])
                    else:first[tid]=x.copy()
                lp,gp=local(x,plus);lm,gm=local(x,minus);norm=np.linalg.norm(x.astype(np.float64),axis=1,keepdims=True);unit=x.astype(np.float64)/norm;metric=contrast(gp*norm,gm*norm);means=unit.reshape(5,5,512).mean(1);w=np.square(unit-np.repeat(means,5,axis=0)).sum();b=5*np.square(means-means.mean(0)).sum()
                actual=float(.5*(kernel(torch.tensor(raw[step]))-torch.tensor(arm_target[order][:,order],dtype=torch.float32)).square().sum());err=abs(actual-row['relation_loss']);assert err<=1e-5;loss_error=max(loss_error,err);step_records.append(dict(step=step,unit_feature_metric=metric,within_between_energy_ratio=float(w/b),actual_relation_loss=row['relation_loss'],replayed_relation_loss=actual,replay_error=err,counterfactual_losses=dict(plus=lp,minus=lm)))
            initial=step_records[0]['unit_feature_metric']['contrast'];late=float(np.mean([v['unit_feature_metric']['contrast'] for v in step_records if v['step'] in cfg['late_steps']]));records.append(dict(task_id=tid,dataset=r['dataset'],condition=condition,steps=step_records,initial=initial,late=late,late_over_initial=late/initial))
        result=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),**summarize(cfg,tasks,records),max_FP32_loss_replay_error=loss_error,episodes=records);write(run/'summary.json',result);m['status']='computed_pending_audit';m['CPU_compute_seconds']=time.monotonic()-start;m['compute_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
    except BaseException as e:m['status']='technical_failure';m['CPU_compute_seconds']=time.monotonic()-start;m['failures'].append(dict(type=type(e).__name__,message=str(e)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:compute(a.run.resolve())
