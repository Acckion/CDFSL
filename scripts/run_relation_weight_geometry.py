"""CPU-only coordinate control on existing support VJPs; immutable parents."""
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
from relation_weight_geometry import recover,scalar_stats,unpack
from relation_interaction_vjp_exact import contrast

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/relation_weight_geometry.json'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def timer(s):
    def stop(*_):raise TimeoutError('FixedCPUstagebudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,s)
def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
def stats(cfg,tasks,values):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(83790).integers(2,size=(4000,4,2));b=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4
    return dict(mean=float(a.mean()),CI95=np.quantile(b,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def summarize(cfg,tasks,records):
    lookup={(r['task_id'],r['kind'],r['state']):r for r in records};values={s:{t['task_id']:lookup[t['task_id'],'self',s]['weight_metric']['contrast'] for t in tasks} for s in ['frozen','native']};gap=stats(cfg,tasks,{k:values['frozen'][k]-values['native'][k] for k in values['frozen']});count=sum(values['native'][k]<=.5*v for k,v in values['frozen'].items());gates=dict(six_attenuated=count>=6,three_positive_domains=sum(v>0 for v in gap['by_dataset'].values())>=3,gap_CI_positive=gap['CI95'][0]>0,all_reconstruction_and_gauge_checks=True)
    return dict(frozen=stats(cfg,tasks,values['frozen']),native=stats(cfg,tasks,values['native']),anchor_secondary=stats(cfg,tasks,{t['task_id']:lookup[t['task_id'],'anchor','native']['weight_metric']['contrast'] for t in tasks}),frozen_minus_native=gap,attenuated_episodes=count,gates=gates,primary_gate_passed=all(gates.values()))
def prepare():
    start=time.monotonic();timer(45);cfg=read(CONFIG);selfrun=ROOT/cfg['self_run'];anchorrun=ROOT/cfg['anchor_run'];sm=read(selfrun/'metadata.json');am=read(anchorrun/'metadata.json');assert sm['status']==am['status']=='completed_audited' and read(selfrun/'audit.json')['status']==read(anchorrun/'audit.json')['status']=='passed';assert read(selfrun/'summary.json')['mechanism_gate_passed'] and not read(anchorrun/'summary.json')['mechanism_gate_passed'];tasks=read(selfrun/'tasks.json');inputs=[];parents=[p/f for p in [selfrun,anchorrun] for f in ['metadata.json','audit.json','summary.json','full_records.jsonl']]+[selfrun/'tasks.json']
    for parent,kind in [(selfrun,'self'),(anchorrun,'anchor')]:
        for r in rows(parent/'full_records.jsonl'):
            p=parent/r['path'];assert base.sha256(p)==r['sha256'];parents.append(p);inputs.append(dict(task_id=r['task_id'],dataset=r['dataset'],kind=kind,state=r.get('state','native'),path=str(p),sha256=r['sha256'],parameter_metadata=r['parameter_metadata'],factor_metric=r['parameter_metric']))
    for t in tasks:assert base.sha256(t['cached']['adapters'])==t['cached']['adapters_sha256'];parents.append(Path(t['cached']['adapters']))
    paths=['scripts/run_relation_weight_geometry.py','scripts/relation_weight_geometry.py','scripts/audit_relation_weight_geometry.py','scripts/relation_interaction_vjp_exact.py','scripts/compare_adaptation.py','scripts/train_eval_gradient.py','scripts/relation_head_visibility.py','experiments/configs/relation_weight_geometry.json','docs/literature/relation_training_trajectory_20261020.json','docs/EXPERIMENT_RULES.md'];run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_relation_weight_geometry');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'input_records.json',inputs)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','input_records.json']},source_provenance=sm['source_provenance'],imported_source_sha256=sm['imported_source_sha256'],weights=sm['weights'],weights_sha256=sm['weights_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],failures=[]));signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)
def compute(run):
    start=time.monotonic();timer(75);m=read(run/'metadata.json');assert m['status']=='registered';check(run,m);torch.set_num_threads(2);cfg=m['config'];tasks=read(run/'tasks.json');archives={t['task_id']:torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True) for t in tasks};records=[]
    try:
        for r in read(run/'input_records.json'):
            tid=r['task_id'];state=archives[tid]['initial' if r['state']=='frozen' else 'trained'];meta=r['parameter_metadata']
            with np.load(r['path']) as z:pv=z['parameter_plus'].copy();mv=z['parameter_minus'].copy()
            p=unpack(pv,meta);n=unpack(mv,meta);names=[v['name'][:-len('w_lora_A')] for v in meta if v['name'].endswith('w_lora_A')];assert len(names)==36;metrics={};ranks=[]
            for factor in [1.,4.,.25]:
                plus=[];minus=[];ap=[];am=[]
                for prefix in names:
                    ak=prefix+'w_lora_A';bk=prefix+'w_lora_B';a=state[ak].numpy().astype(np.float64)*factor;b=state[bk].numpy().astype(np.float64)/factor;ga=p[ak]/factor;gb=p[bk]*factor;ma=n[ak]/factor;mb=n[bk]*factor;plus.append(recover(a,b,ga,gb));minus.append(recover(a,b,ma,mb));ap.extend([ga.reshape(-1),gb.reshape(-1)]);am.extend([ma.reshape(-1),mb.reshape(-1)])
                wm=scalar_stats(plus,minus);assert wm['aggregate_reconstruction_relative_error']<=2e-4;fm=contrast(np.concatenate(ap),np.concatenate(am));metrics[str(factor)]=dict(weight_metric=wm,factor_metric=fm)
                if factor==1.:ranks=[dict(name=pre,rank_A=a['rank_A'],rank_B=a['rank_B']) for pre,a in zip(names,plus)]
            for factor in ['4.0','0.25']:assert abs(metrics[factor]['weight_metric']['contrast']-metrics['1.0']['weight_metric']['contrast'])<=1e-10
            assert abs(metrics['1.0']['factor_metric']['contrast']-r['factor_metric']['contrast'])<1e-12;records.append(dict(task_id=tid,dataset=r['dataset'],kind=r['kind'],state=r['state'],weight_metric=metrics['1.0']['weight_metric'],gauge_controls=metrics,ranks=ranks))
        result=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),**summarize(cfg,tasks,records),episodes=records);write(run/'summary.json',result);m['status']='computed_pending_audit';m['CPU_compute_seconds']=time.monotonic()-start;m['compute_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
    except BaseException as e:m['status']='technical_failure';m['CPU_compute_seconds']=time.monotonic()-start;m['failures'].append(dict(type=type(e).__name__,message=str(e)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:compute(a.run.resolve())
