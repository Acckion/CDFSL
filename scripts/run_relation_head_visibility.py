"""Registered CPU-only native-head local mechanism diagnosis."""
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
from relation_head_visibility import smoke,measure

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/relation_head_visibility.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def timer(seconds):
    def stop(*_):raise TimeoutError('FixedCPUstagebudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)

def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_max_seconds']);checks=smoke();source=ROOT/cfg['feature_and_head_run'];teachers=ROOT/cfg['teacher_kernel_run'];old=read(source/'metadata.json');tm=read(teachers/'metadata.json');assert old['status']==tm['status']=='completed_audited';assert read(source/'audit.json')['status']==read(teachers/'stage_A_audit.json')['status']=='passed'
    tasks=read(source/'tasks.json');tt={t['task_id']:t for t in read(teachers/'tasks.json')};assert len(tasks)==8;fr={(r['task_id'],r['kind']):r for r in lines(source/'full_records.jsonl')};inputs=[]
    parents=[source/p for p in ['metadata.json','audit.json','tasks.json','full_records.jsonl']]+[teachers/p for p in ['metadata.json','stage_A_audit.json','tasks.json','teacher_kernels.npz','teacher_records.json']]
    for t in tasks:
        for key in ['assignments','image_keys','class_names','initialization_seed','optimizer_seed']:assert t[key]==tt[t['task_id']][key]
        assert tt[t['task_id']]['stage']=='A';r=fr[t['task_id'],'joint'];p=source/r['path'];assert base.sha256(p)==r['sha256'];parents.append(p);inputs.append(dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],path=str(p),sha256=r['sha256'],support_rows=list(range(25)),query_rows_used=[]))
    paths=['scripts/run_relation_head_visibility.py','scripts/relation_head_visibility.py','scripts/audit_relation_head_visibility.py','scripts/compare_adaptation.py',str(CONFIG.relative_to(ROOT)),'docs/literature/relation_head_visibility_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_relation_head_visibility');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    for name,obj in [('tasks.json',tasks),('inputs.json',inputs),('smoke.json',checks)]:write(run/name,obj)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','inputs.json','smoke.json']},source_provenance=old['source_provenance'],imported_source_sha256=old['imported_source_sha256'],weights=old['weights'],weights_sha256=old['weights_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
    assert base.sha256(ROOT/m['weights'])==m['weights_sha256']

def statistics(records,cfg):
    ds=cfg['datasets'];values={c:np.array([[r['visible_energy_fraction'] for r in records if r['condition']==c and r['dataset']==d] for d in ds]) for c in cfg['conditions']};draw=np.random.default_rng(cfg['statistics']['seed']).integers(0,2,size=(4000,4,2))
    def stat(v):
        boot=sum(v[j][draw[:,j]].mean(1) for j in range(4))/4
        return dict(mean=float(v.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(v[j].mean()) for j,d in enumerate(ds)})
    energy={c:stat(v) for c,v in values.items()};gap=stat(values['Qwen_scores']-values['Qwen_raw']);raw=[r for r in records if r['condition']=='Qwen_raw'];gate=cfg['mechanism_gate'];eligible=sum(r['null_loss_reduction_fraction_of_full'] is not None and r['null_loss_reduction_fraction_of_full']>=gate['minimum_raw_null_retained_loss_reduction_fraction'] for r in raw)
    maxerror=max(r['perturbations']['null']['max_normalized_centered_score_change'] for r in records)
    gates=dict(score_raw_energy_gap=gap['mean']>=gate['scores_minus_raw_visible_energy_min'],gap_CI_positive=gap['CI95'][0]>0,three_domains_positive=sum(v>0 for v in gap['by_dataset'].values())>=gate['minimum_positive_domains'],six_raw_null_reductions=eligible>=gate['minimum_episodes_meeting_loss_fraction'],null_scoredirection_invariance=maxerror<gate['null_scoredirection_max_error'])
    return dict(visible_energy=energy,scores_minus_raw_energy=gap,raw_null_fraction_eligible_episodes=eligible,max_null_scoredirection_error=maxerror,gates=gates,mechanism_gate_passed=all(gates.values()))

def compute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered';timer(cfg['budget']['CPU_compute_max_seconds']);check(run,m);torch.set_num_threads(2);rec=dict(status='running',completed_conditions=0,command=[sys.executable,*sys.argv]);m['stages']['compute']=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        target=np.load(ROOT/cfg['teacher_kernel_run']/'teacher_kernels.npz');rows=[];outputs=[];out=run/'vectors';out.mkdir()
        for item in read(run/'inputs.json'):
            with np.load(item['path']) as z:x=z['F'][:25].astype(np.float64);t=z['Tnative'].astype(np.float64);native=z['logits'][:25].copy()
            x/=np.linalg.norm(x,axis=1,keepdims=True);analytic=4*x@t.T;flips=int(np.sum(analytic.argmax(1)!=native.argmax(1)));maximum=float(np.max(abs(analytic-native)))
            for c in cfg['conditions']:
                result,arrays=measure(x,t,target[item['task_id']+'__'+c]);row=dict(task_id=item['task_id'],dataset=item['dataset'],episode_id=item['episode_id'],condition=c,analytic_vs_native_support_prediction_mismatches=flips,analytic_vs_native_support_logit_max_error=maximum,query_rows_used=[],query_labels_used=False,**result);rows.append(row);path=out/f'{item["task_id"]}_{c}.npz';np.savez_compressed(path,**arrays);outputs.append(dict(task_id=item['task_id'],condition=c,path=str(path.relative_to(run)),sha256=base.sha256(path)));rec['completed_conditions']+=1;save()
        result=statistics(rows,cfg);result.update(status='pending_independent_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=rows);write(run/'summary.json',result);write(run/'output_records.json',outputs);rec['status']='completed';m['status']='computed_pending_audit';save();print(json.dumps({k:v for k,v in result.items() if k not in ['config','episodes']}),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage='compute',type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:compute(a.run.resolve())
