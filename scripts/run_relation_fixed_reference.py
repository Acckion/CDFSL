"""Predeclared CPU gate then at most eight support-only native-checkpoint VJPs."""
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
from relation_fixed_reference import local,probe
from relation_interaction_vjp_exact import contrast

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/relation_fixed_reference_diagnostic.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def timer(seconds):
    def stop(*_):raise TimeoutError('Fixedstagebudget')
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)
def stat(cfg,tasks,values):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(4000,4,2));b=np.stack([a[j][draw[:,j]].mean(1) for j in range(4)]).mean(0)
    return dict(mean=float(a.mean()),CI95=np.quantile(b,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def gates(cfg,tasks,anchor,native,frozen):
    count=sum(anchor[k]>=2*native[k] and anchor[k]>=.5*frozen[k] for k in anchor);gap=stat(cfg,tasks,{k:anchor[k]-native[k] for k in anchor});checks=dict(six_restored=count>=6,three_positive_domains=sum(v>0 for v in gap['by_dataset'].values())>=3,gap_CI_positive=gap['CI95'][0]>0)
    return dict(restored_episodes=count,anchor=stat(cfg,tasks,anchor),native_self=stat(cfg,tasks,native),frozen_self=stat(cfg,tasks,frozen),anchor_minus_native=gap,gates=checks,passed=all(checks.values()))

def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
    assert base.sha256(ROOT/m['weights'])==m['weights_sha256']

def prepare():
    started=time.monotonic();timer(60);cfg=read(CONFIG);parent=ROOT/cfg['source_run'];pm=read(parent/'metadata.json');ps=read(parent/'summary.json');assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed' and ps['mechanism_gate_passed'];tasks=read(parent/'tasks.json');rr=rows(parent/'full_records.jsonl');lookup={(r['task_id'],r['state']):r for r in rr}
    paths=['scripts/run_relation_fixed_reference.py','scripts/relation_fixed_reference.py','scripts/audit_relation_fixed_reference.py','scripts/relation_interaction_vjp_exact.py','scripts/relation_head_visibility.py','scripts/train_eval_gradient.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py',str(CONFIG.relative_to(ROOT)),'docs/literature/relation_interaction_vjp_overlap_20261020.json','docs/EXPERIMENT_RULES.md']
    parents=[parent/p for p in ['metadata.json','summary.json','audit.json','tasks.json','images.json','full_records.jsonl']];run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_relation_fixed_reference');run.mkdir();(run/'cpu_outputs').mkdir();records=[]
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    for t in tasks:
        arrays={};tid=t['task_id'];source={}
        for state in ['frozen','native']:
            r=lookup[tid,state];p=parent/r['path'];assert base.sha256(p)==r['sha256'];parents.append(p);source[state]=dict(path=str(p),sha256=r['sha256'])
            with np.load(p) as z:arrays[state+'_raw']=z['raw'].copy();arrays[state+'_unit']=z['unit'].copy()
        with np.load(source['native']['path']) as z:plus=z['plus_target'].copy();minus=z['minus_target'].copy()
        raw=arrays['native_raw'];a=arrays['frozen_unit'];cm=np.repeat(a.reshape(5,5,512).mean(1),5,axis=0);refs=dict(initial_instance=a,initial_class_mean=cm,current_detached=arrays['native_unit']);info={}
        for name,anchor in refs.items():
            lp,gp=local(raw,anchor,plus);lm,gm=local(raw,anchor,minus);norm=np.linalg.norm(raw.astype(np.float64),axis=1,keepdims=True);info[name]=dict(metric=contrast(gp*norm,gm*norm),losses=dict(plus=lp,minus=lm));arrays[name+'_anchor']=anchor;arrays[name+'_plus_gradient']=gp;arrays[name+'_minus_gradient']=gm
        for state in ['frozen','native']:
            fraw=arrays[state+'_raw'];ref=arrays[state+'_unit'];_,gp=local(fraw,ref,plus);_,gm=local(fraw,ref,minus)
            with np.load(source[state]['path']) as z:expected_plus=z['raw_plus_gradient'];expected_minus=z['raw_minus_gradient']
            err=max(np.linalg.norm(2*gp-expected_plus)/np.linalg.norm(expected_plus),np.linalg.norm(2*gm-expected_minus)/np.linalg.norm(expected_minus));assert err<1e-10;info[state+'_self_half_gradient_relative_error']=float(err)
        cmerr=info['initial_class_mean']['metric']['contrast'];assert cmerr<1e-10
        p=run/'cpu_outputs'/f'{tid}.npz';np.savez(p,**arrays,plus_target=plus,minus_target=minus);records.append(dict(task_id=tid,dataset=t['dataset'],path=str(p.relative_to(run)),sha256=base.sha256(p),metrics=info,parent_records=source));t['VJP_parent_records']=source
    native={r['task_id']:lookup[r['task_id'],'native']['unit_feature_metric']['contrast'] for r in records};frozen={r['task_id']:lookup[r['task_id'],'frozen']['unit_feature_metric']['contrast'] for r in records};anchor={r['task_id']:r['metrics']['initial_instance']['metric']['contrast'] for r in records};cpu=gates(cfg,tasks,anchor,native,frozen);write(run/'cpu_records.json',records);write(run/'cpu_summary.json',cpu);write(run/'tasks.json',tasks);shutil.copy2(parent/'images.json',run/'images.json')
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    elapsed=time.monotonic()-started;assert elapsed<60;write(run/'metadata.json',dict(status='CPU_gate_passed' if cpu['passed'] else 'CPU_gate_failed',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json','cpu_records.json','cpu_summary.json']},source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,CPU_prepare_seconds=elapsed,prepare_command=[sys.executable,*sys.argv],stages={},failures=[]));signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(run=str(run),CPU_gate=cpu)),flush=True)

def execute(run,stage):
    m=read(run/'metadata.json');assert read(run/'cpu_summary.json')['passed'] and stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=180-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0;timer(remaining);started=time.monotonic();rec=dict(status='running',completed_states=0,new_states=0,reused_smoke_states=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3;rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']));clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform);images=read(run/'images.json');tasks=read(run/'tasks.json');cpu={r['task_id']:r for r in read(run/'cpu_records.json')}
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        reuse={r['task_id']:r for r in rows(run/'smoke_records.jsonl')} if stage=='full' else {};out=run/f'{stage}_outputs';out.mkdir()
        with (run/f'{stage}_records.jsonl').open('x') as stream:
            for t in tasks:
                tid=t['task_id']
                if tid in reuse:
                    stream.write(json.dumps({**reuse[tid],'reused_smoke':True})+'\n');stream.flush();rec['completed_states']+=1;rec['reused_smoke_states']+=1;save();continue
                begin=time.monotonic();tensors=[]
                for key in t['image_keys'][:25]:
                    row=images[key];assert base.sha256(row['path'])==row['sha256']
                    with Image.open(row['path']) as im:im.verify()
                    with Image.open(row['path']) as im:tensors.append(transform(im.convert('RGB')))
                x=torch.stack(tensors).cuda();torch.cuda.reset_peak_memory_stats()
                with (run/f'{stage}_{tid}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(t,clip_state)
                assert state_hash(initial,names)==t['cached']['initial_adapters_sha256'];assert base.sha256(t['cached']['adapters'])==t['cached']['adapters_sha256'];archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);wanted=archive['trained']
                with torch.no_grad():
                    for n,p in model.named_parameters():
                        if n in names:p.copy_(wanted[n])
                assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==state_hash(wanted,names)
                with np.load(run/cpu[tid]['path']) as z:a=z['initial_instance_anchor'].copy();plus=z['plus_target'].copy();minus=z['minus_target'].copy();oldraw=z['native_raw'].copy()
                arrays,info=probe(model,params,x,a,plus,minus,oldraw,stage=='smoke');p=out/f'{tid}.npz';np.savez(p,**arrays);torch.cuda.synchronize();row=dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],path=str(p.relative_to(run)),sha256=base.sha256(p),checkpoint_state_sha256=state_hash(wanted,names),support_rows=list(range(25)),query_rows_used=[],steps=0,seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),**info);assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_states']+=1;rec['new_states']+=1;save();del model,params,initial,arrays,x,archive;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,states=rec['completed_states'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

def summarize(run):
    started=time.monotonic();timer(30);m=read(run/'metadata.json');check(run,m);cfg=m['config'];tasks=read(run/'tasks.json');parent=ROOT/cfg['source_run'];rr={(r['task_id'],r['state']):r for r in rows(parent/'full_records.jsonl')};cpu=read(run/'cpu_summary.json');out=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),CPU=cpu)
    if cpu['passed']:
        assert m['status']=='full_completed';full=rows(run/'full_records.jsonl');anchor={r['task_id']:r['parameter_metric']['contrast'] for r in full};native={t['task_id']:rr[t['task_id'],'native']['parameter_metric']['contrast'] for t in tasks};frozen={t['task_id']:rr[t['task_id'],'frozen']['parameter_metric']['contrast'] for t in tasks};out['parameter']=gates(cfg,tasks,anchor,native,frozen);out['mechanism_gate_passed']=out['parameter']['passed']
    else:out.update(parameter=None,mechanism_gate_passed=False)
    write(run/'summary.json',out);m['status']='computed_pending_audit';m['CPU_summary_seconds']=time.monotonic()-started;m['summary_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(out),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summarize(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
