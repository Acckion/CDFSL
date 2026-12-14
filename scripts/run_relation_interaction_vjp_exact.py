"""Native-forward-value continuation of support-only parameter VJP diagnosis."""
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
from relation_interaction_vjp_exact import probe

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/relation_interaction_vjp_exact.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def timer(seconds):
    def stop(*_):raise TimeoutError('Fixedstagewallbudget')
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)

def prepare():
    started=time.monotonic();cfg=read(CONFIG);timer(60);source=ROOT/cfg['source_run'];old=read(source/'metadata.json');assert old['status']=='completed_audited' and read(source/'audit.json')['status']=='passed' and read(source/'summary.json')['mechanism_gate_passed'];tasks=read(source/'tasks.json');assert len(tasks)==8
    imagesource=ROOT/cfg['image_metadata_run'];allimages=read(imagesource/'images.json');images={};lookup={r['task_id']:r for r in read(source/'output_records.json')};parents=[source/p for p in ['metadata.json','audit.json','summary.json','tasks.json','output_records.json']]+[imagesource/p for p in ['metadata.json','audit.json','images.json']]
    failed=ROOT/cfg['technical_continuation']['failed_run'];fm=read(failed/'metadata.json');assert fm['status']=='technical_failure';assert abs(sum(v['elapsed_seconds'] for v in fm['stages'].values())-cfg['technical_continuation']['GPU_seconds_already_used'])<1e-9
    parents += [failed/p for p in ['metadata.json','relation_interaction_vjp.json','relation_interaction_vjp.py','run_relation_interaction_vjp.py','audit_relation_interaction_vjp.py','failure_detail.json']]
    for t in tasks:
        record=lookup[t['task_id']];path=source/record['path'];assert base.sha256(path)==record['sha256'];parents.append(path);t['interaction_target']=dict(path=str(path),sha256=record['sha256'])
        for key in ['output','adapters']:assert base.sha256(t['cached'][key])==t['cached'][key+'_sha256'];parents.append(Path(t['cached'][key]))
        for key in t['image_keys'][:25]:
            row=allimages[key];assert base.sha256(row['path'])==row['sha256']
            with Image.open(row['path']) as im:im.verify()
            images[key]=row
    paths=['scripts/run_relation_interaction_vjp_exact.py','scripts/relation_interaction_vjp_exact.py','scripts/audit_relation_interaction_vjp_exact.py','scripts/relation_head_visibility.py','scripts/train_eval_gradient.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py',str(CONFIG.relative_to(ROOT)),'docs/literature/relation_interaction_parameter_followup_20261020.json','docs/literature/relation_interaction_sensitivity_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_relation_interaction_vjp_exact');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json']},source_provenance=old['source_provenance'],imported_source_sha256=old['imported_source_sha256'],weights=old['weights'],weights_sha256=old['weights_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv],stages={},failures=[]));signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
    assert base.sha256(ROOT/m['weights'])==m['weights_sha256']

def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=cfg['budget']['GPU_total_phase_wall_seconds_including_smoke']-cfg['technical_continuation']['GPU_seconds_already_used']-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0;timer(remaining);started=time.monotonic();rec=dict(status='running',completed_states=0,new_states=0,reused_smoke_states=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3;rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform);images=read(run/'images.json');tasks=read(run/'tasks.json');parent={r['task_id']:r for r in read(ROOT/cfg['source_run']/'summary.json')['episodes']}
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        reuse={(r['task_id'],r['state']):r for r in rows(run/'smoke_records.jsonl')} if stage=='full' else {}
        out=run/f'{stage}_outputs';out.mkdir()
        with (run/f'{stage}_records.jsonl').open('x') as stream:
            for task in tasks:
                tensors=[]
                for key in task['image_keys'][:25]:
                    row=images[key];assert base.sha256(row['path'])==row['sha256']
                    with Image.open(row['path']) as im:tensors.append(transform(im.convert('RGB')))
                x=torch.stack(tensors).cuda();archive=torch.load(task['cached']['adapters'],map_location='cpu',weights_only=True)
                with np.load(task['interaction_target']['path']) as z:plus=z['plus'].copy();minus=z['minus'].copy()
                with np.load(task['cached']['output']) as z:cached={s:z['frozen_F' if s=='frozen' else 'adapted_F'][:25].copy() for s in cfg['states']}
                for state in cfg['states']:
                    if (task['task_id'],state) in reuse:
                        row={**reuse[task['task_id'],state],'reused_smoke':True};stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_states']+=1;rec['reused_smoke_states']+=1;save();continue
                    begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
                    with (run/f'{stage}_{task["task_id"]}_{state}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(task,clip_state)
                    assert state_hash(initial,names)==task['cached']['initial_adapters_sha256']
                    wanted=archive['initial' if state=='frozen' else 'trained']
                    with torch.no_grad():
                        for n,p in model.named_parameters():
                            if n in names:p.copy_(wanted[n])
                    assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==state_hash(wanted,names)
                    arrays,info=probe(model,params,x,plus,minus,cached[state],parent[task['task_id']]['states'][state]['contrast'],cfg,stage=='smoke');path=out/f'{task["task_id"]}_{state}.npz';np.savez(path,**arrays);torch.cuda.synchronize();row=dict(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],state=state,path=str(path.relative_to(run)),sha256=base.sha256(path),checkpoint_state_sha256=state_hash(wanted,names),training_support_rows=list(range(25)),query_rows_used=[],steps=0,seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),**info);assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_states']+=1;rec['new_states']+=1;save();del model,params,initial,arrays;gc.collect();torch.cuda.empty_cache()
                del x,archive
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,states=rec['completed_states'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

def summarize(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed';timer(45);check(run,m);rr=rows(run/'full_records.jsonl');lookup={(r['task_id'],r['state']):r for r in rr};tasks=read(run/'tasks.json');draw=np.random.default_rng(83760).integers(2,size=(4000,4,2))
    def stat(fn):
        a=np.array([[fn(t) for t in tasks if t['dataset']==d] for d in cfg['datasets']]);boot=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4;return dict(mean=float(a.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
    metrics={k:{s:stat(lambda t,k=k,s=s:lookup[t['task_id'],s][k]['contrast']) for s in cfg['states']} for k in ['unit_feature_metric','raw_output_metric','parameter_metric']};gap=stat(lambda t:lookup[t['task_id'],'frozen']['parameter_metric']['contrast']-lookup[t['task_id'],'native']['parameter_metric']['contrast']);ratios=[]
    for t in tasks:ratios.append(dict(task_id=t['task_id'],dataset=t['dataset'],native_over_frozen=lookup[t['task_id'],'native']['parameter_metric']['contrast']/lookup[t['task_id'],'frozen']['parameter_metric']['contrast']))
    eligible=sum(r['native_over_frozen']<=.5 for r in ratios);gates=dict(six_attenuated=eligible>=6,three_positive_domains=sum(v>0 for v in gap['by_dataset'].values())>=3,gap_CI_positive=gap['CI95'][0]>0,all_forward_and_chain_checks=True)
    result=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,metrics=metrics,frozen_minus_native_parameter=gap,ratios=ratios,attenuated_episodes=eligible,gates=gates,mechanism_gate_passed=all(gates.values()),episodes=rr);write(run/'summary.json',result);m['status']='computed_pending_audit';m['CPU_summary_seconds']=time.monotonic()-started;m['summary_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:v for k,v in result.items() if k not in ['config','episodes','ratios']}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summarize(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
