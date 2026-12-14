"""Prospective bounded A/B actual predictive training, native source intact."""
import argparse
import contextlib
from datetime import datetime,timezone
import gc
import itertools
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
from resolution_information import capture
from predictive_training import train,smoke,primary_scores
from run_relation_teacher_signal_utility_native import read,write,rows,timer,check

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/predictive_training.json'


def prepare():
    start=time.monotonic();cfg=read(CONFIG)
    assert cfg.get('execution_allowed') is True, cfg.get('hold_reason','Unlaunched draft, not authorized for execution under the current research plan')
    timer(120);checks=smoke();source=ROOT/cfg['source_run'];old=read(source/'metadata.json');assert old['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    tasks=[dict(t,stage='A' if t['episode_id'] in cfg['stage_A_episode_ids'] else 'B') for t in read(source/'tasks.json') if t['episode_id'] in cfg['stage_A_episode_ids']+cfg['stage_B_episode_ids']];assert len(tasks)==16
    parents=[source/p for p in ['metadata.json','audit.json','tasks.json','images.json']];all_images=read(source/'images.json');images={}
    for t in tasks:
        for k in ['output','adapters']:assert base.sha256(t['cached'][k])==t['cached'][k+'_sha256'];parents.append(Path(t['cached'][k]))
        for key in t['image_keys']:
            im=all_images[key];assert base.sha256(im['path'])==im['sha256']
            with Image.open(im['path']) as image:image.verify()
            images[key]=im
    paths=['scripts/run_predictive_training.py','scripts/predictive_training.py','scripts/audit_predictive_training.py','scripts/balanced_predictive_objective.py','scripts/relation_interaction_vjp_exact.py','scripts/relation_teacher_signal_utility_native.py','scripts/relation_head_visibility.py','scripts/train_eval_gradient.py','scripts/run_relation_teacher_signal_utility_native.py','scripts/run_atha_specificity.py','scripts/compare_adaptation.py','scripts/resolution_information.py','experiments/configs/predictive_training.json','docs/literature/predictive_training_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_predictive_training');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    for name,obj in [('tasks.json',tasks),('images.json',images),('smoke.json',checks)]:write(run/name,obj)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json','smoke.json']},weights='experiments/weights/ViT-B-16.pt',weights_sha256=base.OFFICIAL_SHA256,source_provenance=old['source_provenance'],imported_source_sha256=old['imported_source_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[]));signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    assert cfg.get('execution_allowed') is True
    if stage=='A':assert m['stages']['smoke']['status']=='completed'
    if stage=='B':assert read(run/'stage_A_audit.json')['status']=='passed' and read(run/'stage_A_summary.json')['continue_gate_met']
    remaining=2400-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0;timer(remaining);start=time.monotonic();rec=dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3;rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']));clipstate=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform);tasks=[t for t in read(run/'tasks.json') if t['stage']==('A' if stage=='smoke' else stage)];images=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        out=run/f'{stage}_outputs';out.mkdir()
        with (run/f'{stage}_records.jsonl').open('x') as stream:
            for t in tasks:
                xx=[]
                for key in t['image_keys'][:25] if stage=='smoke' else t['image_keys']:
                    row=images[key];assert base.sha256(row['path'])==row['sha256']
                    with Image.open(row['path']) as im:xx.append(transform(im.convert('RGB')))
                x=torch.stack(xx).cuda();y=torch.arange(5,device='cuda').repeat_interleave(5);arch=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);stock=None
                arms=(['stock','joint']+cfg['conditions']) if stage=='smoke' else ((['joint'] if stage=='A' and t['episode_id']==0 and t['dataset'] in ['CropDiseases','ChestX'] else [])+cfg['conditions'])
                for arm in arms:
                    begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
                    with (run/f'{stage}_{t["task_id"]}_{arm}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(t,clipstate)
                    assert state_hash(initial,names)==t['cached']['initial_adapters_sha256'];assert all(torch.equal(initial[n],arch['initial'][n]) for n in names);steps=4 if stage=='smoke' else 100
                    if arm=='stock':trace=base.train_support(model,params,x[:25],y,'joint',steps,t['optimizer_seed']);vectors={}
                    else:trace,vectors=train(model,params,x[:25],y,arm if arm in cfg['conditions'] else None,steps,t['optimizer_seed'])
                    trained={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names};frozen=all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names);assert frozen
                    if arm=='stock':stock=trained
                    if stage=='smoke' and arm=='joint':assert all(torch.equal(trained[n],stock[n]) for n in names)
                    if stage=='A' and arm=='joint':assert all(torch.equal(trained[n],arch['trained'][n]) for n in names)
                    logits,features=capture(model,params,x,224,10)
                    if stage=='smoke':
                        again,ff=capture(model,params,x,224,10);np.testing.assert_array_equal(logits,again);np.testing.assert_array_equal(features,ff)
                    if stage=='A' and arm=='joint':
                        with np.load(t['cached']['output']) as z:np.testing.assert_array_equal(logits,z['native_logits']);np.testing.assert_array_equal(features,z['adapted_F'])
                    p=out/f'{t["task_id"]}_{arm}.npz';np.savez_compressed(p,logits=logits,F=features);ap=p.with_name(p.stem+'_adapters.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),ap);tp=p.with_suffix('.json');write(tp,trace);vp=p.with_name(p.stem+'_vectors.npz');np.savez_compressed(vp,**vectors);torch.cuda.synchronize();row=dict(task_id=t['task_id'],dataset=t['dataset'],condition=arm,output=str(p.relative_to(run)),output_sha256=base.sha256(p),adapters=str(ap.relative_to(run)),adapters_sha256=base.sha256(ap),trajectory=str(tp.relative_to(run)),trajectory_sha256=base.sha256(tp),vectors=str(vp.relative_to(run)),vectors_sha256=base.sha256(vp),initial_adapters_sha256=state_hash(initial,names),trained_adapters_sha256=state_hash(trained,names),frozen_parameters_exact=frozen,steps=steps,initialization_seed=t['initialization_seed'],optimizer_seed=t['optimizer_seed'],training_support_indices=list(range(25)),query_images_used_for_training=False,query_labels_passed_to_model=False,options=t['cached']['options'],seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved());assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_fits']+=1;save();print(json.dumps(dict(stage=stage,task_id=t['task_id'],condition=arm,completed_fits=rec['completed_fits'])),flush=True);del model,params,initial,trained,vectors;gc.collect();torch.cuda.empty_cache()
                del x,arch
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,fits=rec['completed_fits'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def aggregate(cfg,tasks,episodes,stage):
    ids=np.array(list(itertools.product([0,1],repeat=8))).reshape(256,4,2)
    def stat(values):
        a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);b=a[np.arange(4)[None,:,None],ids].mean((1,2))*100/75
        return dict(mean_pp=float(a.mean()*100/75),CI95_pp=np.quantile(b,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].mean()*100/75) for i,d in enumerate(cfg['datasets'])})
    lookup={e['task_id']:e for e in episodes};names=episodes[0]['counts'];acc={k:stat({tid:e['counts'][k] for tid,e in lookup.items()}) for k in names};p='cross_predictive_ridge';controls=['native','native_ridge','self_norm_matched_ridge'];contrasts={k:stat({tid:e['counts'][p]-e['counts'][k] for tid,e in lookup.items()}) for k in controls};g=cfg['stage_'+stage+'_gate'];gates={}
    for control,key in [('native','original_native'),('native_ridge','native_ridge'),('self_norm_matched_ridge','self_ridge')]:
        d=contrasts[control];gates[control+'_point']=d['mean_pp']>=g['primary_minus_'+key+'_min_pp']-1e-12
        if stage=='B':gates[control+'_CI']=d['CI95_pp'][0]>1e-12
    dom=contrasts['native']['by_dataset_pp'];gates['positive_domains']=sum(v>1e-12 for v in dom.values())>=g['minimum_positive_domains_vs_original_native'];gates['worst_domain']=min(dom.values())>=g['worst_domain_vs_original_native_min_pp']-1e-12
    return dict(status='pending_independent_audit',stage=stage,accuracy=acc,contrasts=contrasts,gates=gates,continue_gate_met=all(gates.values()),episodes=episodes)


def summarize(run,stage):
    start=time.monotonic();timer(90);m=read(run/'metadata.json');assert m['status']==stage+'_completed';check(run,m);cfg=m['config'];tasks=[t for t in read(run/'tasks.json') if t['stage']==stage];rr={(r['task_id'],r['condition']):r for r in rows(run/f'{stage}_records.jsonl')};truth=np.repeat(np.arange(5),15);episodes=[];scores={}
    for t in tasks:
        tid=t['task_id']
        with np.load(t['cached']['output']) as z:values=dict(native=z['native_logits'].copy(),native_ridge=primary_scores(z['adapted_F']),frozen_ridge=primary_scores(z['frozen_F']))
        for arm in cfg['conditions']:
            with np.load(run/rr[tid,arm]['output']) as z:values[arm+'_native']=z['logits'].copy();values[arm+'_ridge']=primary_scores(z['F'])
        for key,value in values.items():scores[tid+'__'+key]=value
        episodes.append(dict(task_id=tid,dataset=t['dataset'],counts={k:int(np.sum(v[25:].argmax(1)==truth)) for k,v in values.items()}))
    result=aggregate(cfg,tasks,episodes,stage);np.savez(run/f'stage_{stage}_scores.npz',**scores);write(run/f'stage_{stage}_summary.json',result);m['status']=stage+'_pending_audit';m['CPU_'+stage+'_summary_seconds']=time.monotonic()-start;m[stage+'_summary_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','A','B']);p.add_argument('--summary',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    elif a.summary:summarize(a.run.resolve(),a.stage)
    else:execute(a.run.resolve(),a.stage)
