"""Bounded A/B supervision-interface diagnostic, preserving imported baseline."""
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
from resolution_information import capture
from support_relation_interface import targets,smoke,train

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/support_relation_interface.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def timer(seconds):
    def stop(*_):raise TimeoutError(f'Fixed stage budget {seconds}s')
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)

def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_max_seconds']);checks=smoke();source=ROOT/cfg['source_run'];qwen=ROOT/cfg['qwen_feature_run'];old=read(source/'metadata.json');qm=read(qwen/'metadata.json')
    assert old['status']==qm['status']=='completed_audited' and read(source/'audit.json')['status']==read(qwen/'audit.json')['status']=='passed'
    q_tasks={t['task_id']:t for t in read(qwen/'tasks.json')};tasks=[dict(t,stage='A' if t['episode_id'] in cfg['stage_A_episode_ids'] else 'B') for t in read(source/'tasks.json') if t['episode_id'] in cfg['stage_A_episode_ids']+cfg['stage_B_episode_ids']];assert len(tasks)==16
    parents=[f/p for f,ps in [(source,['metadata.json','audit.json','tasks.json','images.json']),(qwen,['metadata.json','audit.json','tasks.json','images.json','feature_records.json'])] for p in ps];qr={r['task_id']:r for r in read(qwen/'feature_records.json')};all_images=read(source/'images.json');images={};values={};records=[]
    for task in tasks:
        tid=task['task_id'];qt=q_tasks[tid]
        for k in ['assignments','image_keys','class_names','initialization_seed','optimizer_seed']:assert task[k]==qt[k]
        for k in ['output','adapters']:assert base.sha256(task['cached'][k])==task['cached'][k+'_sha256'];parents.append(Path(task['cached'][k]))
        qpath=qwen/'features'/f'{tid}.npz';assert base.sha256(qpath)==qr[tid]['sha256'];parents.append(qpath)
        for key in task['image_keys']:
            row=all_images[key];assert base.sha256(row['path'])==row['sha256']
            with Image.open(row['path']) as im:im.verify()
            images[key]=row
        with np.load(qpath) as z:q=z['V'][:25].copy()
        with np.load(task['cached']['output']) as z:f=z['frozen_F'][:25].copy()
        kernels,info=targets(q,f,tid)
        for c,v in kernels.items():values[tid+'__'+c]=v
        order=np.array(info['within_class_order']);q64=np.array(q,dtype=np.float64);q64/=np.linalg.norm(q64,axis=1)[:,None]
        for c in range(5):np.testing.assert_allclose(q64[5*c:5*c+5].mean(0),q64[order[5*c:5*c+5]].mean(0),atol=1e-14)
        for c in cfg['conditions']:assert np.isfinite(kernels[c]).all();np.testing.assert_allclose(np.linalg.norm(kernels[c]),1,atol=1e-14)
        records.append(dict(task_id=tid,**info,query_rows_used=[],teacher_frozen=True,Qwen_input_sha256=base.sha256(qpath),CLIP_input_sha256=task['cached']['output_sha256'],raw_vs_scores_cosine=float(np.sum(kernels['Qwen_raw']*kernels['Qwen_scores'])),raw_vs_shuffle_cosine=float(np.sum(kernels['Qwen_raw']*kernels['Qwen_within_class_shuffle'])),availability_not_usefulness=True))
    paths=['scripts/run_support_relation_interface.py','scripts/support_relation_interface.py','scripts/audit_support_relation_interface.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py','scripts/resolution_information.py','scripts/layer_information.py','scripts/support_negative_class_distillation.py',str(CONFIG.relative_to(ROOT)),'docs/literature/support_relation_interface_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_relation_interface');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    for name,obj in [('tasks.json',tasks),('images.json',images),('smoke.json',checks),('teacher_records.json',records)]:write(run/name,obj)
    np.savez_compressed(run/'teacher_kernels.npz',**values)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json','smoke.json','teacher_records.json','teacher_kernels.npz']},weights='experiments/weights/ViT-B-16.pt',weights_sha256=base.OFFICIAL_SHA256,source_provenance=old['source_provenance'],teacher_model_revision=qm['config']['model_revision'],teacher_model_manifest_sha256=qm['model_manifest_sha256'],teacher_parameter_hash=qm['expected_parameter_hash'],imported_source_sha256=old['imported_source_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,torch=torch.__version__,CUDA_build=torch.version.cuda,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
    assert base.sha256(ROOT/m['weights'])==m['weights_sha256']

def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages'];assert read(run/'teacher_audit.json')['status']=='passed'
    if stage=='A':assert m['stages']['smoke']['status']=='completed'
    if stage=='B':assert read(run/'stage_A_summary.json')['continue_gate_met'] and read(run/'stage_A_audit.json')['status']=='passed'
    remaining=cfg['budget']['GPU_total_seconds_including_smoke_A_B']-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0;timer(remaining);start=time.monotonic();rec=dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform);all_targets=np.load(run/'teacher_kernels.npz');tasks=[t for t in read(run/'tasks.json') if t['stage']==('A' if stage=='smoke' else stage)];images=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        out=run/f'{stage}_outputs';out.mkdir()
        with (run/f'{stage}_conditions.jsonl').open('x') as stream:
            for task in tasks:
                keys=task['image_keys'] if stage!='smoke' else task['image_keys'][:25];xx=[]
                for key in keys:
                    row=images[key];assert base.sha256(row['path'])==row['sha256']
                    with Image.open(row['path']) as im:xx.append(transform(im.convert('RGB')))
                x=torch.stack(xx).cuda();y=torch.arange(5,device='cuda').repeat_interleave(5);cached=task['cached'];archived=torch.load(cached['adapters'],map_location='cpu',weights_only=True);stock=None
                arms=(['stock','joint']+cfg['conditions']) if stage=='smoke' else ((['joint'] if stage=='A' and task['episode_id']==0 and task['dataset'] in ['CropDiseases','ChestX'] else [])+cfg['conditions'])
                for condition in arms:
                    begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
                    with (run/f'{stage}_{task["task_id"]}_{condition}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(task,state)
                    assert state_hash(initial,names)==cached['initial_adapters_sha256']
                    for n in names:torch.testing.assert_close(initial[n],archived['initial'][n],atol=0,rtol=0)
                    steps=cfg['budget']['smoke_steps'] if stage=='smoke' else 100;p=all_targets[task['task_id']+'__'+condition] if condition in cfg['conditions'] else None
                    if condition=='stock':trace=base.train_support(model,params,x[:25],y,'joint',steps,task['optimizer_seed']);vectors={}
                    else:trace,vectors=train(model,params,x[:25],y,p,steps,task['optimizer_seed'])
                    trained={n:v.detach().cpu().clone() for n,v in model.named_parameters() if n in names};frozen=all(torch.equal(v.detach().cpu(),initial[n]) for n,v in model.named_parameters() if n not in names);assert frozen
                    if condition=='stock':stock=trained
                    if stage=='smoke' and condition=='joint':
                        for n in names:torch.testing.assert_close(trained[n],stock[n],atol=0,rtol=0)
                    if stage=='A' and condition=='joint':
                        for n in names:torch.testing.assert_close(trained[n],archived['trained'][n],atol=0,rtol=0)
                    logits,z=capture(model,params,x,224,10)
                    if stage=='smoke':
                        again,zz=capture(model,params,x,224,10);np.testing.assert_array_equal(logits,again);np.testing.assert_array_equal(z,zz)
                    if stage=='A' and condition=='joint':
                        with np.load(cached['output']) as a:np.testing.assert_array_equal(logits,a['native_logits']);np.testing.assert_array_equal(z,a['adapted_F'])
                    path=out/f'{task["task_id"]}_{condition}.npz';np.savez_compressed(path,logits=logits,F=z);ap=path.with_name(path.stem+'_adapters.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),ap);tp=path.with_suffix('.json');write(tp,trace);vp=path.with_name(path.stem+'_audit_vectors.npz');np.savez_compressed(vp,**vectors);torch.cuda.synchronize()
                    row=dict(task_id=task['task_id'],dataset=task['dataset'],condition=condition,output=str(path.relative_to(run)),output_sha256=base.sha256(path),adapters=str(ap.relative_to(run)),adapters_sha256=base.sha256(ap),trajectory=str(tp.relative_to(run)),trajectory_sha256=base.sha256(tp),vectors=str(vp.relative_to(run)),vectors_sha256=base.sha256(vp),initial_adapters_sha256=state_hash(initial,names),trained_adapters_sha256=state_hash(trained,names),frozen_parameters_exact=frozen,steps=steps,initialization_seed=task['initialization_seed'],optimizer_seed=task['optimizer_seed'],training_support_indices=list(range(25)),query_labels_passed_to_model=False,query_images_used_for_training=False,teacher_query_features_used=False,teacher_model_at_query_inference=False,options=cached['options'],seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_fits']+=1;save();del model,params,initial,trained,vectors;gc.collect();torch.cuda.empty_cache()
                del x,archived
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,fits=rec['completed_fits'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

def summarize(run,stage):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']==stage+'_completed';timer(cfg['budget']['CPU_summary_max_seconds']);check(run,m);rr=lines(run/f'{stage}_conditions.jsonl');lookup={(r['task_id'],r['condition']):r for r in rr};tasks=[t for t in read(run/'tasks.json') if t['stage']==stage];rows=[];truth=np.repeat(np.arange(5),15)
    for t in tasks:
        with np.load(t['cached']['output']) as z:count={'joint':int((z['native_logits'][25:].argmax(1)==truth).sum())}
        for c in cfg['conditions']:
            with np.load(run/lookup[t['task_id'],c]['output']) as z:count[c]=int((z['logits'][25:].argmax(1)==truth).sum())
        rows.append(dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],correct=count))
    a={c:np.array([[r['correct'][c] for r in rows if r['dataset']==d] for d in cfg['datasets']],dtype=np.int64) for c in ['joint']+cfg['conditions']};draws=np.random.default_rng(cfg['statistics']['stage_'+stage+'_seed']).integers(0,2,(4000,4,2))
    def stat(v):
        sample=sum(v[j][draws[:,j]].sum(1) for j in range(4))*100/600
        return dict(mean_pp=float(v.sum()*100/600),CI95_pp=np.quantile(sample,[.025,.975]).tolist(),by_dataset_pp={d:float(v[j].sum()*100/150) for j,d in enumerate(cfg['datasets'])})
    accuracy={c:stat(v) for c,v in a.items()};contrasts={c:stat(a['Qwen_raw']-a[c]) for c in ['joint','Qwen_scores','Qwen_within_class_shuffle','CLIP_raw']};gates={};gate=cfg['stage_'+stage+'_gate']
    for c,v in contrasts.items():
        gates[c+'_mean']=v['mean_pp']+1e-10>=gate['minimum_raw_minus_joint_pp' if c=='joint' else 'minimum_raw_minus_each_control_pp']
        if stage=='B':gates[c+'_CI']=v['CI95_pp'][0]>1e-10
    gates['two_positive_domains']=sum(v>1e-10 for v in contrasts['joint']['by_dataset_pp'].values())>=gate['minimum_positive_domains_vs_joint'];gates['worst_domain']=min(contrasts['joint']['by_dataset_pp'].values())>=gate['worst_domain_vs_joint_min_pp']-1e-10
    result=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),stage=stage,config=cfg,accuracy=accuracy,contrasts=contrasts,gates=gates,continue_gate_met=all(gates.values()),episodes=rows);write(run/f'stage_{stage}_summary.json',result);m['status']=stage+'_pending_audit';m['CPU_'+stage+'_summary_seconds']=time.monotonic()-started;m[stage+'_summary_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:v for k,v in result.items() if k not in ['config','episodes']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','A','B']);p.add_argument('--summary',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    elif a.summary:summarize(a.run.resolve(),a.stage)
    else:execute(a.run.resolve(),a.stage)
