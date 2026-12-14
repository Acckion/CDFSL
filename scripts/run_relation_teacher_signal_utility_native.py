"""Locked support signals first; query labels are posthoc derivative outcomes."""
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
from relation_teacher_signal_utility_native import probe
from relation_weight_geometry import unpack,recover

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/relation_teacher_signal_utility_native.json'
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
    start=time.monotonic();timer(60);cfg=read(CONFIG);source=ROOT/cfg['VJP_run'];head=ROOT/cfg['head_run'];sm=read(source/'metadata.json');assert sm['status']=='completed_audited' and read(source/'audit.json')['status']=='passed';assert read(ROOT/cfg['weight_geometry_run']/'summary.json')['primary_gate_passed'] and read(ROOT/cfg['training_trajectory_run']/'summary.json')['primary_gate_passed'];tasks=read(source/'tasks.json');vjp={r['task_id']:r for r in rows(source/'full_records.jsonl') if r['state']=='native'};heads={r['task_id']:r for r in rows(head/'full_records.jsonl') if r['kind']=='joint'};allimages=read(head/'images.json');images={};parents=[p/f for p in [source,head,ROOT/cfg['weight_geometry_run'],ROOT/cfg['training_trajectory_run']] for f in ['metadata.json','audit.json','summary.json'] if (p/f).exists()]+[source/'tasks.json',source/'full_records.jsonl',head/'full_records.jsonl',head/'images.json']
    for t in tasks:
        tid=t['task_id'];vr=vjp[tid];hr=heads[tid]
        for parent,r,key in [(source,vr,'support_VJP'),(head,hr,'native_head')]:
            p=parent/r['path'];assert base.sha256(p)==r['sha256'];parents.append(p);t[key]=dict(path=str(p),sha256=r['sha256'],parameter_metadata=r.get('parameter_metadata'))
        assert base.sha256(t['cached']['adapters'])==t['cached']['adapters_sha256'];parents.append(Path(t['cached']['adapters']))
        for key in t['image_keys']:
            row=allimages[key];assert base.sha256(row['path'])==row['sha256']
            with Image.open(row['path']) as im:im.verify()
            images[key]=row
    failed=ROOT/cfg['technical_continuation']['failed_run'];fm=read(failed/'metadata.json');assert fm['status']=='technical_failure';assert abs(sum(v['elapsed_seconds'] for v in fm['stages'].values())-cfg['technical_continuation']['GPU_seconds_already_used'])<1e-9;parents += [failed/p for p in ['metadata.json','failure_detail.json','relation_teacher_signal_utility.json','relation_teacher_signal_utility.py','run_relation_teacher_signal_utility.py','audit_relation_teacher_signal_utility.py']]
    paths=['scripts/run_relation_teacher_signal_utility_native.py','scripts/relation_teacher_signal_utility_native.py','scripts/audit_relation_teacher_signal_utility_native.py','scripts/relation_weight_geometry.py','scripts/relation_interaction_vjp_exact.py','scripts/train_eval_gradient.py','scripts/relation_head_visibility.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py','experiments/configs/relation_teacher_signal_utility_native.json','docs/literature/relation_teacher_signal_utility_20261020.json','docs/EXPERIMENT_RULES.md'];run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_relation_teacher_signal_utility_native');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json']},source_provenance=sm['source_provenance'],imported_source_sha256=sm['imported_source_sha256'],weights=sm['weights'],weights_sha256=sm['weights_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],stages={},failures=[]));signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)
def execute(run,stage):
    m=read(run/'metadata.json');assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=300-m['config']['technical_continuation']['GPU_seconds_already_used']-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0;timer(remaining);started=time.monotonic();rec=dict(status='running',completed_states=0,new_states=0,reused_smoke_states=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3;rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']));clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform);images=read(run/'images.json');tasks=read(run/'tasks.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        reuse={r['task_id']:r for r in rows(run/'smoke_records.jsonl')} if stage=='full' else {};out=run/f'{stage}_outputs';out.mkdir()
        with (run/f'{stage}_records.jsonl').open('x') as stream:
            for t in tasks:
                tid=t['task_id']
                if tid in reuse:
                    stream.write(json.dumps({**reuse[tid],'reused_smoke':True})+'\n');stream.flush();rec['completed_states']+=1;rec['reused_smoke_states']+=1;save();continue
                begin=time.monotonic();xx=[]
                for key in t['image_keys']:
                    row=images[key];assert base.sha256(row['path'])==row['sha256']
                    with Image.open(row['path']) as im:xx.append(transform(im.convert('RGB')))
                x=torch.stack(xx).cuda();torch.cuda.reset_peak_memory_stats()
                with (run/f'{stage}_{tid}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(t,clip_state)
                assert state_hash(initial,names)==t['cached']['initial_adapters_sha256'];archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);wanted=archive['trained']
                with torch.no_grad():
                    for n,p in model.named_parameters():
                        if n in names:p.copy_(wanted[n])
                assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==state_hash(wanted,names)
                with np.load(t['support_VJP']['path']) as z:parent_raw=z['raw'].copy()
                with np.load(t['native_head']['path']) as z:text=z['Tnative'].copy();old_f=z['F'].copy();old_logits=z['logits'].copy()
                arrays,info=probe(model,params,x,text,parent_raw,old_f,old_logits,stage=='smoke');assert info['parameter_metadata']==t['support_VJP']['parameter_metadata'];p=out/f'{tid}.npz';np.savez(p,**arrays);torch.cuda.synchronize();row=dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],path=str(p.relative_to(run)),sha256=base.sha256(p),checkpoint_state_sha256=state_hash(wanted,names),query_rows_evaluated=list(range(25,100)),support_rows_with_labels_used_for_updates=[],steps=0,seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),**info);assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_states']+=1;rec['new_states']+=1;save();del model,params,initial,arrays,x,archive;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,states=rec['completed_states'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
def stat(cfg,tasks,values):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(83800).integers(2,size=(4000,4,2));b=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4
    return dict(mean=float(a.mean()),CI95=np.quantile(b,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def summarize(run):
    start=time.monotonic();timer(45);m=read(run/'metadata.json');assert m['status']=='full_completed';check(run,m);cfg=m['config'];tasks=read(run/'tasks.json');rr={r['task_id']:r for r in rows(run/'full_records.jsonl')};episodes=[]
    for t in tasks:
        tid=t['task_id'];r=rr[tid];archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)['trained'];meta=r['parameter_metadata']
        with np.load(run/r['path']) as z:qv=z['parameter_query_gradient'].copy()
        with np.load(t['support_VJP']['path']) as z:pv=z['parameter_plus'].copy();mv=z['parameter_minus'].copy()
        q=unpack(qv,meta);p=unpack(pv,meta);n=unpack(mv,meta);vectors=[[],[],[]];max_error=0.
        for item in meta:
            if not item['name'].endswith('w_lora_A'):continue
            prefix=item['name'][:-len('w_lora_A')];ak=prefix+'w_lora_A';bk=prefix+'w_lora_B';a=archive[ak].numpy().astype(np.float64);b=archive[bk].numpy().astype(np.float64)
            for j,g in enumerate([q,p,n]):
                v=recover(a,b,g[ak],g[bk]);max_error=max(max_error,float(np.sqrt(v['reconstruction_error_squared']/max(v['factor_gradient_norm_squared'],1e-30))));vectors[j].extend([v['E'].reshape(-1),v['F'].reshape(-1)])
        assert max_error<=2e-4;qw,pw,mw=[np.concatenate(v) for v in vectors];gn=dict(B=(pw-mw)/2,C=(pw+mw)/2,full=pw);alignment={};qnorm=float(np.linalg.norm(qw))
        for name,g in gn.items():
            norm=float(np.linalg.norm(g));dot=float(qw@g);alignment[name]=dict(cosine=dot/(qnorm*norm),inner_product=dot,teacher_gradient_norm=norm,query_gradient_norm=qnorm)
        episodes.append(dict(task_id=tid,dataset=t['dataset'],alignment=alignment,max_layer_factor_reconstruction_relative_error=max_error))
    values={name:stat(cfg,tasks,{r['task_id']:r['alignment'][name]['cosine'] for r in episodes}) for name in ['B','C','full']};b=values['B'];positive=sum(r['alignment']['B']['cosine']>0 for r in episodes);gates=dict(mean_B_at_least_point02=b['mean']>=.02,six_positive_episodes=positive>=6,three_positive_domains=sum(v>0 for v in b['by_dataset'].values())>=3,CI95_lower_positive=b['CI95'][0]>0,all_precision_and_chain_checks=True);result=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),alignment=values,positive_B_episodes=positive,gates=gates,teacher_B_utility_gate_passed=all(gates.values()),episodes=episodes);write(run/'summary.json',result);m['status']='computed_pending_audit';m['CPU_summary_seconds']=time.monotonic()-start;m['summary_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summarize(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
