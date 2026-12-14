"""Bounded numerical-training control, with fixed independent confirmation tasks."""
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
from loss_scaled_training import fit,scores

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/loss_scaled_training.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
    assert read(parent/'summary.json')['numerical_recovery_gate_passed']
    seedparent=ROOT/cfg['support_seed_parent'];assert read(seedparent/'independent_audit.json')['status']=='passed'
    oldtasks={t['disk']+'_'+str(t['episode_id']):t for t in read(seedparent/'tasks.json')}
    rows={r['task_id']:r for r in map(json.loads,(seedparent/'full_conditions.jsonl').read_text().splitlines()) if r['support_group']=='A' and r['training_seed']==0}
    tasks=[];images=read(parent/'images.json')
    for t in read(parent/'tasks.json'):
        o=oldtasks[t['disk']+'_'+str(t['episode_id'])];row=rows[o['task_id']]
        keys=[f"{t['disk']}:{i}" for g in ['A','B','C'] for rr in o['supports'][g] for i in rr];assert keys==t['support_keys']
        assert row['trained_adapters_sha256']==t['cached']['trained_adapters_sha256'] and row['initial_adapters_sha256']==t['cached']['initial_adapters_sha256']
        cp=seedparent/row['logits'];assert base.sha256(cp)==row['logits_sha256']
        old=t['cached'];cached={k:old[k] for k in ['adapters','adapters_sha256','initial_adapters_sha256','trained_adapters_sha256']};cached.update(logits=str(cp),logits_sha256=row['logits_sha256'])
        tasks.append({k:t[k] for k in ['task_id','dataset','disk','episode_id','class_names','initialization_seed','optimizer_seed']}|dict(stage='pilot',inference_keys=keys,parts={'A':[0,25],'B':[25,50],'C':[50,75]},cached=cached))
    for dataset in cfg['datasets']:
        source=pm['source_provenance'][dataset];disk=source['disk'];ip=ROOT/'datasets'/disk/'novel.json';mp=ip.with_name('episodes_5shot_seed0.json');index,manifest=base.load_manifest(ip,mp)
        assert base.sha256(ip)==source['index_sha256'] and base.sha256(mp)==source['manifest_sha256']
        for eid in cfg['conditional_confirmation']['episode_ids']:
            ep=manifest['episodes'][eid];ids=[i for group in ['support','query'] for rr in ep[group] for i in rr];assert len(ids)==len(set(ids))==100
            keys=[f'{disk}:{i}' for i in ids]
            for i,key in zip(ids,keys):
                path=Path(index['image_names'][i]);images.setdefault(key,dict(disk=disk,image_id=i,path=str(path),sha256=base.sha256(path)))
            tasks.append(dict(task_id=f'{disk}_ep{eid}',dataset=dataset,disk=disk,episode_id=eid,class_names=[source['prompts_by_class_id'][c] for c in ep['class_ids']],
                              initialization_seed=eid,optimizer_seed=100000000+eid,stage='confirmation',inference_keys=keys,parts={'A':[0,25],'query':[25,100]},assignments=ep))
    assert len(tasks)==16
    # Only registry images actually referenced in this run are retained.
    used={k for t in tasks for k in t['inference_keys']};images={k:images[k] for k in sorted(used)}
    for item in images.values():
        assert base.sha256(item['path'])==item['sha256']
        with Image.open(item['path']) as im:im.verify()
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_loss_scaled_training');run.mkdir()
    paths=['scripts/loss_scaled_training.py','scripts/run_loss_scaled_training.py','scripts/audit_loss_scaled_training.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py','experiments/configs/loss_scaled_training.json'];hashes={}
    for p in paths:hashes[p]=base.sha256(ROOT/p);shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images)
    for n,cmd in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git.diff',['git','diff','--no-ext-diff','HEAD']),('git-status.txt',['git','status','--short'])]:(run/n).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    prior=[]
    for p in cfg.get('prior_attempts',[]):
        oldm=read(ROOT/p/'metadata.json');prior.append(dict(run=p,metadata_sha256=base.sha256(ROOT/p/'metadata.json'),GPU_seconds=sum(s['elapsed_seconds'] for s in oldm['stages'].values()),stages=oldm['stages'],failures=oldm['failures']))
    m=dict(status='registered',config=cfg,source_hashes=hashes,tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),parent_metadata_sha256=base.sha256(parent/'metadata.json'),parent_audit_sha256=base.sha256(parent/'audit.json'),
           support_seed_audit_sha256=base.sha256(seedparent/'independent_audit.json'),source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-begin,stages={},failures=[],prior_attempts=prior,query_label_tuning=False,target_unlabeled_adaptation=False)
    assert m['CPU_prepare_seconds']<=120;write(run/'metadata.json',m);print(run,flush=True)


def prediction(model,params,x):
    count=len(x);padding=(-count)%15
    xx=torch.cat([x,x[-padding:]]) if padding else x
    return base.predict(model,params,xx,15).numpy()[:count]


def immutable(model,initial,names):
    assert all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)


def execute(run,stage):
    begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='pilot':assert m['stages']['smoke']['status']=='completed'
    if stage=='confirmation':assert read(run/'pilot_summary.json')['continue_gate_passed'] and read(run/'pilot_audit.json')['status']=='passed'
    cap=cfg['conditional_confirmation']['GPU_total_seconds_max'] if stage=='confirmation' else cfg['budget']['GPU_total_seconds_smoke_and_pilot']
    spent=0 if stage=='confirmation' else sum(s['elapsed_seconds'] for s in m['stages'].values())+sum(s['GPU_seconds'] for s in m['prior_attempts']);assert cap-spent>0
    def timeout(*_):raise TimeoutError('FixedstageGPUcap')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,cap-spent)
    rec=dict(status='running',completed_tasks=0,completed_fits=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-begin;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h==base.sha256(run/Path(p).name)
        for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        assert base.sha256(ROOT/m['weights'])==m['weights_sha256'];cs=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        tasks=[t for t in read(run/'tasks.json') if t['stage']==('pilot' if stage=='smoke' else stage)];images=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        out=run/(stage+'_outputs');out.mkdir()
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for t in tasks:
                start=time.monotonic();torch.cuda.reset_peak_memory_stats();xs=[]
                for key in t['inference_keys']:
                    item=images[key];assert base.sha256(item['path'])==item['sha256']
                    with Image.open(item['path']) as im:xs.append(transform(im.convert('RGB')))
                x=torch.stack(xs).cuda();y=torch.arange(5,device='cuda').repeat_interleave(5);checks={};native_fit=None
                with contextlib.redirect_stdout(open(run/(stage+'_'+t['task_id']+'_model.log'),'w')):model,params,initial,names=new_model(t,cs)
                initial_hash=state_hash(initial,names);initial_probe=prediction(model,params,x);base.restore(model,initial)
                if stage=='smoke':
                    stock=base.train_support(model,params,x[:25],y,'joint',4,t['optimizer_seed']);stockstate=base.snapshot(model);rec['completed_fits']+=1
                    base.restore(model,initial);native_fit=fit(model,params,x[:25],y,4,t['optimizer_seed'],1);rec['completed_fits']+=1
                    for n,p in model.named_parameters():torch.testing.assert_close(p,stockstate[n].to(p.device),atol=0,rtol=0)
                    checks['scale1_stock4step_bitexact']=True;native=prediction(model,params,x)
                elif stage=='pilot':
                    old=t['cached'];assert base.sha256(old['adapters'])==old['adapters_sha256'] and base.sha256(old['logits'])==old['logits_sha256'];archive=torch.load(old['adapters'],map_location='cpu',weights_only=True)
                    assert initial_hash==state_hash(archive['initial'],names)==old['initial_adapters_sha256']
                    with torch.no_grad():
                        for n,p in model.named_parameters():
                            if n in names:p.copy_(archive['trained'][n])
                    immutable(model,initial,names);native=prediction(model,params,x)
                    with np.load(old['logits']) as z:np.testing.assert_array_equal(native,z['adapted'][:75]);np.testing.assert_array_equal(initial_probe,z['initial'][:75])
                    checks['cached_native75logits_bitexact']=True;checks['initial75logits_bitexact']=True
                    if t['episode_id']==0 and t['dataset'] in ['CropDiseases','ChestX']:
                        base.restore(model,initial);native_fit=fit(model,params,x[:25],y,100,t['optimizer_seed'],1);rec['completed_fits']+=1
                        for n,p in model.named_parameters():
                            if n in names:torch.testing.assert_close(p,archive['trained'][n].to(p.device),atol=0,rtol=0)
                        np.testing.assert_array_equal(prediction(model,params,x),native);checks['native100step_refit_bitexact']=True
                else:
                    native_fit=fit(model,params,x[:25],y,100,t['optimizer_seed'],1);rec['completed_fits']+=1;native=prediction(model,params,x)
                base.restore(model,initial);immutable(model,initial,names)
                info=fit(model,params,x[:25],y,4 if stage=='smoke' else 100,t['optimizer_seed'],cfg['fixed_scale']);rec['completed_fits']+=1
                if native_fit is not None:
                    np.testing.assert_array_equal(info['first_logits'],native_fit['first_logits']);assert info['permutation_sha256']==native_fit['permutation_sha256'];checks['firstforward_and_order_bitexact']=True
                immutable(model,initial,names);trained=base.snapshot(model);adapters=out/(t['task_id']+'_adapters.pt');torch.save(dict(initial={n:initial[n] for n in names},trained={n:trained[n] for n in names}),adapters)
                scaled=prediction(model,params,x);base.restore(model,initial);np.testing.assert_array_equal(prediction(model,params,x),initial_probe);checks['restore_initial_function_bitexact']=True
                path=out/(t['task_id']+'.npz');np.savez_compressed(path,native=native,loss_scaled=scaled,initial=initial_probe)
                info['first_logits']=info['first_logits'].tolist()
                if native_fit is not None:native_fit['first_logits']=native_fit['first_logits'].tolist()
                row=dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],scores={k:scores(v,t['parts']) for k,v in [('native',native),('loss_scaled',scaled)]},checks=checks,training=info,native_validation_training=native_fit,
                         initial_adapters_sha256=initial_hash,trained_adapters_sha256=state_hash(trained,names),frozen_parameters_unchanged=True,original_query_observations_used=stage=='confirmation',
                         query_labels_passed_to_model=False,heldout_labels_passed_to_training=False,output=str(path.relative_to(run)),output_sha256=base.sha256(path),adapters=str(adapters.relative_to(run)),adapters_sha256=base.sha256(adapters),
                         seconds=time.monotonic()-start,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_tasks']+=1;save()
                del model,params,initial,names,x,trained,info,native_fit,initial_probe,native,scaled;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=rec['completed_tasks'],fits=rec['completed_fits'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','pilot','confirmation']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
