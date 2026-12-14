"""Restore fixed checkpoints, extract spatial statistics, and evaluate fixed gates."""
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
import torch.nn.functional as TF
import compare_adaptation as base
from run_atha_specificity import new_model,state_hash
from run_attention_mode_diagnostic import full_parameter_hash
from spatial_statistics import token_kernels,readouts

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(line) for line in Path(p).read_text().splitlines()]


def prepare():
    start=time.monotonic();cfg=read(ROOT/'experiments/configs/spatial_statistics_diagnostic.json');source=ROOT/cfg['source_run'];old=read(source/'metadata.json')
    assert read(source/'audit.json')['status']=='passed';tasks=read(source/'tasks.json');registry=read(source/'images.json');selected={}
    for task in tasks:
        for field in ['output','adapters']:assert base.sha256(task['cached'][field])==task['cached'][field+'_sha256']
        for key in task['image_keys']:
            if key in selected:continue
            record=registry[key];assert base.sha256(record['path'])==record['sha256']
            with Image.open(record['path']) as image:image.verify()
            selected[key]=record
    assert len(tasks)==80
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_spatial_statistics');run.mkdir(exist_ok=False)
    files=['scripts/spatial_statistics.py','scripts/run_spatial_statistics_diagnostic.py','scripts/audit_spatial_statistics_diagnostic.py','tests/test_spatial_statistics.py',
           'scripts/layer_information.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py','scripts/atha_specificity.py','scripts/run_attention_mode_diagnostic.py','scripts/attention_mode_diagnostic.py',
           'experiments/configs/spatial_statistics_diagnostic.json','docs/literature/spatial_statistics_20261019.json'];hashes={}
    for p in files:hashes[p]=base.sha256(ROOT/p);shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',selected)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    m=dict(status='frozen',config=cfg,source_hashes=hashes,tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),source_metadata_sha256=base.sha256(source/'metadata.json'),source_audit_sha256=base.sha256(source/'audit.json'),
           weights=old['weights'],weights_sha256=old['weights_sha256'],source_provenance=old['source_provenance'],imported_source_sha256=old['imported_source_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,stages={},CPU_stages={},failures=[],
           CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],thread_environment={key:os.environ.get(key) for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES']},
           unique_images=len(selected),new_neural_fits=0,baseline_parameters_changed=False)
    write(run/'metadata.json',m);assert m['CPU_prepare_seconds']<=120;print(run,flush=True)


def capture(model,params,images):
    patches=[];global_features=[]
    def tokens(_module,_inputs,output):
        raw=output.detach().transpose(0,1)[:,1:]
        projected=model.image_encoder.ln_post(raw)@model.image_encoder.proj
        patches.append(TF.normalize(projected.float(),dim=-1).cpu().numpy())
    def global_hook(_module,_inputs,output):
        global_features.append(TF.normalize(output.detach().float(),dim=-1).cpu().numpy())
    handles=[model.image_encoder.transformer.resblocks[-1].register_forward_hook(tokens),model.image_encoder.register_forward_hook(global_hook)]
    try:logits=base.predict(model,params,images,10).numpy()
    finally:
        for handle in handles:handle.remove()
    t=np.concatenate(patches);f=np.concatenate(global_features)
    assert t.shape==(len(images),196,512) and f.shape==(len(images),512)
    assert np.isfinite(t).all();np.testing.assert_allclose(np.linalg.norm(t,axis=2),1,atol=2e-6,rtol=0)
    return dict(tokens=t,F=f,logits=logits)


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=900-sum(r['elapsed_seconds'] for r in m['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed900seconds GPU-stage budget including smoke')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    record=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=record
    def save():record['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h
        for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        source=ROOT/cfg['source_run'];assert base.sha256(source/'metadata.json')==m['source_metadata_sha256'] and base.sha256(source/'audit.json')==m['source_audit_sha256']
        assert base.sha256(ROOT/m['weights'])==m['weights_sha256']
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        record.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);record['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json');tasks=[next(t for t in tasks if t['dataset']==d and t['episode_id']==eid) for d in cfg['datasets'] for eid in cfg['episode_ids']]
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in cfg['datasets']]
        registry=read(run/'images.json');outdir=run/(stage+'_outputs');outdir.mkdir(exist_ok=False)
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for task in tasks:
                begin=time.monotonic();torch.cuda.reset_peak_memory_stats();keys=task['image_keys'][:30] if stage=='smoke' else task['image_keys'];xs=[]
                for key in keys:
                    item=registry[key];assert base.sha256(item['path'])==item['sha256']
                    with Image.open(item['path']) as image:xs.append(transform(image.convert('RGB')))
                images=torch.stack(xs).cuda();prior=task['cached'];assert base.sha256(prior['adapters'])==prior['adapters_sha256'] and base.sha256(prior['output'])==prior['output_sha256']
                adapters=torch.load(prior['adapters'],map_location='cpu',weights_only=True)
                with (run/(stage+'_'+task['task_id']+'.log')).open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(task,clip_state)
                assert state_hash(initial,names)==prior['initial_adapters_sha256'] and state_hash(adapters['trained'],names)==prior['trained_adapters_sha256']
                for name,p in model.named_parameters():
                    if name in names:torch.testing.assert_close(p.detach().cpu(),adapters['initial'][name],atol=0,rtol=0)
                output={};evidence={};state_kernels={}
                for state in ['frozen','adapted']:
                    if state=='adapted':
                        model.train()
                        with torch.no_grad():
                            for name,p in model.named_parameters():
                                if name in names:p.copy_(adapters['trained'][name])
                    model.eval();model.requires_grad_(False);before=full_parameter_hash(model)
                    observed=capture(model,params,images)
                    with np.load(prior['output']) as old:
                        np.testing.assert_array_equal(observed['F'],old[state+'_F'][:len(keys)])
                        np.testing.assert_array_equal(observed['logits'],old['initial_logits' if state=='frozen' else 'native_logits'][:len(keys)])
                    if stage=='smoke':
                        repeated=capture(model,params,images)
                        for key in observed:np.testing.assert_array_equal(repeated[key],observed[key])
                    kernels=token_kernels(observed['tokens'],keys,'cuda');state_kernels[state]=kernels
                    if stage=='smoke':
                        from audit_spatial_statistics_diagnostic import independent_token_kernels
                        independent=independent_token_kernels(observed['tokens'],keys)
                        for key,value in kernels.items():np.testing.assert_allclose(value,independent[key],atol=1e-9,rtol=0)
                    after=full_parameter_hash(model);assert before==after
                    evidence[state]=dict(all_parameter_hash_before=before,all_parameter_hash_after=after,native_logits_and_global_features_exact=True,repeated_capture_exact=stage=='smoke')
                    output.update({state+'_'+key:value for key,value in observed.items()});output.update({state+'_kernel_'+key:value for key,value in kernels.items()})
                if stage=='smoke':
                    with np.load(prior['output']) as old:
                        subset={key:old[key][:len(keys)] for key in old.files if key.startswith('adapted_')}
                        scores=readouts(output['adapted_F'],state_kernels,subset,np.repeat(np.arange(5),5))
                        assert all(value.shape==(30,5) and np.isfinite(value).all() for value in scores.values())
                path=outdir/(task['task_id']+'.npz');np.savez(path,**output);torch.cuda.synchronize()
                row=dict(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],output=str(path.relative_to(run)),output_sha256=base.sha256(path),output_bytes=path.stat().st_size,
                         source_adapters_sha256=prior['adapters_sha256'],query_labels_passed_to_model=False,new_neural_fits=0,evidence=evidence,seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();record['completed_tasks']+=1;save()
                del model,params,initial,adapters,observed,output,images,state_kernels,kernels;gc.collect();torch.cuda.empty_cache()
        record['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=record['completed_tasks'],seconds=record['elapsed_seconds'])),flush=True)
    except BaseException as error:
        record['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(error).__name__,message=str(error)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summarize(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['stages']['full']['status']=='completed';cfg=m['config'];tasks={t['task_id']:t for t in read(run/'tasks.json')};records=rows(run/'full_tasks.jsonl');assert len(records)==80
    target=np.repeat(np.arange(5),15);labels=np.repeat(np.arange(5),5);per=[];folder=run/'scores';folder.mkdir(exist_ok=False)
    for record in records:
        task=tasks[record['task_id']];assert base.sha256(run/record['output'])==record['output_sha256']
        with np.load(run/record['output']) as z,np.load(task['cached']['output']) as old:
            kernels={state:{key.replace(state+'_kernel_',''):z[key] for key in z.files if key.startswith(state+'_kernel_')} for state in ['frozen','adapted']}
            scores=readouts(z['adapted_F'],kernels,old,labels);scores['native']=z['adapted_logits']
            accuracy={key:float(100*np.mean(value[25:].argmax(1)==target)) for key,value in scores.items()}
            file=folder/(task['task_id']+'.npz');np.savez_compressed(file,**scores)
        per.append(dict(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],accuracy_pp=accuracy,scores=str(file.relative_to(run)),scores_sha256=base.sha256(file)))
    rng=np.random.default_rng(2090);ix=np.concatenate([rng.choice(np.arange(d*20,(d+1)*20),(4000,20)) for d in range(4)],axis=1);comparisons={};gates={}
    references=['native','F_original','F_balanced','B_original','B_balanced','F_RBF','mean','diag','channel','flat','flat_square','shuffle_mean']
    for ref in references:
        delta=np.array([r['accuracy_pp']['spatial']-r['accuracy_pp'][ref] for r in per]);lo,hi=np.percentile(delta[ix].mean(1),[2.5,97.5])
        comparisons[ref]=dict(delta_pp=float(delta.mean()),paired95=[float(lo),float(hi)],per_episode_pp=delta.tolist())
        gates[ref]=bool(round(float(delta.mean()),12)>=(1 if ref in ['native','F_original','F_balanced'] else .5) and round(float(lo),12)>0)
    by_dataset={d:{key:float(np.mean([r['accuracy_pp'][key] for r in per if r['dataset']==d])) for key in per[0]['accuracy_pp']} for d in cfg['datasets']}
    changes=[round(v['spatial']-v['native'],12) for v in by_dataset.values()];gates['positive_domains']=sum(v>0 for v in changes)>=2;gates['worst_domain']=min(changes)>=-1
    s=dict(status='fixed_gate_evaluated_pending_audit',run=str(run),config=cfg,macro_accuracy_pp={key:float(np.mean([r['accuracy_pp'][key] for r in per])) for key in per[0]['accuracy_pp']},
           by_dataset=by_dataset,per_episode=per,comparisons=comparisons,gates=gates,continue_gate_met=all(gates.values()),GPU_seconds_including_smoke=sum(r['elapsed_seconds'] for r in m['stages'].values()),new_neural_fits=0)
    write(run/'summary.json',s);seconds=time.monotonic()-start;m['CPU_stages']['summary']=dict(status='completed',elapsed_seconds=seconds,command=[sys.executable,*sys.argv]);m['status']='summarized_pending_audit';write(run/'metadata.json',m)
    assert seconds<=900;print(json.dumps(dict(macro_accuracy_pp=s['macro_accuracy_pp'],gates=gates,continue_gate_met=s['continue_gate_met'],CPU_summary_seconds=seconds)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);args=p.parse_args()
    if args.prepare:prepare()
    elif args.stage=='summary':summarize(args.run.resolve())
    else:execute(args.run.resolve(),args.stage)
