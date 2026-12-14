"""One missing joint-baseline seed control; native adaptation remains unchanged."""
import argparse
import contextlib
import copy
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
from support_negative_class_distillation import train
from run_kd_readout_replication import ROOT,read,write,sha,timer

CONFIG=ROOT/'experiments/configs/kd_seed_ensemble_control.json'
STAGES=['smoke','replay','full']


def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]


def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256']


def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    source,score=ROOT/cfg['source_run'],ROOT/cfg['score_run'];pm=read(source/'metadata.json');sm=read(score/'metadata.json')
    for p,m in [(source,pm),(score,sm)]:
        assert m['status']=='completed_audited' and read(p/'audit.json')['status']=='passed' and sha(p/'audit.json')==m['audit_sha256']
    tasks=read(source/'tasks.json');images=read(source/'images.json');score_tasks=read(score/'tasks.json');scores={r['task_id']:r for r in read(score/'outputs.json')}
    assert len(tasks)==72 and all(sum(t['dataset']==d for t in tasks)==18 for d in cfg['datasets'])
    assert [t['task_id'] for t in tasks]==[t['task_id'] for t in score_tasks]
    parents=[source/p for p in ['metadata.json','audit.json','tasks.json','images.json']]+[score/p for p in ['metadata.json','audit.json','tasks.json','outputs.json']]
    for t,u in zip(tasks,score_tasks):
        for k in ['assignments','image_keys','class_names','initialization_seed','optimizer_seed']:assert t[k]==u[k]
        assert len(set(t['image_keys']))==100 and t['episode_id'] in range(2,20)
        for k in ['output','adapters']:
            assert sha(t['cached'][k])==t['cached'][k+'_sha256'];parents.append(Path(t['cached'][k]))
        p=score/scores[t['task_id']]['path'];assert sha(p)==scores[t['task_id']]['sha256'];parents.append(p)
    for key,row in images.items():
        assert sha(row['path'])==row['sha256']
        with Image.open(row['path']) as image:image.verify()
    assert sha(ROOT/pm['weights'])==pm['weights_sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_kd_seed_ensemble_control');run.mkdir()
    sources=['scripts/run_kd_seed_ensemble_control.py','scripts/audit_kd_seed_ensemble_control.py','scripts/run_kd_readout_replication.py',
             'scripts/compare_adaptation.py','scripts/run_atha_specificity.py','scripts/resolution_information.py',
             'scripts/support_negative_class_distillation.py','scripts/audit_support_negative_class_distillation.py',
             str(CONFIG.relative_to(ROOT)),'docs/literature/kd_seed_ensemble_control_20261020.json','docs/EXPERIMENT_RULES.md']
    for p in sources:
        dst=run/'source'/p;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dst)
    for p,v in [('tasks.json',tasks),('images.json',images),('score_inputs.json',scores)]:write(run/p,v)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes={str(p):sha(p) for p in parents},
           artifact_hashes={p:sha(run/p) for p in ['tasks.json','images.json','score_inputs.json']},weights=pm['weights'],weights_sha256=pm['weights_sha256'],
           imported_source_sha256=pm['imported_source_sha256'],source_provenance=pm['source_provenance'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,CUDA_build=torch.version.cuda,numpy=np.__version__,
           CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],stages={},failures=[],data_images_verified=len(images))
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(run=str(run.relative_to(ROOT)),status='registered',CPU_prepare_seconds=m['CPU_prepare_seconds'],verified_images=len(images)),flush=True)


def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(cfg['budget']['physical_GPU'])
    if stage!='smoke':assert m['stages']['smoke']['status']=='completed'
    if stage=='full':assert m['stages']['replay']['status']=='completed'
    used=sum(v['elapsed_seconds'] for k,v in m['stages'].items() if k in STAGES)
    remaining=cfg['budget']['GPU_total_seconds_including_smoke_replay_full']-used;assert remaining>0;timer(remaining)
    start=time.monotonic();record=dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=record
    def save():
        record['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=cfg['budget']['minimum_free_GiB']*1024**3
        record.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);record['preprocessing']=repr(transform)
        tasks,images=read(run/'tasks.json'),read(run/'images.json')
        if stage!='full':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        out=run/(stage+'_outputs');out.mkdir()
        with (run/(stage+'_conditions.jsonl')).open('x') as stream:
            for t in tasks:
                keys=t['image_keys'][:25] if stage=='smoke' else t['image_keys'];xx=[]
                for key in keys:
                    row=images[key];assert sha(row['path'])==row['sha256']
                    with Image.open(row['path']) as image:xx.append(transform(image.convert('RGB')))
                x=torch.stack(xx).cuda();y=torch.arange(5,device='cuda').repeat_interleave(5)
                conditions=['original_trace','original_stock','new_seed_a','new_seed_b'] if stage=='smoke' else ['original_replay'] if stage=='replay' else ['new_seed']
                pairs={}
                for condition in conditions:
                    begin=time.monotonic();torch.cuda.reset_peak_memory_stats();tt=copy.deepcopy(t)
                    if condition.startswith('new_seed'):
                        tt['initialization_seed']+=cfg['seed_shift'];tt['optimizer_seed']+=cfg['seed_shift']
                    with (run/f'{stage}_{t["task_id"]}_{condition}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        model,params,initial,names=new_model(tt,state)
                    assert set(names)==set(t['cached']['trainable_names']) and len(names)==145
                    ih=state_hash(initial,names)
                    if condition.startswith('new_seed'):assert ih!=t['cached']['initial_adapters_sha256']
                    else:assert ih==t['cached']['initial_adapters_sha256']
                    steps=4 if stage=='smoke' else 100
                    trace=base.train_support(model,params,x[:25],y,'joint',steps,tt['optimizer_seed']) if condition=='original_stock' else train(model,params,x[:25],y,None,steps,tt['optimizer_seed'])
                    trained={n:v.detach().cpu().clone() for n,v in model.named_parameters() if n in names}
                    assert all(torch.equal(v.detach().cpu(),initial[n]) for n,v in model.named_parameters() if n not in names)
                    logits,F=capture(model,params,x,224,10);th=state_hash(trained,names)
                    if stage=='smoke':
                        if condition=='original_stock':assert pairs['original_trace']==(ih,th)
                        if condition=='new_seed_b':assert pairs['new_seed_a']==(ih,th)
                        pairs[condition]=(ih,th)
                        again,ff=capture(model,params,x,224,10);np.testing.assert_array_equal(logits,again);np.testing.assert_array_equal(F,ff)
                    if stage=='replay':
                        assert th==t['cached']['trained_adapters_sha256']
                        with np.load(t['cached']['output']) as cached:
                            np.testing.assert_array_equal(logits,cached['native_logits']);np.testing.assert_array_equal(F,cached['adapted_F'])
                    path=out/(t['task_id']+'_'+condition+'.npz');np.savez_compressed(path,logits=logits,F=F)
                    checkpoint=path.with_suffix('.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),checkpoint)
                    trajectory=path.with_suffix('.json');write(trajectory,trace);torch.cuda.synchronize()
                    row=dict(task_id=t['task_id'],dataset=t['dataset'],condition=condition,output=str(path.relative_to(run)),output_sha256=sha(path),
                             adapters=str(checkpoint.relative_to(run)),adapters_sha256=sha(checkpoint),trajectory=str(trajectory.relative_to(run)),trajectory_sha256=sha(trajectory),
                             initial_adapters_sha256=ih,trained_adapters_sha256=th,steps=steps,initialization_seed=tt['initialization_seed'],optimizer_seed=tt['optimizer_seed'],
                             options=t['cached']['options'],training_support_indices=list(range(25)),frozen_parameters_exact=True,query_labels_passed_to_model=False,
                             query_images_used_for_training=False,teacher_used=False,seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row['peak_GPU_reserved_bytes']<=5*1024**3
                    stream.write(json.dumps(row)+'\n');stream.flush();record['completed_fits']+=1;save()
                    if stage!='full' or record['completed_fits']%12==0:print(dict(stage=stage,completed_fits=record['completed_fits'],elapsed_seconds=record['elapsed_seconds']),flush=True)
                    del model,params,initial,trained;gc.collect();torch.cuda.empty_cache()
                del x
        record['status']='completed';m['status']=stage+'_completed';save()
        print(dict(stage=stage,status='completed',fits=record['completed_fits'],elapsed_seconds=record['elapsed_seconds']),flush=True)
    except BaseException as e:
        record['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def norm(z):
    z=np.asarray(z,float);z=z-z.mean(1,keepdims=True);den=np.linalg.norm(z,axis=1,keepdims=True);assert (den>1e-12).all();return z/den


def statistics(rows,cfg):
    arrays={c:np.array([[r['correct'][c] for r in rows if r['dataset']==d] for d in cfg['datasets']],float) for c in cfg['conditions']}
    draw=np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(8000,4,18))
    def stat(v,level):
        boot=np.stack([v[j][draw[:,j]].mean(1) for j in range(4)]).mean(0)*100/75;tail=(1-level)/2
        return dict(mean_pp=float(v.mean()*100/75),interval_level=level,CI_pp=np.quantile(boot,[tail,1-tail]).tolist(),by_dataset_pp={d:float(v[j].mean()*100/75) for j,d in enumerate(cfg['datasets'])})
    primary={a+'__minus__'+b:stat(arrays[a]-arrays[b],.975) for a,b in cfg['statistics']['primary']}
    equivalence=stat(arrays['J_plus_RAW_full']-arrays['J_plus_new_seed'],.90)
    equivalence['within_prespecified_half_pp']=bool(equivalence['CI_pp'][0]>-.5 and equivalence['CI_pp'][1]<.5)
    return dict(accuracy={c:stat(v,.95) for c,v in arrays.items()},primary=primary,equivalence=equivalence,
                secondary={'new_seed__minus__native':stat(arrays['new_seed']-arrays['native'],.95),
                           'J_plus_RAW_flat__minus__J_plus_new_seed':stat(arrays['J_plus_RAW_flat']-arrays['J_plus_new_seed'],.95)})


def summarize(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed';timer(cfg['budget']['CPU_summary_seconds']);check(run,m)
    fits={r['task_id']:r for r in lines(run/'full_conditions.jsonl')};old=read(run/'score_inputs.json');source=ROOT/cfg['score_run'];rows=[];truth=np.arange(75)//15
    (run/'fusion_outputs').mkdir();fusion_records=[]
    for t in read(run/'tasks.json'):
        tid=t['task_id'];r=fits[tid]
        with np.load(run/r['output']) as z:new=z['logits'][25:].astype(float)
        with np.load(source/old[tid]['path']) as z:raw={k:z[k].astype(float) for k in ['joint','RAW_full','RAW_flat','NORM_full','NORM_flat','NORM_permuted','CLIP_KD']}
        scores={'native':raw['joint'],'new_seed':new,'J_plus_new_seed':(norm(raw['joint'])+norm(new))/2}
        for k in raw:
            if k!='joint':scores['J_plus_'+k]=(norm(raw['joint'])+norm(raw[k]))/2
        path=run/'fusion_outputs'/(tid+'.npz');np.savez_compressed(path,**scores);fusion_records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
        predictions={c:z.argmax(1) for c,z in scores.items()};correct={c:p==truth for c,p in predictions.items()}
        for c,z in scores.items():
            if c.startswith('J_plus_'):
                other=new if c=='J_plus_new_seed' else raw[c[len('J_plus_'):]]
                agreement=other.argmax(1)==predictions['native'];assert np.all(predictions[c][agreement]==predictions['native'][agreement])
        rows.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],correct={c:int(x.sum()) for c,x in correct.items()},
                         rescued={c:int(np.sum(x&~correct['native'])) for c,x in correct.items()},broken={c:int(np.sum(~x&correct['native'])) for c,x in correct.items()}))
    result=statistics(rows,cfg);assert abs(result['accuracy']['native']['mean_pp']-65.87037037037038)<1e-10
    assert abs(result['accuracy']['J_plus_RAW_full']['mean_pp']-66.75925925925925)<1e-10
    write(run/'episodes.json',rows);write(run/'fusion_records.json',fusion_records);result.update(status='completed_pending_audit',run=str(run.relative_to(ROOT)),config=cfg,per_episode_results='episodes.json',scope='One fixedseed matchedtwo-CLIPcontrol onreuseddevelopmenttasks;no newmethod orindependentconfirmation.')
    write(run/'summary.json',result);m.update(status='completed_pending_audit',CPU_summary_seconds=time.monotonic()-start,summary_command=[sys.executable,*sys.argv]);write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=m['status'],CPU_summary_seconds=m['CPU_summary_seconds']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',type=Path);parser.add_argument('--stage',choices=STAGES+['summary']);args=parser.parse_args()
    if args.prepare:prepare()
    elif args.stage=='summary':summarize(args.run.resolve())
    else:execute(args.run.resolve(),args.stage)
