"""Frozen finite factorial driver. E outcomes are evaluated only after all formal fits."""
import argparse
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import torch
import compare_adaptation as base
import response_native_anchor as method
from run_evidence_response_intervention import quiet_model,verify
from run_atha_specificity import state_hash
from run_kd_image_binding import pack_attention_tensor,unpack_attention_tensor
from run_kd_readout_replication import ROOT,read,write,sha,timer
from student_evidence_response import npdata,predict,softmax,image_tensors
from run_response_input_coverage import endpoint

def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]

def freeze(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='CPU_ready_GPU_driver_pending' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    timer(m['config']['budget']['CPU_prepare_seconds']);verify(run,m)
    smoke=method.cpu_smoke();write(run/'implementation_CPU_smoke.json',smoke)
    new=['scripts/response_native_anchor.py','scripts/run_response_native_anchor.py','scripts/audit_response_native_anchor.py',
         'scripts/pipeline_response_native_anchor.py','scripts/curate_response_native_anchor.py']
    for f in new:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst);m['source_hashes'][f]=sha(ROOT/f)
    for name,cmd in [('implementation_git-status.txt',['git','status','--short']),('implementation_git.diff',['git','diff','--binary'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT));m['artifacts'][name]=sha(run/name)
    m['artifacts']['implementation_CPU_smoke.json']=sha(run/'implementation_CPU_smoke.json')
    m.update(status='registered_before_GPU',implementation_registered_UTC=datetime.now(timezone.utc).isoformat(),
        CPU_freeze_seconds=time.monotonic()-start,freeze_command=[sys.executable,*sys.argv],pending='GPU smoke,full-path replays,formal fits,CPU analysis andaudit',formal_outcomes_opened=False)
    write(run/'metadata.json',m);write(run/'registered_metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=m['status'],CPU_smoke=smoke),flush=True)

def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];b=cfg['budget'];assert stage not in m['stages']
    for previous in {'replay':['smoke'],'full':['smoke','replay']}.get(stage,[]):assert m['stages'][previous]['status']=='completed'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(b['physical_GPU'])
    assert os.environ.get('PYTORCH_CUDA_ALLOC_CONF')==cfg['runtime_allocator_config']
    left=b['GPU_total_seconds_including_all_attempts']-sum(v['elapsed_seconds'] for v in m['stages'].values());assert left>0
    timer(left);begin=time.monotonic();progress=dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv],
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','PYTORCH_CUDA_ALLOC_CONF','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},peak_GPU_reserved_bytes=0)
    m['stages'][stage]=progress
    def save():
        progress['elapsed_seconds']=time.monotonic()-begin;progress['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert progress['peak_host_RSS_bytes']<=b['host_memory_GiB']*2**30
        if torch.cuda.is_initialized():progress['peak_GPU_reserved_bytes']=max(progress['peak_GPU_reserved_bytes'],torch.cuda.max_memory_reserved())
        write(run/'metadata.json',m)
    save()
    try:
        verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(b['GPU_memory_GiB']*2**30/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=b['minimum_free_GiB']*2**30
        progress.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        tasks=read(run/'tasks.json');images=read(run/'images.json');inputs={x['task_id']:x for x in read(run/'inputs.json')}
        if stage!='full':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        splits=read(run/'splits.json');targets=npdata(run/'targets.npz');outdir=run/(stage+'_outputs');outdir.mkdir()
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor,unpack_attention_tensor),(run/(stage+'_conditions.jsonl')).open('x') as stream:
            for task in tasks:
                tid=task['task_id'];item=inputs[tid];split=splits[tid]
                views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions']);assert hashes==item['input_hashes']
                packet={k:targets[tid+'__'+k] for k in ['point_q','real','shuffled','native_anchor']}
                labels=torch.arange(5,device='cuda').repeat_interleave(5)
                conditions=list(cfg['archived_conditions']) if stage=='replay' else cfg['new_conditions']
                for condition in conditions:
                    tick=time.monotonic();save();torch.cuda.reset_peak_memory_stats();model,params,initial,names=quiet_model(task,state)
                    if stage=='smoke':
                        base.configure_trainable(model,'joint',params);ids=split['U40'][:5];block=views[ids].cuda()
                        tech=method.technical_anchor_check(model,params,block,packet['native_anchor'][ids])
                        write(outdir/(tid+'_'+condition+'_technical.json'),tech);del block
                    steps=b['smoke_steps'] if stage=='smoke' else cfg['training']['steps']
                    trace=method.train(model,params,views,labels,packet,split['denominator'],split,condition,steps,task['optimizer_seed'],cfg['training'])
                    trained={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
                    assert len(trained)==145 and all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                    ih=state_hash(initial,names);th=state_hash(trained,names);assert ih==task['cached']['initial_adapters_sha256']
                    if stage=='replay':
                        ref=item['controls'][condition];assert th==ref['trained_hash']
                        ck=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True)
                        assert all(torch.equal(v,ck['trained'][n]) for n,v in trained.items());del ck
                    model.eval();packed=torch.cat([views[:,0],views[:,1:].reshape(200,3,224,224)]);logits=predict(model,params,packed)
                    if stage=='replay':np.testing.assert_array_equal(logits[:100],npdata(item['controls'][condition]['path'],['original'])['original'])
                    if stage=='smoke':np.testing.assert_array_equal(predict(model,params,packed[:10]),logits[:10])
                    path=outdir/(tid+'_'+condition+'.npz');np.savez_compressed(path,original=logits[:100],changed=logits[100:].reshape(100,2,5))
                    cp=path.with_name(path.stem+'_adapters.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),cp)
                    tp=path.with_suffix('.json');write(tp,trace);torch.cuda.synchronize()
                    row=dict(task_id=tid,dataset=task['dataset'],condition=condition,steps=steps,
                        output=str(path.relative_to(run)),output_sha256=sha(path),adapters=str(cp.relative_to(run)),adapters_sha256=sha(cp),
                        trajectory=str(tp.relative_to(run)),trajectory_sha256=sha(tp),initial_adapters_sha256=ih,trained_adapters_sha256=th,
                        frozen_parameters_exact=True,initialization_seed=task['initialization_seed'],optimizer_seed=task['optimizer_seed'],
                        labeled_rows=list(range(25)),heldout_E_used_for_adaptation=False,query_labels_passed_to_model=False,
                        target_unlabeled_adaptation=True,no_changed_image_hard_labels=True,replay_exact=stage=='replay',
                        seconds=time.monotonic()-tick,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row['peak_GPU_reserved_bytes']<=b['GPU_memory_GiB']*2**30
                    stream.write(json.dumps(row)+'\n');stream.flush();progress['completed_fits']+=1;save()
                    print(json.dumps(dict(stage=stage,completed_fits=progress['completed_fits'],elapsed_seconds=progress['elapsed_seconds'])),flush=True)
                    del model,params,initial,trained,packed,logits;gc.collect();torch.cuda.empty_cache()
                del views,labels
        progress['status']='completed';m['status']=stage+'_completed';save()
        print(dict(status=m['status'],seconds=progress['elapsed_seconds']),flush=True)
    except BaseException as e:
        progress['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

def statistics(episodes,cfg):
    ds=cfg['datasets'];draw=np.random.default_rng(cfg['statistics']['seed']).integers(4,size=(8000,4,4))
    def values(name,key):return np.array([[e['metrics'][name][key] for e in episodes if e['dataset']==d] for d in ds])
    def report(v,level=.95):
        assert v.shape==(4,4);boot=np.stack([v[i,draw[:,i]].mean(1) for i in range(4)]).mean(0);tail=(1-level)/2
        return dict(mean=float(v.mean()),interval_level=level,interval=np.quantile(boot,[tail,1-tail]).tolist(),by_dataset={d:float(v[i].mean()) for i,d in enumerate(ds)})
    names=list(episodes[0]['metrics']);profiles={c:{k:report(values(c,k)) for k in episodes[0]['metrics'][c]} for c in names}
    a=lambda n:values(n,'E_accuracy_pp')
    primary={
        'real_anchor_minus_anchor_only':a('real_response_anchor')-a('anchor_only'),
        'real_anchor_minus_shuffled_anchor':a('real_response_anchor')-a('shuffled_response_anchor'),
        'anchor_by_real_response_interaction':(a('real_response_anchor')-a('anchor_only'))-(a('real_response')-a('point_only')),
        'real_anchor_minus_native':a('real_response_anchor')-a('native')}
    secondary={
        'anchor_by_real_vs_shuffled_interaction':(a('real_response_anchor')-a('shuffled_response_anchor'))-(a('real_response')-a('shuffled_response')),
        'anchor_only_minus_point_only':a('anchor_only')-a('point_only'),
        'real_anchor_minus_real_response':a('real_response_anchor')-a('real_response'),
        'real_anchor_minus_real_E_common_MSE':values('real_response_anchor','E_common_MSE')-values('real_response','E_common_MSE'),
        'real_anchor_minus_real_E_native_KL':values('real_response_anchor','E_native_KL')-values('real_response','E_native_KL')}
    return dict(profiles=profiles,primary_accuracy_contrasts={k:report(v,cfg['statistics']['primary_interval']) for k,v in primary.items()},secondary_contrasts={k:report(v) for k,v in secondary.items()})

def analyze(run):
    begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    timer(cfg['budget']['CPU_analysis_seconds']);verify(run,m)
    inputs={x['task_id']:x for x in read(run/'inputs.json')};splits=read(run/'splits.json');targets=npdata(run/'targets.npz')
    formal={(r['task_id'],r['condition']):r for r in rows(run/'full_conditions.jsonl')};episodes=[]
    parent={e['task_id']:e for e in read(ROOT/cfg['parent_run']/'summary.json')['episodes']}
    def logp(z):
        a=z.astype(float)-np.max(z,axis=-1,keepdims=True);return a-np.log(np.exp(a).sum(-1,keepdims=True))
    for task in read(run/'tasks.json'):
        tid=task['task_id'];item=inputs[tid];split=splits[tid];E=np.array(split['E']);U=np.array(split['U40'])
        packet={k:targets[tid+'__'+k] for k in ['point_q','real','shuffled','native_anchor']};teacher=npdata(run/item['teacher_path'])
        native=npdata(item['native']['path']);nlog=logp(native['original']);nprob=np.exp(nlog);metrics={};fits={};changes={}
        truth=(E-25)//15;nc=native['original'][E].argmax(-1)==truth
        for c in ['native']+list(cfg['archived_conditions'])+cfg['new_conditions']:
            if c=='native':z=native
            elif c in cfg['archived_conditions']:z=npdata(item['controls'][c]['path'])
            else:z=npdata(run/formal[tid,c]['output'])
            scope='U40_shuffled' if c.startswith('shuffled') else 'U40'
            metrics[c],fits[c]=endpoint(z,teacher,packet,split,scope)
            lp=logp(z['original']);kn=np.sum(nprob*(nlog-lp),axis=1)
            y=np.eye(5)[np.arange(25)//5];mixed=.5*y+.5*packet['point_q']
            metrics[c].update(U_native_KL=float(kn[U].mean()),E_native_KL=float(kn[E].mean()),
                S_point_target_KL=float(np.mean(np.sum(mixed*(np.log(mixed)-lp[:25]),axis=1))))
            correct=z['original'][E].argmax(-1)==truth;changes[c]=dict(breaks=int((nc&~correct).sum()),rescues=int((~nc&correct).sum()))
        for c,old in [('native','native'),('real_response','U40'),('shuffled_response','U40_shuffled')]:
            for key in ['E_accuracy_pp','E_common_MSE']:assert abs(metrics[c][key]-parent[tid]['metrics'][old][key])<1e-12
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],metrics=metrics,fit_checks=fits,native_changes=changes))
    s=dict(status='completed_pending_audit',**statistics(episodes,cfg),episodes=episodes,protocol=cfg['protocol'],
        target_unlabeled_adaptation=True,query_labels_used_for_training=False,heldout_E_used_for_adaptation=False,new_method_claim=False)
    write(run/'summary.json',s);m.update(status='completed_pending_audit',summary_sha256=sha(run/'summary.json'),CPU_analysis_seconds=time.monotonic()-begin,
        analysis_command=[sys.executable,*sys.argv],formal_outcomes_opened=True);write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=m['status'],primary=s['primary_accuracy_contrasts']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--freeze',action='store_true');p.add_argument('--stage',choices=['smoke','replay','full']);p.add_argument('--analyze',action='store_true');a=p.parse_args();run=a.run.resolve()
    freeze(run) if a.freeze else (analyze(run) if a.analyze else execute(run,a.stage))
