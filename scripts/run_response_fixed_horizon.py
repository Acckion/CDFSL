"""One fixed 200-step adequacy check, with exact archived 100-step prefixes."""
import argparse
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
from datetime import datetime,timezone
import numpy as np
import torch

import compare_adaptation as base
import response_native_anchor as original
from response_fixed_horizon import train
from run_evidence_response_intervention import quiet_model,verify
from run_kd_image_binding import pack_attention_tensor,unpack_attention_tensor
from run_kd_readout_replication import ROOT,read,write,sha,timer
from run_atha_specificity import state_hash
from run_reachable_response_control import metrics,predict_allowed
from student_evidence_response import image_tensors,npdata

CONFIG=ROOT/'experiments/configs/response_fixed_horizon.json'


def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]


def prepare():
    started=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    parents={k:ROOT/p for k,p in cfg['parents'].items()};metas={k:read(p/'metadata.json') for k,p in parents.items()}
    for k,p in parents.items():
        assert metas[k]['status']=='completed_audited' and read(p/'audit.json')['status']=='passed';verify(p,metas[k])
    tasks=read(parents['known_reference']/'tasks.json');assert len(tasks)==4
    assert {t['dataset'] for t in tasks}==set(cfg['datasets']) and all(t['episode_id']==cfg['episode_id'] for t in tasks)
    images=read(parents['known_reference']/'images.json');splits=read(parents['known_reference']/'splits.json')
    taskmaps={k:{t['task_id']:t for t in read(p/'tasks.json')} for k,p in parents.items()}
    inputmaps={k:{v['task_id']:v for v in read(p/'inputs.json')} for k,p in parents.items()}
    rowmaps={}
    for family,parent in parents.items():
        rr=rows(parent/'full_conditions.jsonl')
        if family=='external_native':rr=[r for r in rr if r['condition']=='real_response_anchor']
        rowmaps[family]={r['task_id']:r for r in rr}
    values={};inputs=[];pins=[];source_hashes={}
    for family,parent in parents.items():
        for name,h in metas[family]['source_hashes'].items():
            if name in source_hashes:assert source_hashes[name]==h
            source_hashes[name]=h
        pins.extend(parent/f for f in ['metadata.json','audit.json','tasks.json','inputs.json','splits.json','targets.npz'])
        bank=npdata(parent/'targets.npz');sp=read(parent/'splits.json');im=read(parent/'images.json')
        for task in tasks:
            tid=task['task_id'];it=inputmaps[family][tid];row=rowmaps[family][tid]
            assert task==taskmaps[family][tid] and splits[tid]==sp[tid]
            assert it['probe_input_sha256']==inputmaps['known_reference'][tid]['probe_input_sha256']
            assert it['input_hashes']==inputmaps['known_reference'][tid]['input_hashes']
            for key in task['image_keys']:assert images[key]==im[key]
            for key in ['real','native_anchor','point_q']:values[tid+'__'+family+'__'+key]=bank[tid+'__'+key]
            cp=parent/row['adapters'];tp=parent/row['trajectory'];op=parent/row['output']
            for f,h in [(cp,row['adapters_sha256']),(tp,row['trajectory_sha256']),(op,row['output_sha256'])]:assert sha(f)==h;pins.append(f)
            assert sha(it['probe_input_path'])==it['probe_input_sha256'];pins.append(Path(it['probe_input_path']))
            trace=read(tp)['trajectory'];assert len(trace)==100
            rng=np.random.RandomState(task['optimizer_seed'])
            for step,r in enumerate(trace):
                assert r['step']==step and r['support_permutation']==rng.permutation(25).tolist()
                assert r['auxiliary_indices']==splits[tid]['schedules']['U40'][step] and r['auxiliary_RNG_unchanged']
            initial_hash=row.get('initial_hash',row.get('initial_adapters_sha256'))
            trained_hash=row.get('trained_hash',row.get('trained_adapters_sha256'))
            ck=torch.load(cp,map_location='cpu',weights_only=True)
            assert state_hash(ck['initial'],list(ck['initial']))==initial_hash
            assert state_hash(ck['trained'],list(ck['trained']))==trained_hash;del ck
            inputs.append(dict(task_id=tid,family=family,probe_input_path=it['probe_input_path'],probe_input_sha256=it['probe_input_sha256'],input_hashes=it['input_hashes'],
                               archived_checkpoint=str(cp),archived_checkpoint_sha256=sha(cp),archived_trajectory=str(tp),archived_trajectory_sha256=sha(tp),
                               archived_output=str(op),archived_output_sha256=sha(op),initial_hash=initial_hash,trained_hash_100=trained_hash))
    for task in tasks:
        tid=task['task_id'];np.testing.assert_array_equal(values[tid+'__known_reference__point_q'],values[tid+'__external_native__point_q'])
    assert len(inputs)==8
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_fixed_horizon');run.mkdir()
    for name in ['scripts/response_fixed_horizon.py','scripts/run_response_fixed_horizon.py',str(CONFIG.relative_to(ROOT)),
                 'docs/literature/response_horizon_scope_20261022.json','experiments/results/response_late_pairs_20261022.json']:
        source_hashes[name]=sha(ROOT/name)
    for name,h in source_hashes.items():
        assert sha(ROOT/name)==h;dest=run/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    for name,value in [('tasks.json',tasks),('images.json',images),('splits.json',splits),('inputs.json',inputs)]:write(run/name,value)
    np.savez_compressed(run/'targets.npz',**values)
    for name,command in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(command,cwd=ROOT))
    pm=metas['known_reference'];m=dict(status='registered_before_GPU',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        source_hashes=source_hashes,parent_hashes={str(p):sha(p) for p in pins},artifacts={f:sha(run/f) for f in ['tasks.json','images.json','splits.json','inputs.json','targets.npz']},
        weights=pm['weights'],weights_sha256=pm['weights_sha256'],imported_source_sha256=pm['imported_source_sha256'],source_provenance=pm['source_provenance'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,
        command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-started,stages={},failures=[],GPU_stage_wall_seconds={},formal_outcomes_opened=False,
        implementation='Checkpoint/RNG infrastructure only;unchanged loss and optimizer updates,auxiliaryschedulecycled after100. Original imported code untouched.')
    write(run/'metadata.json',m);write(run/'registered_metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=m['status'],formal_fits=8,steps=200,cap_seconds=3900)),flush=True)


def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];b=cfg['budget']
    assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(b['physical_GPU']) and os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True'
    remaining=b['total_GPU_seconds_including_failures']-sum(m['GPU_stage_wall_seconds'].values());assert remaining>b['termination_margin_seconds']
    def stop(*_):raise TimeoutError('Fixed GPU phase resource cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,remaining-b['termination_margin_seconds'])
    started=time.monotonic();progress=dict(status='running',completed_cases=0,optimizer_steps=0,prefixes_verified=0,command=[sys.executable,*sys.argv],
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','PYTORCH_CUDA_ALLOC_CONF','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    m['stages'][stage]=progress;m['status']=stage+'_running'
    def save():
        progress['elapsed_seconds']=time.monotonic()-started;progress['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert progress['peak_host_RSS_bytes']<b['host_memory_GiB']*2**30
        if torch.cuda.is_initialized():progress['peak_GPU_reserved_bytes']=torch.cuda.max_memory_reserved()
        write(run/'metadata.json',m)
    save()
    try:
        verify(run,m);torch.set_num_threads(b['CPU_threads']);torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(b['allocator_GiB']*2**30/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>3.1*2**30
        progress.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict();tasks=read(run/'tasks.json');images=read(run/'images.json');splits=read(run/'splits.json');bank=npdata(run/'targets.npz')
        ins={(i['task_id'],i['family']):i for i in read(run/'inputs.json')};out=run/(stage+'_outputs');out.mkdir()
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor,unpack_attention_tensor),(run/(stage+'_conditions.jsonl')).open('x') as stream:
            for task in tasks:
                tid=task['task_id'];split=splits[tid]
                for family in cfg['families']:
                    tick=time.monotonic();it=ins[(tid,family)];progress.update(current_task=tid,current_family=family,current_checkpoint_dir=str((out/(tid+'_'+family)).relative_to(run)));save()
                    views,hashes=image_tensors(task,images,read(it['probe_input_path'])['interventions']);assert hashes==it['input_hashes']
                    packet={k:bank[tid+'__'+family+'__'+k] for k in ['point_q','real','native_anchor']}
                    model,params,initial,names=quiet_model(task,state);labels=torch.arange(5,device='cuda').repeat_interleave(5)
                    header=dict(task_id=tid,family=family,initial_hash=it['initial_hash'],registered_metadata_sha256=sha(run/'registered_metadata.json'))
                    cpdir=out/(tid+'_'+family)
                    if stage=='smoke':
                        ref=original.train(model,params,views,labels,packet,split['denominator'],split,'real_response_anchor',2,task['optimizer_seed'],cfg['training'])
                        expected={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names};base.restore(model,initial)
                        first=train(model,params,views,labels,packet,split['denominator'],split,1,task['optimizer_seed'],cfg['training'],cpdir,header,[1])
                        cp1=Path(first['checkpoints'][1]['path']);base.restore(model,initial)
                        trace=train(model,params,views,labels,packet,split['denominator'],split,2,task['optimizer_seed'],cfg['training'],cpdir,header,[2],resume=cp1)
                        assert ref['trajectory']==trace['trajectory']
                        assert all(torch.equal(p.detach().cpu(),expected[n]) for n,p in model.named_parameters() if n in names)
                        row=dict(task_id=tid,dataset=task['dataset'],family=family,optimizer_steps=4,resume_and_original_byte_exact=True,
                                 checkpoint_1=str(cp1.relative_to(run)),checkpoint_1_sha256=sha(cp1),checkpoint_2=str(Path(trace['checkpoints'][2]['path']).relative_to(run)),
                                 checkpoint_2_sha256=trace['checkpoints'][2]['sha256'])
                        del expected,ref,first
                    else:
                        trace=train(model,params,views,labels,packet,split['denominator'],split,cfg['training']['steps'],task['optimizer_seed'],cfg['training'],cpdir,header,
                                    cfg['training']['checkpoint_steps'],prefix_expected={100:it['trained_hash_100']})
                        progress['prefixes_verified']+=1
                        assert all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                        assert all(v==200 for v in trace['actual_lora_optimizer_steps'].values())
                        model.eval();z200,v200,allowed=predict_allowed(model,params,views,split)
                        op200=cpdir/'endpoint200.npz';np.savez_compressed(op200,original=z200,changed=v200,allowed_rows=np.asarray(allowed))
                        base.restore(model,initial);cp100=Path(trace['checkpoints'][100]['path']);ck=torch.load(cp100,map_location='cpu',weights_only=True)
                        with torch.no_grad():
                            for n,p in model.named_parameters():
                                if n in names:p.copy_(ck['trained'][n].to(device=p.device,dtype=p.dtype))
                        del ck;model.eval();z100,v100,allowed100=predict_allowed(model,params,views,split);assert allowed100==allowed
                        archived=npdata(it['archived_output'])
                        a0=archived['original'][allowed] if len(archived['original'])==100 else archived['original']
                        av=archived['changed'][allowed] if len(archived['original'])==100 else archived['changed']
                        np.testing.assert_array_equal(z100,a0);np.testing.assert_array_equal(v100,av)
                        op100=cpdir/'endpoint100.npz';np.savez_compressed(op100,original=z100,changed=v100,allowed_rows=np.asarray(allowed))
                        row=dict(task_id=tid,dataset=task['dataset'],family=family,optimizer_steps=200,prefix_parameters_byte_exact=True,prefix_outputs_byte_exact=True,
                                 checkpoint_100=str(cp100.relative_to(run)),checkpoint_100_sha256=sha(cp100),
                                 checkpoint_200=str(Path(trace['checkpoints'][200]['path']).relative_to(run)),checkpoint_200_sha256=trace['checkpoints'][200]['sha256'],
                                 output_100=str(op100.relative_to(run)),output_100_sha256=sha(op100),output_200=str(op200.relative_to(run)),output_200_sha256=sha(op200),
                                 frozen_parameters_exact=True,E_image_forwards=0)
                        del z100,v100,z200,v200,archived,a0,av
                    tp=cpdir/'trajectory.json';write(tp,trace);row.update(trajectory=str(tp.relative_to(run)),trajectory_sha256=sha(tp))
                    torch.cuda.synchronize();row['seconds']=time.monotonic()-tick
                    stream.write(json.dumps(row)+'\n');stream.flush();progress['completed_cases']+=1;progress['optimizer_steps']+=row['optimizer_steps'];save()
                    print(json.dumps(dict(stage=stage,completed_cases=progress['completed_cases'],elapsed_seconds=progress['elapsed_seconds'])),flush=True)
                    del model,params,initial,labels,views,packet,trace
                    gc.collect();torch.cuda.empty_cache();assert torch.cuda.memory_allocated()<128*2**20
        progress['status']='completed';m['status']=stage+'_completed';save()
    except BaseException as exc:
        progress['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(exc).__name__,message=str(exc)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def logp(a):
    a=a-a.max(-1,keepdims=True)
    return a-np.log(np.exp(a).sum(-1,keepdims=True))


def analyze(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    timer(cfg['budget']['CPU_audit_seconds']);verify(run,m);bank=npdata(run/'targets.npz');splits=read(run/'splits.json');results=[]
    count=0;errs=dict(softCE=0.,response=0.,anchor=0.);ins={(i['task_id'],i['family']):i for i in read(run/'inputs.json')}
    for stage in ['smoke','full']:
        rr=rows(run/(stage+'_conditions.jsonl'));assert len(rr)==8 and m['stages'][stage]['status']=='completed'
        for row in rr:
            tid=row['task_id'];family=row['family'];sp=splits[tid];allowed=list(range(25))+sp['U40'];packet={k:bank[tid+'__'+family+'__'+k] for k in ['point_q','real','native_anchor']}
            assert sha(run/row['trajectory'])==row['trajectory_sha256'];tr=read(run/row['trajectory'])
            assert len(tr['trajectory'])==(2 if stage=='smoke' else 200)
            for step,r in enumerate(tr['trajectory']):
                assert r['step']==step and r['auxiliary_indices']==sp['schedules']['U40'][step%100] and r['view']==step%2
                assert not set(r['auxiliary_indices'])&set(sp['E']) and sorted(r['support_permutation'])==list(range(25))
                lp=logp(np.asarray(r['training_logits'],float));q=packet['point_q'][r['support_permutation']].astype(np.float32)
                soft=float(-(q*lp).sum(1).mean());err=abs(soft-r['softCE']);errs['softCE']=max(errs['softCE'],err);assert err<2e-6
                v=np.asarray(r['auxiliary_logits'],float);ids=r['auxiliary_indices'];rt=packet['real'][ids,step%2].astype(np.float32)
                response=float(np.square(np.exp(logp(v[:,1]-v[:,0]))-.2-rt).mean()/sp['denominator'])
                qq=packet['native_anchor'][ids[10:]].astype(np.float32);anchor=float((qq*(np.log(qq.astype(float))-logp(v[10:,0]))).sum(1).mean())
                errs['response']=max(errs['response'],abs(response-r['response_loss']));assert abs(response-r['response_loss'])<3e-5+1e-3*abs(response)
                errs['anchor']=max(errs['anchor'],abs(anchor-r['anchor_loss']));assert abs(anchor-r['anchor_loss'])<3e-6+1e-5*abs(anchor)
                assert abs(r['point_loss']-(.5*r['hardCE']+.5*r['softCE']))<1e-6
                assert abs(r['total_loss']-(r['point_loss']+.05*r['response_loss']+r['anchor_loss']))<1e-10
                assert r['auxiliary_RNG_unchanged'];count+=1
            if stage=='smoke':assert row['resume_and_original_byte_exact'];continue
            assert row['prefix_parameters_byte_exact'] and row['prefix_outputs_byte_exact'] and row['E_image_forwards']==0
            original_trace=read(ins[(tid,family)]['archived_trajectory'])['trajectory'];assert tr['trajectory'][:100]==original_trace
            endpoint={}
            for horizon in [100,200]:
                for key in ['checkpoint','output']:assert sha(run/row[key+'_'+str(horizon)])==row[key+'_'+str(horizon)+'_sha256']
                ck=torch.load(run/row['checkpoint_'+str(horizon)],map_location='cpu',weights_only=True)
                assert ck['step']==horizon and len(ck['records'])==horizon and len(ck['optimizers'])==2
                assert len(ck['optimizers'][1]['state'])==144
                assert all(int(st['step'])==horizon for st in ck['optimizers'][1]['state'].values())
                assert state_hash(ck['initial'],ck['names'])==ins[(tid,family)]['initial_hash']
                assert state_hash(ck['trained'],ck['names'])==ck['trained_hash']
                if horizon==100:assert ck['trained_hash']==ins[(tid,family)]['trained_hash_100']
                del ck
                z=npdata(run/row['output_'+str(horizon)]);assert z['allowed_rows'].tolist()==allowed
                endpoint[horizon]=metrics(z['original'],z['changed'],packet,allowed,sp['denominator'],cfg['endpoint_references'])
            results.append(dict(task_id=tid,dataset=row['dataset'],family=family,at100=endpoint[100],at200=endpoint[200],
                                delta_200_minus_100={k:endpoint[200][k]-endpoint[100][k] for k in cfg['endpoint_references']}))
    assert count==1616
    assert m['stages']['smoke']['optimizer_steps']+m['stages']['full']['optimizer_steps']==1632
    gpu=sum(m['GPU_stage_wall_seconds'].values());assert gpu<=cfg['budget']['total_GPU_seconds_including_failures']
    s=dict(status='completed_audited_pending_interpretation',run=str(run.relative_to(ROOT)),results=results,
           audit=dict(status='passed',formal_prefixes_byte_exact=8,smoke_resume_paths_byte_exact=8,trajectory_records_reconstructed=count,
                      actual_optimizer_steps_including_reference_smokes=1632,max_loss_reconstruction_errors=errs,E_image_forwards=0),
           resources=dict(GPU_stage_wall_seconds=gpu,GPU_cap_seconds=3900,CPU_audit_seconds=time.monotonic()-started,
                          peak_GPU_reserved_bytes=max(v['peak_GPU_reserved_bytes'] for v in m['stages'].values()),peak_host_RSS_bytes=max(v['peak_host_RSS_bytes'] for v in m['stages'].values())),
           protocol=cfg['protocol'],new_method_claim=False,goal_complete=False)
    write(run/'summary.json',s);m.update(status='completed_audited',formal_outcomes_opened=True,summary_sha256=sha(run/'summary.json'));write(run/'metadata.json',m)
    write(ROOT/'experiments/results/response_fixed_horizon_20261022.json',s);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(s,ensure_ascii=False),flush=True)


def pipeline(run):
    m=read(run/'metadata.json');assert m['status']=='registered_before_GPU'
    for stage in ['smoke','full']:
        m=read(run/'metadata.json');remaining=m['config']['budget']['total_GPU_seconds_including_failures']-sum(m['GPU_stage_wall_seconds'].values())
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(m['config']['budget']['physical_GPU']),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        started=time.monotonic()
        with (run/(stage+'.log')).open('w') as output:
            try:
                subprocess.run([sys.executable,__file__,stage,'--run',str(run)],cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,timeout=remaining,check=True)
            except BaseException as exc:
                m=read(run/'metadata.json');m['GPU_stage_wall_seconds'][stage]=time.monotonic()-started;m['status']='technical_failure'
                m['pipeline_error']=dict(stage=stage,type=type(exc).__name__,message=str(exc));write(run/'metadata.json',m);raise
        m=read(run/'metadata.json');m['GPU_stage_wall_seconds'][stage]=time.monotonic()-started;write(run/'metadata.json',m)
    analyze(run)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','smoke','full','analyze','pipeline']);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:
        assert a.run is not None
        {'smoke':lambda r:execute(r,'smoke'),'full':lambda r:execute(r,'full'),'analyze':analyze,'pipeline':pipeline}[a.stage](a.run.resolve())
