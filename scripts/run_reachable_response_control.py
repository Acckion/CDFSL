"""Run one known-state positive control using the unchanged registered trainer."""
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
from run_kd_image_binding import pack_attention_tensor,unpack_attention_tensor
from run_kd_readout_replication import ROOT,read,write,sha,timer
from run_atha_specificity import state_hash
from student_evidence_response import image_tensors,npdata,predict

def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def logp(z):
    a=np.asarray(z,dtype=float);a=a-a.max(-1,keepdims=True);return a-np.log(np.exp(a).sum(-1,keepdims=True))

def metrics(original,changed,packet,allowed,den,refs):
    assert original.shape==(65,5) and changed.shape==(65,2,5) and allowed[:25]==list(range(25))
    resp=np.exp(logp(changed-original[:,None]))-.2
    target=packet['real'][allowed];lp=logp(original)
    mix=.5*np.eye(5)[np.arange(25)//5]+.5*packet['point_q']
    q=packet['native_anchor'][allowed[25:]]
    values=dict(S_point_target_KL=float(np.mean(np.sum(mix*(np.log(mix)-lp[:25]),1))),
        S_response_MSE=float(np.mean((resp[:25]-target[:25])**2)/den),
        U_response_MSE=float(np.mean((resp[25:]-target[25:])**2)/den),
        U_retention_KL=float(np.mean(np.sum(q*(np.log(q)-lp[25:]),1))))
    return dict(**values,joint_reference_fit=all(values[k]<v for k,v in refs.items()))

def predict_allowed(model,params,views,split):
    # Preserve the archived300-slot/batch10 layout. Unused E slots explicitly
    # repeat support row0,so no E image is forwarded or scored.
    packed=torch.cat([views[:,0],views[:,1:].reshape(200,3,224,224)])
    E=split['E'];packed[E]=views[0,0]
    packed[[100+2*i for i in E]]=views[0,1]
    packed[[101+2*i for i in E]]=views[0,2]
    allowed=list(range(25))+split['U40']
    with torch.no_grad():z=predict(model,params,packed)
    assert z.shape==(300,5)
    original=z[:100][allowed];changed=z[100:].reshape(100,2,5)[allowed]
    return original,changed,allowed

def freeze(run):
    begin=time.monotonic();m=read(run/'metadata.json')
    assert m['status']=='cached_witness_checked_GPU_driver_pending' and m['ready_for_GPU_implementation']
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';verify(run,m)
    bank=npdata(run/'targets.npz');checks=[];prepared={x['task_id']:x for x in read(run/'witness_summary.json')['witnesses']}
    for item in read(run/'inputs.json'):
        tid=item['task_id'];w=npdata(run/item['witness_path']);allowed=w['allowed_rows'].tolist();packet={k:bank[tid+'__'+k] for k in ['point_q','real','native_anchor']}
        v=metrics(w['original'][allowed],w['changed'][allowed],packet,allowed,read(run/'splits.json')[tid]['denominator'],m['config']['endpoint_references'])
        for k in m['config']['endpoint_references']:assert abs(v[k]-prepared[tid]['witness'][k])<1e-12
        assert v['joint_reference_fit'];checks.append(dict(task_id=tid,metrics=v))
    path=Path(__file__).resolve();name=str(path.relative_to(ROOT));dest=run/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    m['source_hashes'][name]=sha(path)
    m.update(status='registered_before_GPU',stages={},formal_outcomes_opened=False,
        implementation=dict(driver=name,trainer='scripts/response_native_anchor.py',internal_condition='real_response_anchor',external_condition='RAW_self_reference',
            unchanged_point_targets=True,unchanged_denominator=True,CPU_analysis_cap_seconds=120,CPU_audit_cap_seconds=120,
            inference_padding='300slots inoldpositions,batch10;105unusedEslots repeatS0correspondingview;only195allowedviews retained;no Eimageprediction.',
            CPU_smoke=method.cpu_smoke(),CPU_witness_metric_checks=checks),CPU_freeze_seconds=time.monotonic()-begin,freeze_command=[sys.executable,*sys.argv])
    write(run/'metadata.json',m);write(run/'registered_metadata.json',m)
    print(dict(status=m['status'],future_GPU_cap_seconds=m['config']['budget']['prospective_total_GPU_seconds_including_failures']),flush=True)

def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];b=cfg['budget'];assert stage not in m['stages']
    order=['witness','smoke','replay','full']
    for p in order[:order.index(stage)]:assert m['stages'][p]['status']=='completed'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(b['prospective_physical_GPU'])
    assert os.environ.get('PYTORCH_CUDA_ALLOC_CONF')=='expandable_segments:True'
    left=b['prospective_total_GPU_seconds_including_failures']-sum(x['elapsed_seconds'] for x in m['stages'].values());assert left>0
    timer(left);begin=time.monotonic();progress=dict(status='running',completed_fits=0,completed_witnesses=0,command=[sys.executable,*sys.argv],
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','PYTORCH_CUDA_ALLOC_CONF','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    m['stages'][stage]=progress
    def save():
        progress['elapsed_seconds']=time.monotonic()-begin;progress['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert progress['peak_host_RSS_bytes']<b['prospective_host_memory_GiB']*2**30
        if torch.cuda.is_initialized():progress['peak_GPU_reserved_bytes']=torch.cuda.max_memory_reserved()
        write(run/'metadata.json',m)
    save()
    try:
        verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(b['prospective_allocator_GiB']*2**30/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=3.1*2**30
        progress.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict();tasks=read(run/'tasks.json')
        if stage=='replay':tasks=[t for t in tasks if t['dataset'] in ['CropDiseases','ChestX']]
        images=read(run/'images.json');items={x['task_id']:x for x in read(run/'inputs.json')};splits=read(run/'splits.json');bank=npdata(run/'targets.npz')
        out=run/(stage+'_outputs');out.mkdir()
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor,unpack_attention_tensor),(run/(stage+'_conditions.jsonl')).open('x') as stream:
            for task in tasks:
                tick=time.monotonic();tid=task['task_id'];item=items[tid];split=splits[tid];assert sha(item['probe_input_path'])==item['probe_input_sha256']
                views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions']);assert hashes==item['input_hashes']
                packet={k:bank[tid+'__'+k] for k in ['point_q','real','native_anchor']}
                assert sha(run/item['witness_path'])==item['witness_sha256'];expected=npdata(run/item['witness_path'])
                model,params,initial,names=quiet_model(task,state);torch.cuda.reset_peak_memory_stats();technical=None
                if stage=='witness':
                    ref=item['reference'];assert sha(ref['checkpoint'])==ref['checkpoint_sha256'];ck=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True)
                    assert all(torch.equal(initial[n],ck['initial'][n]) for n in names)
                    with torch.no_grad():
                        for n,p in model.named_parameters():
                            if n in names:p.copy_(ck['trained'][n].to(device=p.device,dtype=p.dtype))
                    assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==ref['trained_hash']
                    del ck;trained_hash=ref['trained_hash'];steps=0;trace=None
                else:
                    if stage=='smoke':
                        base.configure_trainable(model,'joint',params);ids=split['U40'][:5];block=views[ids].cuda()
                        technical=method.technical_anchor_check(model,params,block,packet['native_anchor'][ids]);del block
                    steps=b['smoke_steps'] if stage=='smoke' else cfg['future_execution']['steps']
                    internal='point_only' if stage=='replay' else 'real_response_anchor'
                    labels=torch.arange(5,device='cuda').repeat_interleave(5)
                    trace=method.train(model,params,views,labels,packet,split['denominator'],split,internal,steps,task['optimizer_seed'],
                        dict(response_weight=cfg['future_execution']['response_weight'],anchor_weight=cfg['future_execution']['retention_weight']))
                    trained={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
                    assert all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                    trained_hash=state_hash(trained,names)
                    if stage=='replay':
                        ref=item['reference'];assert trained_hash==ref['trained_hash'];ck=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True)
                        assert all(torch.equal(v,ck['trained'][n]) for n,v in trained.items());del ck
                    cp=out/(tid+'_adapters.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),cp)
                    tp=out/(tid+'_trajectory.json');write(tp,trace)
                model.eval();original,changed,allowed=predict_allowed(model,params,views,split)
                metric=metrics(original,changed,packet,allowed,split['denominator'],cfg['endpoint_references'])
                if stage in ['witness','replay']:
                    np.testing.assert_array_equal(original,expected['original'][allowed]);np.testing.assert_array_equal(changed,expected['changed'][allowed])
                if stage=='witness':assert metric['joint_reference_fit']
                op=out/(tid+'.npz');np.savez_compressed(op,original=original,changed=changed,allowed_rows=np.array(allowed))
                row=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],condition='RAW_self_reference' if stage!='replay' else 'point_only_path_replay',steps=steps,
                    output=str(op.relative_to(run)),output_sha256=sha(op),initial_hash=state_hash(initial,names),trained_hash=trained_hash,
                    initialization_seed=task['initialization_seed'],optimizer_seed=task['optimizer_seed'],E_image_forwards=0,padding_forwards=105,allowed_view_forwards=195,
                    inference_count_scope='Endpointpredictiononly;excludestrainingandtechnicalforwards.',
                    technical=technical,cached_outputs_byte_exact=stage in ['witness','replay'],parameters_byte_exact=stage=='replay',metrics=metric if stage=='witness' else None)
                if trace is not None:row.update(trajectory=str(tp.relative_to(run)),trajectory_sha256=sha(tp),adapters=str(cp.relative_to(run)),adapters_sha256=sha(cp),frozen_parameters_exact=True)
                torch.cuda.synchronize();row.update(seconds=time.monotonic()-tick,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                assert row['peak_GPU_reserved_bytes']<=b['prospective_allocator_GiB']*2**30
                stream.write(json.dumps(row)+'\n');stream.flush()
                progress['completed_witnesses' if stage=='witness' else 'completed_fits']+=1;save()
                print(dict(stage=stage,completed=progress['completed_witnesses'] if stage=='witness' else progress['completed_fits'],elapsed_seconds=progress['elapsed_seconds']),flush=True)
                del model,params,initial,views,original,changed,expected
                if trace is not None:del trace,trained,labels
                gc.collect();torch.cuda.empty_cache()
        progress['status']='completed';m['status']=stage+'_completed';save()
    except BaseException as e:
        progress['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

def analyze(run):
    begin=time.monotonic();m=read(run/'metadata.json');assert m['status']=='full_completed' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    timer(m['implementation']['CPU_analysis_cap_seconds']);verify(run,m);bank=npdata(run/'targets.npz');splits=read(run/'splits.json');results=[]
    for row in rows(run/'full_conditions.jsonl'):
        assert sha(run/row['output'])==row['output_sha256'];z=npdata(run/row['output']);tid=row['task_id'];allowed=z['allowed_rows'].tolist();assert allowed==list(range(25))+splits[tid]['U40']
        packet={k:bank[tid+'__'+k] for k in ['point_q','real','native_anchor']}
        v=metrics(z['original'],z['changed'],packet,allowed,splits[tid]['denominator'],m['config']['endpoint_references'])
        results.append(dict(task_id=tid,dataset=row['dataset'],metrics=v))
    s=dict(status='completed_pending_audit',results=results,joint_reference_fit_tasks=sum(x['metrics']['joint_reference_fit'] for x in results),tasks=4,
        scope='Fourfixeddevelopmenttasks,S/U endpoint fitonly;noEclassification ornewmethodgain.',new_method_claim=False,goal_complete=False)
    write(run/'summary.json',s);m.update(status='completed_pending_audit',formal_outcomes_opened=True,CPU_analysis_seconds=time.monotonic()-begin,summary_sha256=sha(run/'summary.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=m['status']),flush=True)

def audit(run):
    begin=time.monotonic();m=read(run/'metadata.json');assert m['status']=='completed_pending_audit' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    timer(m['implementation']['CPU_audit_cap_seconds']);verify(run,m);cfg=m['config'];bank=npdata(run/'targets.npz');split=read(run/'splits.json');items={x['task_id']:x for x in read(run/'inputs.json')}
    total=0;max_response=0.;max_anchor=0.;max_soft=0.;max_endpoint=0.;endpoint_audit=[]
    for stage,count in [('witness',4),('smoke',4),('replay',2),('full',4)]:
        rr=rows(run/(stage+'_conditions.jsonl'));assert len(rr)==count and m['stages'][stage]['status']=='completed'
        for row in rr:
            tid=row['task_id'];sp=split[tid];allowed=list(range(25))+sp['U40'];E=set(sp['E']);den=sp['denominator'];item=items[tid]
            assert row['E_image_forwards']==0 and row['padding_forwards']==105 and row['allowed_view_forwards']==195
            for key in ['output','trajectory','adapters']:
                if key in row:assert sha(run/row[key])==row[key+'_sha256']
            raw=npdata(item['reference']['path']);rt=np.zeros((100,2,5));aq=np.zeros((100,5))
            # Reconstruct from the independent archivedfunction,not the cachedwitness packet.
            delta=raw['changed'][allowed].astype(float)-raw['original'][allowed,None,:].astype(float)
            ex=np.exp(delta-delta.max(-1,keepdims=True));rt[allowed]=ex/ex.sum(-1,keepdims=True)-.2
            ori=raw['original'][sp['U40']].astype(float);ex=np.exp(ori-ori.max(-1,keepdims=True));aq[sp['U40']]=ex/ex.sum(-1,keepdims=True)
            np.testing.assert_allclose(rt,bank[tid+'__real'],rtol=0,atol=1e-14);np.testing.assert_allclose(aq,bank[tid+'__native_anchor'],rtol=0,atol=1e-14)
            assert not np.count_nonzero(rt[list(E)]) and not np.count_nonzero(aq[np.r_[np.arange(25),sp['E']]])
            z=npdata(run/row['output']);assert z['allowed_rows'].tolist()==allowed and z['original'].shape==(65,5) and z['changed'].shape==(65,2,5)
            if stage in ['witness','replay']:
                np.testing.assert_array_equal(z['original'],raw['original'][allowed]);np.testing.assert_array_equal(z['changed'],raw['changed'][allowed])
            if stage=='smoke':assert row['technical']['status']=='passed'
            if stage!='witness':
                ck=torch.load(run/row['adapters'],map_location='cpu',weights_only=True);assert state_hash(ck['initial'],list(ck['initial']))==row['initial_hash']==item['reference']['initial_hash']
                assert state_hash(ck['trained'],list(ck['trained']))==row['trained_hash'];del ck
                if stage=='replay':assert row['trained_hash']==item['reference']['trained_hash']
                tr=read(run/row['trajectory']);assert len(tr['trajectory'])==row['steps']
                assert len(tr['actual_lora_optimizer_steps'])==144 and all(v==row['steps'] for v in tr['actual_lora_optimizer_steps'].values())
                for n,x in enumerate(tr['trajectory']):
                    assert x['step']==n and x['view']==n%2 and x['auxiliary_indices']==sp['schedules']['U40'][n] and not set(x['auxiliary_indices'])&E
                    order=x['support_permutation'];assert sorted(order)==list(range(25));tz=np.array(x['training_logits']);lp=logp(tz);q=bank[tid+'__point_q'][order].astype(np.float32)
                    soft=float(-np.sum(q*lp,1).mean());hard=float(-lp[np.arange(25),np.array(order)//5].mean())
                    max_soft=max(max_soft,abs(soft-x['softCE']));assert abs(soft-x['softCE'])<2e-6 and abs(hard-x['hardCE'])<.006
                    assert abs(x['point_loss']-(.5*x['hardCE']+.5*x['softCE']))<1e-6
                    ids=x['auxiliary_indices'];v=np.asarray(x['auxiliary_logits']);d=v[:,1].astype(float)-v[:,0].astype(float);p=np.exp(d-d.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
                    response=float(np.mean((p-.2-rt[ids,x['view']].astype(np.float32))**2)/den)
                    reference=aq[np.array(ids[10:])].astype(np.float32);anchor=float(np.mean(np.sum(reference*(np.log(reference.astype(float))-logp(v[10:,0])),1)))
                    max_response=max(max_response,abs(response-x['response_loss']));assert abs(response-x['response_loss'])<3e-5+1e-3*abs(response)
                    if stage!='replay':max_anchor=max(max_anchor,abs(anchor-x['anchor_loss']));assert abs(anchor-x['anchor_loss'])<3e-6+1e-5*abs(anchor)
                    aw=0. if stage=='replay' else 1.;rw=0. if stage=='replay' else .05
                    assert abs(x['total_loss']-(x['point_loss']+rw*x['response_loss']+aw*x['anchor_loss']))<1e-10;total+=1
            if stage=='full':
                p=np.exp(logp(z['changed'].astype(float)-z['original'][:,None].astype(float)))-.2
                mix=.5*np.eye(5)[np.arange(25)//5]+.5*bank[tid+'__point_q'];u=aq[sp['U40']]
                out=dict(S_point_target_KL=float(np.sum(mix*(np.log(mix)-logp(z['original'][:25])),1).mean()),S_response_MSE=float(np.square(p[:25]-rt[:25]).mean()/den),
                    U_response_MSE=float(np.square(p[25:]-rt[sp['U40']]).mean()/den),U_retention_KL=float(np.sum(u*(np.log(u)-logp(z['original'][25:])),1).mean()))
                target=next(v['metrics'] for v in read(run/'summary.json')['results'] if v['task_id']==tid)
                for k,v in out.items():max_endpoint=max(max_endpoint,abs(v-target[k]));assert abs(v-target[k])<1e-12
                assert target['joint_reference_fit']==all(out[k]<v for k,v in cfg['endpoint_references'].items());endpoint_audit.append(out)
    assert total==cfg['budget']['prospective_training_steps_total']==608
    gpu=sum(x['elapsed_seconds'] for x in m['stages'].values());assert gpu<=cfg['budget']['prospective_total_GPU_seconds_including_failures']
    a=dict(status='passed',actual_witness_forwards=4,smoke_fits=4,full_parameter_and_output_replays=2,formal_fits=4,training_steps_recalculated=total,
        max_response_loss_error=max_response,max_anchor_loss_error=max_anchor,max_softCE_error=max_soft,max_endpoint_error=max_endpoint,
        E_images_forwarded=0,E_truth_used=False,scope='Targets/losses/checkpoint bytes andendpoint reconstruction;not independent fullbackward rerun orproof aboutoriginalexternaltarget.')
    write(run/'audit.json',a);m.update(status='completed_audited',CPU_audit_seconds=time.monotonic()-begin,audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    s=read(run/'summary.json');d=dict(date='2026-10-22',status='completed_audited_pending_interpretation',run=str(run.relative_to(ROOT)),actual_settings=cfg,results=s['results'],joint_reference_fit_tasks=s['joint_reference_fit_tasks'],audit=a,
        resources=dict(GPU_seconds=gpu,GPU_cap_seconds=cfg['budget']['prospective_total_GPU_seconds_including_failures'],CPU_prepare_seconds=m['CPU_prepare_seconds'],CPU_analysis_seconds=m['CPU_analysis_seconds'],CPU_audit_seconds=m['CPU_audit_seconds'],
            peak_GPU_reserved_bytes=max(x['peak_GPU_reserved_bytes'] for x in m['stages'].values()),peak_host_RSS_bytes=max(x['peak_host_RSS_bytes'] for x in m['stages'].values())),
        provenance=dict(git_commit=m['git_commit'],source_hashes=m['source_hashes'],metadata_sha256=sha(run/'metadata.json'),targets_sha256=sha(run/'targets.npz'),inputs_sha256=sha(run/'inputs.json')),
        no_E_classification=True,new_method_claim=False,goal_complete=False,page_completion_note_pending=True)
    write(ROOT/'experiments/results/reachable_response_control_20261022.json',d)
    print(dict(status='completed_audited',formal_fits=4),flush=True)

def pipeline(run):
    m=read(run/'metadata.json');assert m['status']=='registered_before_GPU';path=run/'pipeline.json';assert not path.exists()
    p=dict(status='running',command=[sys.executable,*sys.argv],phases=[]);write(path,p)
    try:
        for phase in ['witness','smoke','replay','full','analysis','audit']:
            gpu=phase in ['witness','smoke','replay','full'];m=read(run/'metadata.json')
            args=[sys.executable,str(Path(__file__).resolve()),'--run',str(run)]+(['--stage',phase] if gpu else ['--analyze' if phase=='analysis' else '--audit'])
            env=dict(os.environ);env.update(CUDA_VISIBLE_DEVICES=str(m['config']['budget']['prospective_physical_GPU']) if gpu else '',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
            if gpu:env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
            timeout=m['config']['budget']['prospective_total_GPU_seconds_including_failures']-sum(x['elapsed_seconds'] for x in m['stages'].values()) if gpu else m['implementation']['CPU_analysis_cap_seconds' if phase=='analysis' else 'CPU_audit_cap_seconds']+30
            print(dict(phase=phase,status='started'),flush=True)
            with (run/('pipeline_'+phase+'.log')).open('x') as log:completed=subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
            p['phases'].append(dict(phase=phase,exit_code=completed.returncode,command=args));write(path,p);print(dict(phase=phase,status='completed' if completed.returncode==0 else 'failed',exit_code=completed.returncode),flush=True)
            if completed.returncode:raise RuntimeError('Pipeline phase failed: '+phase)
        p['status']='completed';write(path,p);print(dict(status='completed'),flush=True)
    except BaseException as e:
        p.update(status='failed',error=dict(type=type(e).__name__,message=str(e)));write(path,p);raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--freeze',action='store_true');g.add_argument('--stage',choices=['witness','smoke','replay','full']);g.add_argument('--analyze',action='store_true');g.add_argument('--audit',action='store_true');g.add_argument('--pipeline',action='store_true')
    a=p.parse_args();run=a.run.resolve()
    freeze(run) if a.freeze else (execute(run,a.stage) if a.stage else (analyze(run) if a.analyze else (audit(run) if a.audit else pipeline(run))))
