"""Prepare a cached known-state positive control; never invokes a model or CUDA."""
from datetime import datetime,timezone
import gc
import hashlib
import json
import math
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

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/reachable_response_control.json'
LITERATURE=ROOT/'docs/literature/reachable_response_control_20261022.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def state_hash(state):
    h=hashlib.sha256()
    for name in sorted(state):
        t=state[name].contiguous();h.update(name.encode());h.update(str(t.dtype).encode());h.update(t.numpy().tobytes())
    return h.hexdigest()
def logp(z):
    a=np.asarray(z,dtype=float);a=a-a.max(-1,keepdims=True);return a-np.log(np.exp(a).sum(-1,keepdims=True))
def kl(q,z):
    q=np.asarray(q,dtype=float);return np.sum(q*(np.log(q)-logp(z)),axis=-1)
def response(z,zv):return np.exp(logp(zv-np.asarray(z)[:,None,:]))-.2

def main():
    start=time.monotonic();cfg=read(CONFIG);assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_reachable_response_control');run.mkdir();(run/'source').mkdir();(run/'witness').mkdir()
    meta=dict(status='registered_CPU_preparation',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,torch=torch.__version__,environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source_hashes={},parent_hashes={},GPU_seconds=0,new_fits=0,failures=[])
    write(run/'metadata.json',meta)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU preparation budget')));signal.alarm(cfg['budget']['CPU_prepare_seconds'])
    try:
        parent=ROOT/cfg['parent_run'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
        sources={**pm['source_hashes'],str(Path(__file__).relative_to(ROOT)):sha(Path(__file__)),str(CONFIG.relative_to(ROOT)):sha(CONFIG),str(LITERATURE.relative_to(ROOT)):sha(LITERATURE)}
        for f,h in sources.items():
            assert sha(ROOT/f)==h;dest=run/'source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dest)
        meta['source_hashes']=sources;meta.update(weights=pm['weights'],weights_sha256=pm['weights_sha256'],source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'])
        tasks=read(parent/'tasks.json');inputs={x['task_id']:x for x in read(parent/'inputs.json')};splits=read(parent/'splits.json');bank=np.load(parent/'targets.npz')
        formal={(x['task_id'],x['condition']):x for x in [json.loads(s) for s in (parent/'full_conditions.jsonl').read_text().splitlines()]}
        selected=[t for t in tasks if t['episode_id']==cfg['prospective_GPU_episode_id']]
        assert [t['dataset'] for t in selected]==cfg['datasets']
        for d in cfg['datasets']:assert sorted(t['episode_id'] for t in tasks if t['dataset']==d)==cfg['CPU_witness_episode_ids']
        parentfiles=[parent/f for f in ['metadata.json','audit.json','tasks.json','inputs.json','splits.json','targets.npz','full_conditions.jsonl','images.json']]
        reports=[];packets={};newinputs=[];rounding_max=0.;independent_max=0.;states=0
        for task in tasks:
            tid=task['task_id'];item=inputs[tid];control=item['controls']['point_only'];split=splits[tid];den=split['denominator']
            path=Path(control['path']);cp=Path(control['checkpoint']);assert sha(path)==control['sha256'] and sha(cp)==control['checkpoint_sha256'];parentfiles.extend([path,cp])
            ck=torch.load(cp,map_location='cpu',weights_only=True);assert len(ck['initial'])==len(ck['trained'])==145
            assert state_hash(ck['initial'])==control['initial_hash']==task['cached']['initial_adapters_sha256']
            assert state_hash(ck['trained'])==control['trained_hash'];states+=1;del ck;gc.collect()
            with np.load(path) as data:z0=data['original'].astype(float);zv=data['changed'].astype(float)
            assert z0.shape==(100,5) and zv.shape==(100,2,5) and np.isfinite(z0).all() and np.isfinite(zv).all()
            S=np.arange(25);U=np.array(split['U40']);E=np.array(split['E']);allowed=np.r_[S,U]
            assert len(set(allowed.tolist()))==65 and not set(allowed.tolist())&set(E.tolist())
            pq=bank[tid+'__point_q'];assert pq.shape==(25,5)
            target=np.zeros((100,2,5));anchor=np.zeros((100,5));target[allowed]=response(z0[allowed],zv[allowed]);anchor[U]=np.exp(logp(z0[U]))
            assert np.count_nonzero(target[E])==0 and np.count_nonzero(anchor[np.r_[S,E]])==0
            assert np.all(anchor[U].astype(np.float32)>0)
            mixed=.5*np.eye(5)[S//5]+.5*pq
            point=float(kl(mixed,z0[S]).mean());rerror=float(np.mean((response(z0[allowed],zv[allowed])-target[allowed])**2)/den)
            aerror=float(kl(anchor[U],z0[U]).mean())
            assert rerror<1e-12 and abs(aerror)<1e-12
            # Scalar-row check of the nonzero point-fit residual, independent of vector KL.
            residual=[]
            for q,z in zip(mixed,z0[S]):
                maximum=max(z);lse=maximum+math.log(math.fsum(math.exp(float(x)-maximum) for x in z))
                residual.append(math.fsum(float(q[j])*(math.log(float(q[j]))-float(z[j])+lse) for j in range(5)))
            error=abs(math.fsum(residual)/25-point);independent_max=max(independent_max,error);assert error<1e-12
            quant_r=float(np.mean((response(z0[allowed],zv[allowed])-target[allowed].astype(np.float32))**2)/den)
            quant_a=float(kl(anchor[U].astype(np.float32),z0[U]).mean());rounding_max=max(rounding_max,abs(quant_a),quant_r)
            assert quant_r<1e-8 and abs(quant_a)<1e-6
            row=formal[tid,'anchor_only'];tp=parent/row['trajectory'];assert sha(tp)==row['trajectory_sha256'];parentfiles.append(tp)
            trace=read(tp);initial=trace['trajectory'][0];assert initial['step']==0 and row['initial_adapters_sha256']==control['initial_hash']
            ids=initial['auxiliary_indices'];assert ids==split['schedules']['U40'][0] and initial['view']==0
            zz=np.asarray(initial['auxiliary_logits'],dtype=float);assert zz.shape==(25,2,5)
            initial_r=float(np.mean((np.exp(logp(zz[:,1]-zz[:,0]))-.2-target[ids,0])**2)/den)
            initial_a=float(kl(anchor[np.array(ids[10:])],zz[10:,0]).mean())
            ref=cfg['endpoint_references'];witness_ok=(point<ref['S_point_target_KL'] and rerror<ref['S_response_MSE'] and rerror<ref['U_response_MSE'] and abs(aerror)<ref['U_retention_KL'])
            informative=initial_r>ref['S_response_MSE'] and initial_a>ref['U_retention_KL']
            prospective=task['episode_id']==cfg['prospective_GPU_episode_id']
            report=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],prospective_GPU_task=prospective,
                witness=dict(S_point_target_KL=point,S_response_MSE=0.,U_response_MSE=0.,U_retention_KL=aerror,passes_references=witness_ok),
                FP32_target_rounding=dict(response_MSE=quant_r,retention_KL=quant_a),
                sampled_initial=dict(response_MSE=initial_r,U_retention_KL=initial_a,both_outside_reference=informative,scope='Archivedstep0sample,25auxrows,15U,highviewonly;beforefirstparameterupdate.'),
                response_target_energy=float(np.mean(target[allowed]**2)),old_response_denominator=den,
                RAW_checkpoint=control['checkpoint'],RAW_checkpoint_sha256=control['checkpoint_sha256'],RAW_trained_hash=control['trained_hash'])
            reports.append(report)
            if prospective:
                packets[tid+'__point_q']=pq;packets[tid+'__real']=target;packets[tid+'__native_anchor']=anchor
                masked0=np.zeros_like(z0);maskedv=np.zeros_like(zv);masked0[allowed]=z0[allowed];maskedv[allowed]=zv[allowed]
                out=run/'witness'/(tid+'.npz');np.savez_compressed(out,original=masked0,changed=maskedv,allowed_rows=allowed)
                newinputs.append(dict(task_id=tid,reference=control,witness_path=str(out.relative_to(run)),witness_sha256=sha(out),initial_trace_path=str(tp),initial_trace_sha256=sha(tp),probe_input_path=item['probe_input_path'],probe_input_sha256=item['probe_input_sha256'],input_hashes=item['input_hashes'],reference_kind='archivedRAW_full_samefunction_forresponse_andretention'))
        assert states==16 and len(newinputs)==4 and not torch.cuda.is_initialized()
        for p in parentfiles:meta['parent_hashes'][str(p)]=sha(p)
        write(run/'tasks.json',selected);write(run/'inputs.json',newinputs);write(run/'splits.json',{t['task_id']:splits[t['task_id']] for t in selected});shutil.copy2(parent/'images.json',run/'images.json')
        np.savez_compressed(run/'targets.npz',**packets)
        ready=all(x['witness']['passes_references'] and x['sampled_initial']['both_outside_reference'] for x in reports if x['prospective_GPU_task'])
        result=dict(status='cached_witness_checked_GPU_driver_pending' if ready else 'cached_control_requires_review_no_GPU',witnesses=reports,
            audit=dict(checkpoint_states=states,independent_point_KL_max_error=independent_max,FP32_target_rounding_max_error=rounding_max,S_U_only_targets=True,E_targets_zero=True,point_targets_unchanged=True,normalization_unchanged=True,CUDA_not_initialized=not torch.cuda.is_initialized()),
            ready_for_GPU_implementation=ready,all16_witnesses_pass=sum(x['witness']['passes_references'] for x in reports),selected_initial_informative=sum(x['sampled_initial']['both_outside_reference'] for x in reports if x['prospective_GPU_task']),
            interpretation='Cached endpoint witnesses only;notactualforwardreverification,training,originaltargetfeasibility,optimizationproof orclassificationgain.',GPU_seconds=0,new_fits=0,new_method_claim=False,goal_complete=False)
        write(run/'witness_summary.json',result)
        for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--binary'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
        meta.update(status=result['status'],CPU_prepare_seconds=time.monotonic()-start,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            artifacts={f:sha(run/f) for f in ['tasks.json','inputs.json','splits.json','images.json','targets.npz','witness_summary.json']},
            ready_for_GPU_implementation=ready,pending='Implement/freeze onepositivecontrol driver;actualwitnessforwards,shortsmokesandtwoRAWreplays requiredbeforefourformal fits. NoGPUlaunched.')
        assert meta['peak_host_RSS_bytes']<cfg['budget']['CPU_host_memory_GiB']*2**30
        write(run/'metadata.json',meta);write(run/'CPU_ready_metadata.json',meta);signal.alarm(0)
        print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=meta['status'],all16_witnesses_pass=result['all16_witnesses_pass'],prospective_tasks=[x for x in reports if x['prospective_GPU_task']],audit=result['audit'],CPU_seconds=meta['CPU_prepare_seconds']),ensure_ascii=False),flush=True)
    except BaseException as e:
        meta.update(status='technical_failure',CPU_prepare_seconds=time.monotonic()-start);meta['failures'].append(dict(type=type(e).__name__,message=str(e)));write(run/'metadata.json',meta);raise

if __name__=='__main__':main()
