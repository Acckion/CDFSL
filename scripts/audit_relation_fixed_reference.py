"""Independent edge least-squares calculus and fixed-reference gate audit."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def state_hash(state):
    h=hashlib.sha256()
    for n in sorted(state):
        a=state[n].contiguous();h.update(n.encode());h.update(str(a.dtype).encode());h.update(a.numpy().tobytes())
    return h.hexdigest()
def analytic(raw,anchor,target):
    n=len(raw);ii,jj=np.triu_indices(n,1);z=np.eye(n)[ii]+np.eye(n)[jj];proj=z@np.linalg.pinv(z)
    def center(m):
        edge=m[ii,jj];edge=edge-proj@edge;h=np.zeros((n,n));h[ii,jj]=edge;h[jj,ii]=edge;return h
    x=np.asarray(raw,dtype=np.float64);norm=np.linalg.norm(x,axis=1,keepdims=True);f=x/norm;h=center((f@anchor.T+anchor@f.T)/2);hn=np.linalg.norm(h);k=h/hn;e=k-target;g=center((e-np.sum(e*k)*k)/hn);df=(g+g.T)@anchor/2;dx=(df-np.sum(df*f,axis=1,keepdims=True)*f)/norm
    return float(.5*np.sum(e*e)),dx
def metric(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);na=np.linalg.norm(a);nb=np.linalg.norm(b)
    return dict(contrast=float(np.linalg.norm(a-b)/(na+nb)),plus_norm=float(na),minus_norm=float(nb),cosine=float(np.sum(a*b)/(na*nb)))
def close(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y)
        for k in x:close(x[k],y[k])
    elif isinstance(x,(list,tuple)):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
    elif isinstance(x,(bool,int,str)) or x is None:assert x==y
    else:assert abs(x-y)<1e-10*max(1,abs(x))
def stats(cfg,tasks,values):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(83770).integers(2,size=(4000,4,2));boot=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4
    return dict(mean=float(a.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def decision(cfg,tasks,anchor,native,frozen):
    count=sum(v>=2*native[k] and v>=.5*frozen[k] for k,v in anchor.items());gap=stats(cfg,tasks,{k:v-native[k] for k,v in anchor.items()});checks=dict(six_restored=count>=6,three_positive_domains=sum(v>0 for v in gap['by_dataset'].values())>=3,gap_CI_positive=gap['CI95'][0]>0)
    return dict(restored_episodes=count,anchor=stats(cfg,tasks,anchor),native_self=stats(cfg,tasks,native),frozen_self=stats(cfg,tasks,frozen),anchor_minus_native=gap,gates=checks,passed=all(checks.values()))

def audit(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='computed_pending_audit'
    def stop(*_):raise TimeoutError('FixedCPUauditbudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,120);torch.set_num_threads(2)
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'];tasks=read(run/'tasks.json');assert len(tasks)==8;parent=ROOT/cfg['source_run'];pr={(r['task_id'],r['state']):r for r in rows(parent/'full_records.jsonl')};cr=read(run/'cpu_records.json');crec={r['task_id']:r for r in cr};anchor={};max_error=0.;max_half=0.;max_cm=0.;gradient_pairs=0
    for t in tasks:
        tid=t['task_id'];r=crec[tid];assert sha(run/r['path'])==r['sha256']
        with np.load(run/r['path']) as z:
            for state in ['frozen','native']:
                path=r['parent_records'][state]['path'];assert sha(path)==r['parent_records'][state]['sha256']
                with np.load(path) as pz:
                    for k in ['raw','unit']:np.testing.assert_array_equal(z[state+'_'+k],pz[k])
                    np.testing.assert_array_equal(z['plus_target'],pz['plus_target']);np.testing.assert_array_equal(z['minus_target'],pz['minus_target'])
                    _,gp=analytic(z[state+'_raw'],z[state+'_unit'],z['plus_target']);_,gm=analytic(z[state+'_raw'],z[state+'_unit'],z['minus_target']);err=max(np.linalg.norm(2*gp-pz['raw_plus_gradient'])/np.linalg.norm(pz['raw_plus_gradient']),np.linalg.norm(2*gm-pz['raw_minus_gradient'])/np.linalg.norm(pz['raw_minus_gradient']));assert err<1e-10;assert abs(err-r['metrics'][state+'_self_half_gradient_relative_error'])<1e-10;max_half=max(max_half,float(err))
            refs=dict(initial_instance=z['frozen_unit'],initial_class_mean=np.repeat(z['frozen_unit'].reshape(5,5,512).mean(1),5,axis=0),current_detached=z['native_unit'])
            for name,a in refs.items():
                np.testing.assert_array_equal(a,z[name+'_anchor']);lp,gp=analytic(z['native_raw'],a,z['plus_target']);lm,gm=analytic(z['native_raw'],a,z['minus_target']);err=max(np.max(abs(gp-z[name+'_plus_gradient'])),np.max(abs(gm-z[name+'_minus_gradient'])));assert err<1e-9;max_error=max(max_error,float(err));gradient_pairs+=1;norm=np.linalg.norm(z['native_raw'].astype(np.float64),axis=1,keepdims=True);mm=metric(gp*norm,gm*norm);close(dict(metric=mm,losses=dict(plus=lp,minus=lm)),r['metrics'][name])
                if name=='initial_instance':anchor[tid]=mm['contrast']
                if name=='initial_class_mean':assert mm['contrast']<1e-10;max_cm=max(max_cm,mm['contrast'])
    native={t['task_id']:pr[t['task_id'],'native']['unit_feature_metric']['contrast'] for t in tasks};frozen={t['task_id']:pr[t['task_id'],'frozen']['unit_feature_metric']['contrast'] for t in tasks};cpu=decision(cfg,tasks,anchor,native,frozen);close(cpu,read(run/'cpu_summary.json'));summary=read(run/'summary.json');close(cpu,summary['CPU']);records=0;max_chain=0.;peak=0;gpu=0.
    if cpu['passed']:
        assert m['stages']['smoke']['completed_states']==2 and m['stages']['full']['completed_states']==8 and m['stages']['full']['new_states']==6 and m['stages']['full']['reused_smoke_states']==2;param={}
        for stage in ['smoke','full']:
            for r in rows(run/f'{stage}_records.jsonl'):
                tid=r['task_id'];t=next(t for t in tasks if t['task_id']==tid);assert sha(run/r['path'])==r['sha256'];assert r['support_rows']==list(range(25)) and r['query_rows_used']==[] and r['steps']==0 and not r['query_inputs_used'];assert r['parameters_unchanged'] and r['no_assigned_gradients'] and r['parameter_hash_before']==r['parameter_hash_after'] and r['native_and_parent_raw_bitexact'];peak=max(peak,r['peak_GPU_reserved_bytes']);assert peak<=5*1024**3;assert sha(t['cached']['adapters'])==t['cached']['adapters_sha256'];archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);assert state_hash(archive['trained'])==r['checkpoint_state_sha256'];meta=r['parameter_metadata'];assert len(meta)==72 and sum(np.prod(v['shape']) for v in meta)==884736 and all(v['name'].startswith('image_encoder.') and 'lora_' in v['name'] and v['dtype']=='torch.float32' for v in meta)
                with np.load(run/r['path']) as z,np.load(run/crec[tid]['path']) as cz:
                    np.testing.assert_array_equal(z['raw'],cz['native_raw']);np.testing.assert_array_equal(z['raw'],z['native_reference_raw']);np.testing.assert_array_equal(z['anchor'],cz['initial_instance_anchor'])
                    for key in ['plus','minus']:np.testing.assert_array_equal(z[key+'_target'],cz[key+'_target'])
                    lp,gp=analytic(z['raw'],z['anchor'],z['plus_target']);lm,gm=analytic(z['raw'],z['anchor'],z['minus_target']);err=max(np.max(abs(gp-z['raw_plus_gradient'])),np.max(abs(gm-z['raw_minus_gradient'])));assert err<1e-9;max_error=max(max_error,float(err));gradient_pairs+=1
                    for key in ['plus','minus']:
                        b=z['batch_'+key];assert b.shape==(5,884736) and b.dtype==np.float32 and np.isfinite(b).all();np.testing.assert_array_equal(b.astype(np.float64).sum(0),z['parameter_'+key])
                    pm=metric(z['parameter_plus'],z['parameter_minus']);close(pm,r['parameter_metric']);norm=np.linalg.norm(z['raw'].astype(np.float64),axis=1,keepdims=True);close(metric(gp*norm,gm*norm),r['unit_feature_metric']);close(dict(plus=lp,minus=lm),r['losses'])
                    if stage=='full':param[tid]=pm['contrast']
                    if stage=='smoke':
                        ll,gg=analytic(z['smoke_raw'],z['smoke_anchor'],z['smoke_target']);np.testing.assert_allclose(gg,z['smoke_local_gradient'],atol=1e-9,rtol=1e-9);close(ll,r['chain_loss']);direct=z['smoke_direct'].astype(np.float64);chain=z['smoke_chain'].astype(np.float64);err=float(np.linalg.norm(direct-chain)/np.linalg.norm(direct));assert err<=2e-4;close(err,r['chain_relative_error']);max_chain=max(max_chain,err)
                records+=1
        native={t['task_id']:pr[t['task_id'],'native']['parameter_metric']['contrast'] for t in tasks};frozen={t['task_id']:pr[t['task_id'],'frozen']['parameter_metric']['contrast'] for t in tasks};parameter=decision(cfg,tasks,param,native,frozen);close(parameter,summary['parameter']);assert summary['mechanism_gate_passed']==parameter['passed'];gpu=sum(v['elapsed_seconds'] for v in m['stages'].values());assert gpu<=180
    else:assert not m['stages'] and summary['parameter'] is None and not summary['mechanism_gate_passed']
    elapsed=time.monotonic()-started;total=m['CPU_prepare_seconds']+m['CPU_summary_seconds']+elapsed;assert total<=180
    report=dict(status='passed',CPU_tasks=8,unique_GPU_states=8 if cpu['passed'] else 0,GPU_state_records=records,gradient_pairs_analytically_replayed=gradient_pairs,max_raw_gradient_error=max_error,max_half_self_control_relative_error=max_half,max_classmean_reference_contrast=max_cm,max_smoke_chain_relative_error=max_chain,parameters_unchanged=True,query_images_features_labels_used=False,new_training=0,metrics_intervals_gates_replayed=True,GPU_phase_wall_seconds=gpu,peak_GPU_reserved_bytes=peak,CPU_audit_seconds=elapsed,CPU_total_stage_wall_seconds=total,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),limits='IndependentedgeLSfeaturecalculus,target/referenceidentity,batchparameter-sums,controlsandstatistics. TwoGPUsmokechainchecksifCPUgatepassed;noindependentfullneuralbackwardrerun.Noclassification/optimizertrajectoryclaim.')
    write(run/'audit.json',report);summary['status']='completed_audited';write(run/'summary.json',summary);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
