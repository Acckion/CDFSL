"""Independent query readout calculus, dense tangent projection and utility audit."""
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
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def state_hash(state):
    h=hashlib.sha256()
    for n in sorted(state):
        a=state[n].contiguous();h.update(n.encode());h.update(str(a.dtype).encode());h.update(a.numpy().tobytes())
    return h.hexdigest()
def local(raw,text,labels):
    x=np.array(raw,dtype=np.float64);t=np.array(text,dtype=np.float64);norm=np.linalg.norm(x,axis=1,keepdims=True);f=x/norm;z=4*f@t.T;m=z.max(1,keepdims=True);exp=np.exp(z-m);p=exp/exp.sum(1,keepdims=True);loss=float(np.mean(m[:,0]+np.log(exp.sum(1))-z[np.arange(len(x)),labels]));p[np.arange(len(x)),labels]-=1;df=4*p@t/len(x);g=(df-np.sum(df*f,axis=1,keepdims=True)*f)/norm
    return loss,g,z
def split(v,meta):
    out={};offset=0
    for r in meta:n=int(np.prod(r['shape']));out[r['name']]=v[offset:offset+n].reshape(r['shape']).astype(np.float64);offset+=n
    assert offset==len(v);return out
def dense(a,b,ga,gb):
    bi=np.linalg.pinv(b.T@b,rcond=1e-16);ai=np.linalg.pinv(a@a.T,rcond=1e-16);bg=b@bi@(ga/2);ag=(gb/2)@ai@a;return bg+ag-b@bi@(b.T@ag)
def close(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y)
        for k in x:close(x[k],y[k])
    elif isinstance(x,(list,tuple)):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-8)
    elif isinstance(x,(bool,int,str)) or x is None:assert x==y
    else:assert abs(x-y)<1e-10+1e-8*abs(x)
def stat(cfg,tasks,values):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(83800).integers(2,size=(4000,4,2));boot=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4
    return dict(mean=float(a.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def audit(run):
    start=time.monotonic()
    def stop(*_):raise TimeoutError('FixedCPUauditbudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,135);torch.set_num_threads(2);m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='computed_pending_audit'
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'];tasks=read(run/'tasks.json');lookup={t['task_id']:t for t in tasks};assert m['stages']['smoke']['completed_states']==2 and m['stages']['full']['completed_states']==8 and m['stages']['full']['new_states']==6 and m['stages']['full']['reused_smoke_states']==2;grad_error=0.;chain_error=0.;feature_error=0.;logit_error=0.;state_records=0;param={};peak=0
    if 'registration_amendment' in m:
        amendment=m['registration_amendment']
        for p,h in amendment['archived_hashes'].items():assert sha(run/p)==h
        old=read(run/amendment['archived_metadata']);assert old['status']=='registered' and old['stages']=={} and amendment['query_outputs_before_amendment']==0
    for stage in ['smoke','full']:
        for r in rows(run/f'{stage}_records.jsonl'):
            t=lookup[r['task_id']];assert sha(run/r['path'])==r['sha256'];assert r['query_rows_evaluated']==list(range(25,100)) and r['support_rows_with_labels_used_for_updates']==[] and r['steps']==0 and r['query_labels_for_evaluation_only'] and not r['query_labels_passed_to_encoder'];assert r['parameters_unchanged'] and r['no_assigned_gradients'] and r['parameter_hash_before']==r['parameter_hash_after'] and r['native_forward_bitexact'] and r['parent_support_raw_bitexact'];peak=max(peak,r['peak_GPU_reserved_bytes']);assert peak<=5*1024**3;meta=r['parameter_metadata'];assert meta==t['support_VJP']['parameter_metadata'] and len(meta)==72 and sum(np.prod(v['shape']) for v in meta)==884736;archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);assert state_hash(archive['trained'])==r['checkpoint_state_sha256']
            with np.load(run/r['path']) as z,np.load(t['native_head']['path']) as hz,np.load(t['support_VJP']['path']) as sz:
                raw=z['raw'];assert raw.shape==(100,512) and raw.dtype==np.float32;np.testing.assert_array_equal(raw,z['native_reference_raw']);np.testing.assert_array_equal(z['raw_support_batch5'],sz['raw']);np.testing.assert_array_equal(z['raw_support_batch5'],z['native_reference_support_batch5']);np.testing.assert_array_equal(z['text'],hz['Tnative']);y=np.repeat(np.arange(5),15);np.testing.assert_array_equal(y,z['query_labels']);loss,g,zq=local(raw[25:],z['text'],y);err=float(np.max(abs(g-z['query_raw_gradient'])));grad_error=max(grad_error,err);assert err<1e-9;np.testing.assert_allclose(zq,z['query_logits'],atol=1e-12,rtol=1e-12);close(loss,r['query_CE']);assert r['VJP_loss_scale']==1024;cast=(g*1024).astype(np.float16).astype(np.float64)/1024;cast_error=float(np.linalg.norm(cast-g)/np.linalg.norm(g));assert cast_error<=.002;close(cast_error,r['raw_gradient_cast_relative_error']);b=z['batch_query_gradient'];assert b.shape==(8,884736) and b.dtype==np.float32 and np.isfinite(b).all();q=b.astype(np.float64).sum(0);np.testing.assert_array_equal(q,z['parameter_query_gradient']);f=raw.astype(np.float64);f/=np.linalg.norm(f,axis=1,keepdims=True);old=hz['F'].astype(np.float64);old/=np.linalg.norm(old,axis=1,keepdims=True);fe=float(np.max(np.linalg.norm(f-old,axis=1)));le=float(np.max(abs(4*f@z['text'].astype(np.float64).T-hz['logits'])));assert fe<=.01 and le<=.02;close(fe,r['feature_discrepancy']);close(le,r['smooth_logit_discrepancy']);feature_error=max(feature_error,fe);logit_error=max(logit_error,le)
                if stage=='smoke':
                    ll,gg,_=local(z['smoke_raw'],z['text'],z['smoke_labels']);np.testing.assert_allclose(gg,z['smoke_local_gradient'],atol=1e-9,rtol=1e-9);close(ll,r['chain_loss']);direct=z['smoke_direct'].astype(np.float64);chain=z['smoke_chain'].astype(np.float64);ce=float(np.linalg.norm(direct-chain)/np.linalg.norm(direct));assert ce<=2e-4;close(ce,r['chain_relative_error']);chain_error=max(chain_error,ce)
                if stage=='full':param[t['task_id']]=(q,sz['parameter_plus'].copy(),sz['parameter_minus'].copy(),meta)
            state_records+=1
    summary=read(run/'summary.json');episode_lookup={r['task_id']:r for r in summary['episodes']};computed={};layer_directions=0
    for t in tasks:
        tid=t['task_id'];q,p,n,meta=param[tid];q=split(q,meta);p=split(p,meta);n=split(n,meta);state=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)['trained'];qnorm2=0.;dots={k:0. for k in ['B','C','full']};norms={k:0. for k in dots};max_error=0.
        for item in meta:
            if not item['name'].endswith('w_lora_A'):continue
            prefix=item['name'][:-len('w_lora_A')];ak=prefix+'w_lora_A';bk=prefix+'w_lora_B';a=state[ak].numpy().astype(np.float64);b=state[bk].numpy().astype(np.float64);mat=[]
            for g in [q,p,n]:
                v=dense(a,b,g[ak],g[bk]);er=(np.square(2*b.T@v-g[ak]).sum()+np.square(2*v@a.T-g[bk]).sum())/(np.square(g[ak]).sum()+np.square(g[bk]).sum());max_error=max(max_error,float(np.sqrt(er)));assert max_error<=2e-4;mat.append(v);layer_directions+=1
            qmat,plus,minus=mat;qnorm2+=np.square(qmat).sum()
            for name,gmat in [('B',(plus-minus)/2),('C',(plus+minus)/2),('full',plus)]:dots[name]+=float(np.sum(qmat*gmat));norms[name]+=float(np.square(gmat).sum())
        alignment={name:dict(cosine=dots[name]/np.sqrt(qnorm2*norms[name]),inner_product=dots[name],teacher_gradient_norm=float(np.sqrt(norms[name])),query_gradient_norm=float(np.sqrt(qnorm2))) for name in dots};close(alignment,episode_lookup[tid]['alignment']);close(max_error,episode_lookup[tid]['max_layer_factor_reconstruction_relative_error']);computed[tid]=alignment
    metrics={name:stat(cfg,tasks,{k:v[name]['cosine'] for k,v in computed.items()}) for name in ['B','C','full']};close(metrics,summary['alignment']);b=metrics['B'];count=sum(v['B']['cosine']>0 for v in computed.values());gates=dict(mean_B_at_least_point02=b['mean']>=.02,six_positive_episodes=count>=6,three_positive_domains=sum(v>0 for v in b['by_dataset'].values())>=3,CI95_lower_positive=b['CI95'][0]>0,all_precision_and_chain_checks=True);assert count==summary['positive_B_episodes'] and gates==summary['gates'] and summary['teacher_B_utility_gate_passed']==all(gates.values());gpu=cfg['technical_continuation']['GPU_seconds_already_used']+sum(v['elapsed_seconds'] for v in m['stages'].values());assert gpu<=300;elapsed=time.monotonic()-start;total=cfg['technical_continuation']['CPU_seconds_already_used']+m['CPU_prepare_seconds']+m.get('CPU_registration_amendment_seconds',0)+m['CPU_summary_seconds']+elapsed;assert total<=240
    report=dict(status='passed',unique_GPU_states=8,GPU_state_records=state_records,query_mean_CE_raw_gradients_replayed=10,query_microbatch_vector_records_summed=80,independent_dense_weight_gradient_directions=layer_directions,max_raw_gradient_error=grad_error,max_smoke_chain_relative_L2_error=chain_error,max_unit_feature_discrepancy=feature_error,max_smooth_logit_discrepancy=logit_error,parameters_unchanged=True,query_labels_for_posthoc_evaluation_only=True,query_labels_used_for_training_hyperparameters_or_checkpoint_selection=False,statistics_and_gates_replayed=True,new_training=0,GPU_phase_wall_seconds_including_failed_attempt=gpu,failed_attempt_GPU_seconds=cfg['technical_continuation']['GPU_seconds_already_used'],peak_GPU_reserved_bytes=peak,CPU_audit_seconds=elapsed,CPU_total_stage_wall_seconds=total,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Independentsmoothreadoutderivative,denseLoRAtangentprojection,vector-sums,hashes,precisionandstatistics.TwodirectchainGPUchecks;nosecondfullneuralbackwardrerun. First-orderposthocgeometry,notfiniteupdateorAdamWclassificationgain.')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);summary['status']='completed_audited';write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
