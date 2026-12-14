"""Independent support readout derivative, dense projection geometry, paired gate."""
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
def local(raw,text,y):
    x=raw.astype(np.float64);t=text.astype(np.float64);norm=np.linalg.norm(x,axis=1,keepdims=True);f=x/norm;z=4*f@t.T;mx=z.max(1,keepdims=True);e=np.exp(z-mx);p=e/e.sum(1,keepdims=True);loss=float(np.mean(mx[:,0]+np.log(e.sum(1))-z[np.arange(len(y)),y]));p[np.arange(len(y)),y]-=1;df=4*p@t/len(y);g=(df-(df*f).sum(1,keepdims=True)*f)/norm;return loss,g,z
def unpack(v,meta):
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
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(83810).integers(2,size=(4000,4,2));boot=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4;return dict(mean=float(a.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def audit(run):
    started=time.monotonic()
    def stop(*_):raise TimeoutError('FixedCPUauditbudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,120);torch.set_num_threads(2);m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='computed_pending_audit'
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'];tasks=read(run/'tasks.json');lookup={t['task_id']:t for t in tasks};assert m['stages']['smoke']['completed_states']==2 and m['stages']['full']['completed_states']==8 and m['stages']['full']['new_states']==6 and m['stages']['full']['reused_smoke_states']==2;imagekeys=set(read(run/'images.json'));assert imagekeys=={k for t in tasks for k in t['image_keys'][:25]};inputs=np.load(run/'gpu_support_inputs.npz');assert len(inputs.files)==16;support_vectors={};max_grad=0.;max_chain=0.;max_cast=0.;peak=0;count=0
    for stage in ['smoke','full']:
        for r in rows(run/f'{stage}_records.jsonl'):
            t=lookup[r['task_id']];tid=t['task_id'];assert sha(run/r['path'])==r['sha256'];assert r['support_rows']==list(range(25)) and r['query_rows_used']==[] and r['steps']==0 and not r['query_images_labels_or_features_in_new_VJP'];assert r['parameters_unchanged'] and r['no_assigned_gradients'] and r['parameter_hash_before']==r['parameter_hash_after'] and r['native_and_parent_raw_bitexact'];assert r['parameter_metadata']==t['support_VJP']['parameter_metadata']==t['query_evaluation']['parameter_metadata'];meta=r['parameter_metadata'];assert len(meta)==72 and sum(np.prod(v['shape']) for v in meta)==884736;state=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)['trained'];assert state_hash(state)==r['checkpoint_state_sha256'];peak=max(peak,r['peak_GPU_reserved_bytes']);assert peak<=5*1024**3
            with np.load(run/r['path']) as z,np.load(t['query_evaluation']['path']) as qz,np.load(t['support_VJP']['path']) as pz:
                raw=z['raw'];assert raw.shape==(25,512) and raw.dtype==np.float32;np.testing.assert_array_equal(raw,z['native_reference_raw']);np.testing.assert_array_equal(raw,pz['raw']);np.testing.assert_array_equal(raw,inputs[tid+'__raw']);np.testing.assert_array_equal(z['text'],qz['text']);np.testing.assert_array_equal(z['text'],inputs[tid+'__text']);y=np.repeat(np.arange(5),5);np.testing.assert_array_equal(z['support_labels'],y);loss,g,zs=local(raw,z['text'],y);error=float(np.max(abs(g-z['support_raw_gradient'])));assert error<1e-9;max_grad=max(max_grad,error);np.testing.assert_allclose(zs,z['support_logits'],atol=1e-12,rtol=1e-12);close(loss,r['support_CE']);assert r['VJP_loss_scale']==1024;cast=(g*1024).astype(np.float16).astype(np.float64)/1024;ce=float(np.linalg.norm(cast-g)/np.linalg.norm(g));close(ce,r['raw_gradient_cast_relative_error']);assert ce<=.002;max_cast=max(max_cast,ce);b=z['batch_support_gradient'];assert b.shape==(5,884736) and b.dtype==np.float32 and np.isfinite(b).all();total=b.astype(np.float64).sum(0);np.testing.assert_array_equal(total,z['parameter_support_gradient'])
                if stage=='smoke':
                    ll,gg,_=local(z['smoke_raw'],z['text'],z['smoke_labels']);np.testing.assert_allclose(gg,z['smoke_local_gradient'],atol=1e-9,rtol=1e-9);close(ll,r['chain_loss']);direct=z['smoke_direct'].astype(np.float64);chain=z['smoke_chain'].astype(np.float64);err=float(np.linalg.norm(direct-chain)/np.linalg.norm(direct));close(err,r['chain_relative_error']);assert err<=2e-4;max_chain=max(max_chain,err)
                if stage=='full':support_vectors[tid]=total
            count+=1
    summary=read(run/'summary.json');out={r['task_id']:r for r in summary['episodes']};computed={};layers=0;max_reconstruction=0.
    for t in tasks:
        tid=t['task_id'];meta=t['support_VJP']['parameter_metadata'];state=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)['trained'];h=unpack(support_vectors[tid],meta)
        with np.load(t['query_evaluation']['path']) as z:q=unpack(z['parameter_query_gradient'],meta)
        with np.load(t['support_VJP']['path']) as z:c=unpack((z['parameter_plus']+z['parameter_minus'])/2,meta)
        gram=np.zeros((3,3));local_error=0.
        for item in meta:
            if not item['name'].endswith('w_lora_A'):continue
            prefix=item['name'][:-len('w_lora_A')];ak=prefix+'w_lora_A';bk=prefix+'w_lora_B';a=state[ak].numpy().astype(np.float64);b=state[bk].numpy().astype(np.float64);mat=[]
            for g in [h,q,c]:
                v=dense(a,b,g[ak],g[bk]);err=np.sqrt((np.square(2*b.T@v-g[ak]).sum()+np.square(2*v@a.T-g[bk]).sum())/(np.square(g[ak]).sum()+np.square(g[bk]).sum()));assert err<=2e-4;local_error=max(local_error,float(err));mat.append(v);layers+=1
            for i in range(3):
                for j in range(3):gram[i,j]+=np.sum(mat[i]*mat[j])
        max_reconstruction=max(max_reconstruction,local_error);hh,qq,cc=np.diag(gram);hn,qn,cn=np.sqrt([hh,qq,cc]);hc=gram[0,2];hq=gram[0,1];cq=gram[2,1];alpha=min(0.,hc)/hh;sn=float(np.sqrt(cc-2*alpha*hc+alpha*alpha*hh));hs=float(hc-alpha*hh);sq=float(cq-alpha*hq);assert hs>=-1e-10*hn*sn;raw_cos=cq/(cn*qn);safe_cos=sq/(sn*qn);loss=raw_cos-safe_cos;v=dict(CE_query_cosine=float(hq/(hn*qn)),C_query_cosine=float(raw_cos),safeC_query_cosine=float(safe_cos),C_CE_cosine=float(hc/(hn*cn)),alignment_loss=float(loss),C_query_inner_product=float(cq),safeC_query_inner_product=sq,CE_query_inner_product=float(hq),C_CE_inner_product=float(hc),safeC_CE_inner_product=hs,CE_norm=float(hn),C_norm=float(cn),safeC_norm=sn,query_norm=float(qn),projection_alpha=float(alpha),active_projection=bool(hc<0),joint_failure=bool(hc<0 and hq<0 and loss>0));close(v,out[tid]['metrics']);close(local_error,out[tid]['max_layer_factor_reconstruction_relative_error']);computed[tid]=v
    metrics={name:stat(cfg,tasks,{tid:v[name] for tid,v in computed.items()}) for name in ['CE_query_cosine','C_query_cosine','safeC_query_cosine','C_CE_cosine','alignment_loss']};close(metrics,summary['metrics']);joint=sum(v['joint_failure'] for v in computed.values());loss=metrics['alignment_loss'];gates=dict(six_joint_failures=joint>=6,mean_loss_at_least_point02=loss['mean']>=.02,three_positive_domains=sum(v>0 for v in loss['by_dataset'].values())>=3,loss_CI95_lower_positive=loss['CI95'][0]>0,all_numeric_and_projection_checks=True);assert joint==summary['joint_failure_tasks'] and gates==summary['gates'] and summary['mechanism_gate_passed']==all(gates.values());gpu=sum(v['elapsed_seconds'] for v in m['stages'].values());assert gpu<=180;elapsed=time.monotonic()-started;total=m['CPU_prepare_seconds']+m['CPU_summary_seconds']+elapsed;assert total<=210
    report=dict(status='passed',unique_new_GPU_states=8,state_records=count,support_CE_derivative_records_replayed=10,microbatch_support_vectors_summed=50,independent_dense_weight_gradient_directions=layers,max_raw_gradient_error=max_grad,max_smoke_direct_chain_relative_L2_error=max_chain,max_raw_gradient_cast_relative_error=max_cast,max_layer_factor_reconstruction_relative_error=max_reconstruction,projection_halfspace_checks_passed=True,query_images_labels_features_in_new_VJP=False,cached_query_gradients_for_posthoc_evaluation_only=True,new_training=0,parameters_unchanged=True,metrics_intervals_gates_replayed=True,GPU_phase_wall_seconds=gpu,peak_GPU_reserved_bytes=peak,CPU_audit_seconds=elapsed,CPU_total_stage_wall_seconds=total,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Independentreadoutcalculus,denseLoRAtangentgeometry,three-directionGramprojectionandstatistics;2directGPUchainchecks. Notwholejointoptimizer,finiteupdate,TPKD/DTO-KDreproductionorclassificationgain.')
    write(run/'audit.json',report);summary['status']='completed_audited';write(run/'summary.json',summary);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
