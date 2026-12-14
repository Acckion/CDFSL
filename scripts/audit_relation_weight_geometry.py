"""Independent dense tangent recovery, gauge algebra and paired inference."""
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
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def split(vector,meta):
    out={};j=0
    for r in meta:
        n=int(np.prod(r['shape']));out[r['name']]=vector[j:j+n].reshape(r['shape']).astype(np.float64);j+=n
    assert j==len(vector);return out
def recover_dense(a,b,ga,gb):
    bi=np.linalg.pinv(b.T@b,rcond=1e-16);ai=np.linalg.pinv(a@a.T,rcond=1e-16);bg=b@bi@(ga/2);ag=(gb/2)@ai@a
    return bg+ag-b@bi@(b.T@ag)
def stats(cfg,tasks,values):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in cfg['datasets']]);draw=np.random.default_rng(83790).integers(2,size=(4000,4,2));boot=sum(a[j][draw[:,j]].mean(1) for j in range(4))/4
    return dict(mean=float(a.mean()),CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(a[j].mean()) for j,d in enumerate(cfg['datasets'])})
def close(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y)
        for k in x:close(x[k],y[k])
    elif isinstance(x,(list,tuple)):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-8)
    elif isinstance(x,(bool,int,str)) or x is None:assert x==y
    else:assert abs(x-y)<1e-10+1e-8*abs(x)
def audit(run):
    started=time.monotonic()
    def stop(*_):raise TimeoutError('FixedCPUauditbudget')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,120);torch.set_num_threads(2);m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='computed_pending_audit'
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'];tasks=read(run/'tasks.json');archives={t['task_id']:torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True) for t in tasks};s=read(run/'summary.json');lookup={(r['task_id'],r['kind'],r['state']):r for r in s['episodes']};computed={};max_err=0.;max_reconstruction=0.;layers=0;gauge_checks=0
    for r in read(run/'input_records.json'):
        tid=r['task_id'];state=archives[tid]['initial' if r['state']=='frozen' else 'trained'];out=lookup[tid,r['kind'],r['state']]
        with np.load(r['path']) as z:pv=z['parameter_plus'].copy();mv=z['parameter_minus'].copy()
        p=split(pv,r['parameter_metadata']);n=split(mv,r['parameter_metadata']);names=[v['name'][:-len('w_lora_A')] for v in r['parameter_metadata'] if v['name'].endswith('w_lora_A')];assert len(names)==36;gram=np.zeros(3);diff=0.;err={f:0. for f in [1.,4.,.25]};den={f:0. for f in err};fgram={f:np.zeros(3) for f in err}
        for prefix in names:
            ak=prefix+'w_lora_A';bk=prefix+'w_lora_B';a=state[ak].numpy().astype(np.float64);b=state[bk].numpy().astype(np.float64);gp=recover_dense(a,b,p[ak],p[bk]);gm=recover_dense(a,b,n[ak],n[bk]);gram+=np.array([np.square(gp).sum(),np.square(gm).sum(),np.sum(gp*gm)]);diff+=np.square(gp-gm).sum()
            for factor in err:
                aa=a*factor;bb=b/factor;np.testing.assert_allclose(bb@aa,b@a,atol=0,rtol=0);ap=p[ak]/factor;bp=p[bk]*factor;am=n[ak]/factor;bm=n[bk]*factor
                ep=np.square(2*bb.T@gp-ap).sum()+np.square(2*gp@aa.T-bp).sum();em=np.square(2*bb.T@gm-am).sum()+np.square(2*gm@aa.T-bm).sum();err[factor]+=ep+em;den[factor]+=np.square(ap).sum()+np.square(bp).sum()+np.square(am).sum()+np.square(bm).sum();fgram[factor]+=np.array([np.square(ap).sum()+np.square(bp).sum(),np.square(am).sum()+np.square(bm).sum(),np.sum(ap*am)+np.sum(bp*bm)]);gauge_checks+=1
            rank=r['state']=='frozen';ra=int(np.linalg.matrix_rank(a,tol=np.linalg.svd(a,compute_uv=False)[0]*1e-8));sb=np.linalg.svd(b,compute_uv=False);rb=int(np.sum(sb>sb[0]*1e-8)) if sb[0] else 0;v=next(v for v in out['ranks'] if v['name']==prefix);assert v['rank_A']==ra and v['rank_B']==rb;layers+=1
        contrast=float(np.sqrt(diff)/(np.sqrt(gram[0])+np.sqrt(gram[1])));wm=dict(contrast=contrast,plus_norm=float(np.sqrt(gram[0])),minus_norm=float(np.sqrt(gram[1])),cosine=float(gram[2]/np.sqrt(gram[0]*gram[1])),gram=gram.tolist(),aggregate_reconstruction_relative_error=float(np.sqrt(err[1.]/den[1.])));max_reconstruction=max(max_reconstruction,wm['aggregate_reconstruction_relative_error']);assert wm['aggregate_reconstruction_relative_error']<=2e-4;close(wm,out['weight_metric']);stored=np.array(out['weight_metric']['gram']);max_err=max(max_err,float(np.max(abs(stored-gram)/np.maximum(1,abs(gram)))));assert max_err<=1e-8;computed[tid,r['kind'],r['state']]=contrast
        for f in err:
            fg=fgram[f];fm=dict(contrast=float(np.sqrt(max(0,fg[0]+fg[1]-2*fg[2]))/(np.sqrt(fg[0])+np.sqrt(fg[1]))),plus_norm=float(np.sqrt(fg[0])),minus_norm=float(np.sqrt(fg[1])),cosine=float(fg[2]/np.sqrt(fg[0]*fg[1])));close(fm,out['gauge_controls'][str(f)]['factor_metric']);ww={**wm,'aggregate_reconstruction_relative_error':float(np.sqrt(err[f]/den[f]))};close(ww,out['gauge_controls'][str(f)]['weight_metric']);assert abs(out['gauge_controls'][str(f)]['weight_metric']['contrast']-out['weight_metric']['contrast'])<=1e-10
    initial={t['task_id']:computed[t['task_id'],'self','frozen'] for t in tasks};native={t['task_id']:computed[t['task_id'],'self','native'] for t in tasks};anchor={t['task_id']:computed[t['task_id'],'anchor','native'] for t in tasks};gap=stats(cfg,tasks,{k:initial[k]-native[k] for k in initial});count=sum(native[k]<=.5*v for k,v in initial.items());gates=dict(six_attenuated=count>=6,three_positive_domains=sum(v>0 for v in gap['by_dataset'].values())>=3,gap_CI_positive=gap['CI95'][0]>0,all_reconstruction_and_gauge_checks=True)
    for name,values in [('frozen',initial),('native',native),('anchor_secondary',anchor)]:close(stats(cfg,tasks,values),s[name])
    close(gap,s['frozen_minus_native']);assert count==s['attenuated_episodes'] and gates==s['gates'] and s['primary_gate_passed']==all(gates.values());elapsed=time.monotonic()-started;total=m['CPU_prepare_seconds']+m['CPU_compute_seconds']+elapsed;assert total<=240
    report=dict(status='passed',support_states=24,independent_dense_layer_gradient_pairs=layers,gauge_product_and_coordinate_checks=gauge_checks,max_dense_compact_Gram_relative_error=max_err,max_aggregate_factor_reconstruction_relative_error=max_reconstruction,metrics_intervals_gates_replayed=True,GPU_seconds=0,new_training=0,query_inputs_or_labels_used=False,CPU_audit_seconds=elapsed,CPU_total_stage_wall_seconds=total,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='KnownLoRAtangentgradientrecoveryfromarchivedfactorgradients. ProductFrobeniusmetric,notactualAdamWorqueryfunctionalupdate. Exactbinaryfactorrescalingsverifygaugealgebra;noalternativegaugeneuralforwardortraining.')
    write(run/'audit.json',report);s['status']='completed_audited';write(run/'summary.json',s);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
