"""Independent SVD, finite-precision dot-product bounds, predictions and statistics."""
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
def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit'
    def stop(*_):raise TimeoutError('Fixed120second audit cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,120)
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'];lookup={(r['task_id'],r['kind']):r for r in read(run/'inputs.json')};tasks=read(run/'tasks.json');records={r['task_id']:r for r in read(run/'score_records.json')};summary=read(run/'summary.json');metric_rows={r['task_id']:r for r in summary['episodes']};maximum=0.;vectors=0;near_ties=0;cpu_gpu_discrepancies=0;ridge_count=0;checked_states=0
    for stage in ['smoke','full']:
        recs=lines(run/f'{stage}_records.jsonl');state_rows=[r for r in recs if r['kind']!='factorial'];assert len(state_rows)==(4 if stage=='smoke' else 16)
        for r in recs:
            assert sha(run/r['path'])==r['sha256']
            if r['kind']=='factorial':continue
            assert not r['query_labels_used'] and not r['training_performed'] and r['original_logits_and_F_bitexact'];assert r['parameter_hash_before']==r['parameter_hash_after'];assert r['peak_GPU_reserved_bytes']<=5*1024**3
            e=lookup[r['task_id'],r['kind']];n=10 if stage=='smoke' else 100
            with np.load(run/r['path']) as z,np.load(e['output']) as parent:
                np.testing.assert_array_equal(z['logits'],parent[e['logit_key']][:n]);np.testing.assert_array_equal(z['F'],parent[e['feature_key']][:n]);assert z['Vnative'].shape==(n,512) and z['Tnative'].shape==(5,512);assert z['Vnative'].dtype==z['Tnative'].dtype==np.float16
                assert np.isfinite(z['Vnative']).all() and np.isfinite(z['Tnative']).all()
            archive=torch.load(e['adapters'],map_location='cpu',weights_only=True);assert set(archive['initial'])==set(archive['trained']) and len(archive['trained'])==145;checked_states+=1
    y=np.repeat(np.arange(5),15);counts={}
    for task in tasks:
        tid=task['task_id'];counts[tid]={};sr=records[tid];assert sha(run/sr['path'])==sr['sha256']
        with np.load(run/sr['path']) as recorded:
            for kind in ['joint','Qwen','Qwen_flat','Qwen_permuted','CLIP']:
                e=lookup[tid,kind]
                with np.load(e['output']) as z:x=np.array(z[e['feature_key']],dtype=np.float64)
                x/=np.linalg.norm(x,axis=1,keepdims=True);x-=x[:25].mean(axis=0);x/=np.linalg.norm(x[:25])/5;u,s,v=np.linalg.svd(x[:25],full_matrices=False);w=(v.T*(s/(s*s+1)))@u.T@(np.eye(5)[np.repeat(np.arange(5),5)]-.2);scores=x@w+.2
                error=float(np.max(abs(scores-recorded[kind+'_ridge'])));maximum=max(maximum,error);assert error<1e-11;np.testing.assert_array_equal(scores.argmax(1),recorded[kind+'_ridge'].argmax(1));counts[tid][kind+'_ridge']=int(np.sum(scores[25:].argmax(1)==y));ridge_count+=1
            banks={}
            for short,kind in [('B','joint'),('Q','Qwen')]:
                with np.load(run/'full_outputs'/f'{tid}_{kind}.npz') as z:banks[short]={k:z[k].copy() for k in z.files}
            with np.load(run/'full_outputs'/f'{tid}_factorial.npz') as h:
                for key in ['BB','BQ','QB','QQ']:
                    a=banks[key[0]]['Vnative'].astype(np.float64);b=banks[key[1]]['Tnative'].astype(np.float64);exact=(4*a)@b.T;abs_sum=(4*abs(a))@abs(b).T;gamma=512*2**-24/(1-512*2**-24);bound=abs(exact)*2**-11+gamma*abs_sum+2**-24
                    assert np.all(abs(exact-h[key])<=bound+1e-12);np.testing.assert_array_equal(h[key],h[key].astype(np.float16).astype(np.float32));np.testing.assert_array_equal(h[key],recorded[key])
                    order=np.sort(exact,axis=1);certified=order[:,-1]-order[:,-2]>2*bound.max(axis=1);np.testing.assert_array_equal(exact.argmax(1)[certified],h[key].argmax(1)[certified]);near_ties+=int((~certified).sum());cpu_gpu_discrepancies+=int(np.sum(exact.astype(np.float16).argmax(1)!=h[key].argmax(1)));vectors+=len(a)
                    counts[tid][key]=int(np.sum(h[key][25:].argmax(1)==y))
                np.testing.assert_array_equal(h['BB'],banks['B']['logits']);np.testing.assert_array_equal(h['QQ'],banks['Q']['logits'])
        assert counts[tid]==metric_rows[tid]['correct']
    draws=np.random.default_rng(83721).integers(2,size=(4000,4,2));arrays={k:np.array([[counts[t['task_id']][k] for t in tasks if t['dataset']==d] for d in cfg['datasets']],dtype=np.int64) for k in next(iter(counts.values()))};contrasts={}
    for c in ['joint','Qwen_flat','Qwen_permuted','CLIP']:contrasts['Qwen_ridge_minus_'+c]=arrays['Qwen_ridge']-arrays[c+'_ridge']
    for c in ['BQ','QB','QQ']:contrasts[c+'_minus_BB']=arrays[c]-arrays['BB']
    for group,aa in [('accuracy',arrays),('deltas',contrasts)]:
        for k,v in aa.items():
            point=float(v.sum()*100/600);sample=np.stack([v[j][draws[:,j]].sum(1) for j in range(4)]).sum(axis=0)*100/600;ref=summary[group][k];np.testing.assert_allclose(point,ref['mean_pp'],atol=1e-12,rtol=0);np.testing.assert_allclose(np.percentile(sample,[2.5,97.5]),ref['CI95_pp'],atol=1e-12,rtol=0)
            for j,d in enumerate(cfg['datasets']):np.testing.assert_allclose(v[j].sum()*100/150,ref['by_dataset_pp'][d],atol=1e-12,rtol=0)
    gates={}
    for c in ['joint','Qwen_permuted']:
        v=summary['deltas']['Qwen_ridge_minus_'+c];gates[c+'_gain']=v['mean_pp']+1e-10>=.5;gates[c+'_CI']=v['CI95_pp'][0]>1e-10
    gates['self_corner_and_F_parity']=True;assert gates==summary['gates'] and all(gates.values())==summary['visual_mechanism_gate_passed'];history=cfg.get('technical_continuation',{});previous=read(ROOT/history['failed_run']/'metadata.json') if history else None
    if previous:assert previous['stages']['smoke']['completed_states']==0 and previous['stages']['smoke']['elapsed_seconds']==history['GPU_seconds_already_used']
    gpu=history.get('GPU_seconds_already_used',0)+sum(m['stages'][k]['elapsed_seconds'] for k in ['smoke','full']);elapsed=time.monotonic()-start;cpu=m['CPU_prepare_seconds']+m['CPU_analysis_seconds']+elapsed+(previous['CPU_prepare_seconds'] if previous else 0);assert gpu<=300 and cpu<=270
    report=dict(status='passed',checkpoint_states=checked_states,independent_SVD_readouts=ridge_count,max_ridge_score_error=maximum,FP16_dot_vectors_audited=vectors,uncertified_near_tie_rows=near_ties,actual_CPU_FP16_vs_GPU_prediction_discrepancies=cpu_gpu_discrepancies,full_self_corner_and_F_bitexact=True,all_metrics_intervals_gates_replayed=True,GPU_seconds=gpu,peak_GPU_reserved_bytes=max(r['peak_GPU_reserved_bytes'] for k in ['smoke','full'] for r in lines(run/f'{k}_records.jsonl') if r['kind']!='factorial'),CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Independent checkpoint membership/hashes,cached-feature SVDs,FP64 dot/error bounds and statistics; no independent full encoder rerun. Near-tie rows retained with GPU-recorded predictions, never discarded. Head-swap gauge/compatibility limitations remain.')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);summary['status']='completed_audited';write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
