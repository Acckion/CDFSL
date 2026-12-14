"""Independent cotangent/outer-product and transfer-statistic audit."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:close(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    elif isinstance(a,(str,bool,int)) or a is None:assert a==b
    else:assert abs(a-b)<=1e-10+1e-8*abs(a)


def ce(raw,text,labels):
    x=raw.astype(np.float64);t=text.astype(np.float64);n=np.linalg.norm(x,axis=1,keepdims=True);u=x/n
    z=4*u@t.T;p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    dy=p-np.eye(5)[labels];dy/=len(labels);du=4*dy@t
    g=(du-u*(du*u).sum(1,keepdims=True))/n
    return g


def metric(s,q):
    sq=np.einsum('i,i->',s,q);ss=np.einsum('i,i->',s,s);qq=np.einsum('i,i->',q,q)
    return dict(gamma=float(sq/ss),cosine=float(sq/np.sqrt(ss*qq)),support_gradient_norm=float(np.sqrt(ss)),
                query_gradient_norm=float(np.sqrt(qq)),dot_product=float(sq))


def statistics(values,tasks,datasets):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in datasets]);assert a.shape==(4,2)
    boot=[]
    for choices in itertools.product([(0,0),(0,1),(1,0),(1,1)],repeat=4):
        boot.append(sum(a[d,i]+a[d,j] for d,(i,j) in enumerate(choices))/8)
    return dict(mean=float(a.mean()),CI95=np.percentile(boot,[2.5,97.5],method='linear').tolist(),
                by_dataset={d:float(a[i].mean()) for i,d in enumerate(datasets)})


def audit(run):
    begin=time.monotonic();m=read(run/'metadata.json');assert m['status']=='computed_pending_audit' and not m['failures']
    def stop(*_):raise TimeoutError('Fixed cumulative CPU summary/audit120s limit')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,120-m['CPU_summary_seconds'])
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    cfg=m['config'];tasks=read(run/'tasks.json');images=read(run/'images.json');inputs=np.load(run/'inputs.npz')
    records={r['task_id']:r for r in [json.loads(s) for s in (run/'full_records.jsonl').read_text().splitlines()]}
    assert len(tasks)==len(records)==8 and len(images)==792
    assert {d:[t['episode_id'] for t in tasks if t['dataset']==d] for d in cfg['datasets']}=={d:[0,1] for d in cfg['datasets']}
    for row in images.values():assert sha(row['path'])==row['sha256']
    expected=read(run/'summary.json');episodes=[];max_cotangent_error=0.;max_outer_error=0.;smoke_loci=0
    for t in tasks:
        tid=t['task_id'];r=records[tid];assert sha(run/r['path'])==r['sha256']
        assert r['parameters_unchanged'] and r['parameter_hash_before']==r['parameter_hash_after'] and r['no_assigned_model_gradients']
        assert not r['query_labels_passed_to_encoder'] and r['new_training_steps']==0 and r['reused_query_cotangents_for_diagnostic_only']
        sraw=inputs[tid+'__support_raw'];qraw=inputs[tid+'__query_raw'];text=inputs[tid+'__text']
        gs=ce(sraw,text,np.repeat(np.arange(5),5));gq=ce(qraw[25:],text,np.repeat(np.arange(5),15))
        for a,b in [(gs,inputs[tid+'__support_raw_gradient']),(gq,inputs[tid+'__query_raw_gradient'])]:
            err=float(np.linalg.norm(a-b)/np.linalg.norm(b));max_cotangent_error=max(max_cotangent_error,err);assert err<1e-10
        with np.load(t['locus_control']['support_path']) as s,np.load(t['locus_control']['query_path']) as q:
            np.testing.assert_array_equal(s['raw'],sraw);np.testing.assert_array_equal(q['raw'],qraw)
            np.testing.assert_array_equal(s['support_raw_gradient'],inputs[tid+'__support_raw_gradient'])
            np.testing.assert_array_equal(q['query_raw_gradient'],inputs[tid+'__query_raw_gradient'])
            metrics=dict(native_QKV=metric(s['parameter_support_gradient'].astype(np.float64),q['parameter_query_gradient'].astype(np.float64)))
        with np.load(run/r['path']) as z:
            for kind in ['post_MLP','post_block']:
                p=r['placements'][kind]
                assert p['up_parameters']==147456 and p['up_values_unchanged'] and p['no_assigned_up_gradients']
                assert p['zero_adapter_native_forward_exact'] and p['repeated_forward_exact']
                for group,count in [('support',5),('query',8)]:
                    batches=z[kind+'__'+group+'_batches'];total=z[kind+'__'+group+'_gradient']
                    assert batches.shape==(count,147456) and total.shape==(147456,)
                    np.testing.assert_array_equal(batches.astype(np.float64).sum(0),total)
                    assert np.isfinite(total).all() and p[group+'_cotangent_cast_error']<=.002
                np.testing.assert_array_equal(z[kind+'__support_raw'],sraw)
                np.testing.assert_array_equal(z[kind+'__query_raw'],qraw[20:])
                metrics[kind]=metric(z[kind+'__support_gradient'],z[kind+'__query_gradient'])
                if kind+'__smoke_gradient' in z:
                    assert p['direct_chain_relative_error']<=.0002
                    direct=z[kind+'__smoke_direct'];chain=z[kind+'__smoke_gradient']
                    assert np.linalg.norm(direct.astype(np.float64)-chain)/np.linalg.norm(chain.astype(np.float64))<=.0002
                    expected_gradient=[]
                    for layer in range(12):
                        latent=z[kind+'__smoke_latent_'+str(layer)].astype(np.float64).reshape(-1,16)
                        gout=z[kind+'__smoke_cotangent_'+str(layer)].astype(np.float64).reshape(-1,768)
                        expected_gradient.append((gout.T@latent).reshape(-1)/1024)
                    analytic=np.concatenate(expected_gradient)
                    error=float(np.linalg.norm(analytic-chain)/np.linalg.norm(chain.astype(np.float64)))
                    max_outer_error=max(max_outer_error,error);assert error<=.002;smoke_loci+=1
        episodes.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],metrics=metrics))
    assert smoke_loci==2
    close(episodes,expected['episodes'])
    gamma={name:statistics({r['task_id']:r['metrics'][name]['gamma'] for r in episodes},tasks,cfg['datasets'])
           for name in ['post_block','post_MLP','native_QKV']}
    differences={name:statistics({r['task_id']:r['metrics']['post_block']['gamma']-r['metrics'][name]['gamma'] for r in episodes},tasks,cfg['datasets'])
                 for name in ['post_MLP','native_QKV']}
    close(gamma,expected['gamma']);close(differences,expected['differences'])
    gates=dict(primary_mean_gamma_at_least_point05=gamma['post_block']['mean']>=.05-1e-12)
    for name,d in differences.items():
        gates[name+'_point']=d['mean']>=.05-1e-12;gates[name+'_CI']=d['CI95'][0]>1e-12
        gates[name+'_three_domains']=sum(v>1e-12 for v in d['by_dataset'].values())>=3
        gates[name+'_worst_domain']=min(d['by_dataset'].values())>=-.05-1e-12
    assert gates==expected['gates'] and all(gates.values())==expected['locus_transfer_prerequisite_passed']
    assert not expected['accuracy_gain_measured']
    gpu=sum(r['elapsed_seconds'] for r in m['stages'].values());assert gpu<=600 and all(r['status']=='completed' for r in m['stages'].values())
    peak=max(r['peak_GPU_reserved_bytes'] for r in records.values());assert peak<=5*1024**3
    elapsed=time.monotonic()-begin;assert elapsed+m['CPU_summary_seconds']<=120 and m['CPU_prepare_seconds']<=90
    report=dict(status='passed',tasks=8,unique_zero_adapter_loci=16,raw_images_checked=792,
                maximum_raw_cotangent_relative_error=max_cotangent_error,maximum_smoke_outer_product_relative_error=max_outer_error,
                independent_smoke_loci=smoke_loci,per_episode_statistics_replayed=True,CPU_audit_seconds=elapsed,
                CPU_total_seconds=m['CPU_prepare_seconds']+m['CPU_summary_seconds']+elapsed,GPU_stage_seconds=gpu,
                peak_GPU_reserved_bytes=peak,new_neural_fits=0,accuracy_gain_measured=False,command=[sys.executable,*sys.argv])
    write(run/'audit.json',report);m['audit_sha256']=sha(run/'audit.json');m['status']='completed_audited';write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
