"""Independent SVD/finite-difference and parameter-gradient statistic audit."""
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


def checks(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h


def score(raw,train,test):
    unit=np.asarray(raw,np.float64);unit=unit/np.linalg.norm(unit,axis=1,keepdims=True)
    x=unit-unit[train].mean(0)
    x/=np.sqrt(np.square(x[train]).sum()/len(train))
    u,s,vt=np.linalg.svd(x[train],full_matrices=False)
    y=np.eye(5)[np.asarray(train)//5]-.2
    w=(vt.T*(s/(s*s+1)))@u.T@y
    return x[test]@w+.2


def ce(scores,labels):
    z=4*np.asarray(scores,np.float64);m=z.max(1)
    return float(np.mean(m+np.log(np.exp(z-m[:,None]).sum(1))-z[np.arange(len(z)),labels]))


def loss(kind,sraw,qraw,text):
    if kind=='query_ridge':
        x=np.r_[sraw,qraw[25:]];return ce(score(x,np.arange(25),np.arange(25,100)),np.repeat(np.arange(5),15))
    if kind=='native_CE':
        x=sraw/np.linalg.norm(sraw,axis=1,keepdims=True);return ce(x@text.astype(np.float64).T,np.repeat(np.arange(5),5))
    values=[]
    for j in range(5):
        held=np.arange(j,25,5);train=np.array([i for i in range(25) if i not in held])
        assert np.array_equal(np.bincount(train//5),[4]*5)
        selected=held if kind=='cross_predictive' else train
        values.append(ce(score(sraw,train,selected),selected//5))
    return float(np.mean(values))


def local_audit(run):
    begin=time.monotonic();m=read(run/'metadata.json');assert m['status']=='registered' and not m['failures']
    def stop(*_):raise TimeoutError('CPU local-smoke45s cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,45);checks(run,m)
    tasks=read(run/'tasks.json');values=read(run/'local_losses.json');inputs=np.load(run/'inputs.npz');errors=[]
    for index,t in enumerate(tasks):
        tid=t['task_id'];s=inputs[tid+'__support_raw'].astype(np.float64);q=inputs[tid+'__query_raw'].astype(np.float64);text=inputs[tid+'__text']
        for k,kind in enumerate(['cross_predictive','self_fitted','native_CE','query_ridge']):
            observed=loss(kind,s,q,text);assert abs(observed-values[tid][kind])<1e-10
            shape=(100,512) if kind=='query_ridge' else (25,512)
            direction=np.random.default_rng(83894+4*index+k).standard_normal(shape);direction/=np.linalg.norm(direction)
            if kind=='query_ridge':
                plus=np.r_[s,q[25:]]+1e-4*direction;minus=np.r_[s,q[25:]]-1e-4*direction
                pp=loss(kind,plus[:25],plus,text);mm=loss(kind,minus[:25],minus,text)
            else:pp=loss(kind,s+1e-4*direction,q,text);mm=loss(kind,s-1e-4*direction,q,text)
            fd=(pp-mm)/(2e-4);analytic=float(np.sum(inputs[tid+'__gradient_'+kind]*direction))
            error=abs(fd-analytic);relative=error/max(abs(fd),abs(analytic),1e-30)
            assert error<=1e-8 or relative<=1e-5
            errors.append(dict(task_id=tid,objective=kind,finite_difference=fd,analytic=analytic,absolute_error=error,relative_error=relative))
    report=dict(status='passed',tasks=8,independent_directional_checks=32,method='NumPy primalSVD/CE vs saved PyTorch dual-solve gradients',
                maximum_absolute_error=max(r['absolute_error'] for r in errors),checks=errors,CPU_seconds=time.monotonic()-begin,command=[sys.executable,*sys.argv])
    write(run/'local_audit.json',report);m['CPU_local_smoke_seconds']=report['CPU_seconds'];m['artifact_hashes']['local_audit.json']=sha(run/'local_audit.json')
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:v for k,v in report.items() if k!='checks'}),flush=True)


def metric(s,q):
    ss=float(np.einsum('i,i->',s,s));qq=float(np.einsum('i,i->',q,q));sq=float(np.einsum('i,i->',s,q))
    return dict(cosine=sq/np.sqrt(ss*qq),training_norm=np.sqrt(ss),evaluation_norm=np.sqrt(qq),inner_product=sq)


def stats(values,tasks,datasets):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in datasets]);assert a.shape==(4,2)
    draws=[]
    for choices in itertools.product([(0,0),(0,1),(1,0),(1,1)],repeat=4):draws.append(sum(a[d,i]+a[d,j] for d,(i,j) in enumerate(choices))/8)
    return dict(mean=float(a.mean()),CI95=np.percentile(draws,[2.5,97.5],method='linear').tolist(),
                by_dataset={d:float(a[i].mean()) for i,d in enumerate(datasets)})


def audit(run):
    begin=time.monotonic();m=read(run/'metadata.json');assert m['status']=='computed_pending_audit' and not m['failures']
    def stop(*_):raise TimeoutError('Cumulative CPU local/summary/audit120s cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,120-m['CPU_local_smoke_seconds']-m['CPU_summary_seconds']);checks(run,m)
    tasks=read(run/'tasks.json');images=read(run/'images.json');inputs=np.load(run/'inputs.npz');cfg=m['config']
    local=read(run/'local_audit.json');assert local['status']=='passed' and local['independent_directional_checks']==32
    records={r['task_id']:r for r in [json.loads(s) for s in (run/'full_records.jsonl').read_text().splitlines()]}
    assert len(tasks)==len(records)==8 and len(images)==792
    assert {d:[t['episode_id'] for t in tasks if t['dataset']==d] for d in cfg['datasets']}=={d:[0,1] for d in cfg['datasets']}
    for row in images.values():assert sha(row['path'])==row['sha256']
    episodes=[];smokes=0
    for t in tasks:
        tid=t['task_id'];r=records[tid];assert sha(run/r['path'])==r['sha256']
        assert r['parameters_unchanged'] and r['parameter_hash_before']==r['parameter_hash_after'] and r['no_assigned_gradients']
        assert r['native_forward_bitexact'] and r['training_objective_encoder_rows']==list(range(25)) and r['query_risk_evaluation_only'] and r['new_training_steps']==0
        assert r['parameter_metadata']==t['support_VJP']['parameter_metadata']
        assert len(r['parameter_metadata'])==72 and sum(np.prod(p['shape']) for p in r['parameter_metadata'])==884736
        assert max(r['cotangent_cast_relative_errors'].values())<=.002
        with np.load(t['locus_control']['support_path']) as s,np.load(t['locus_control']['query_path']) as q:
            np.testing.assert_array_equal(s['raw'],inputs[tid+'__support_raw']);np.testing.assert_array_equal(q['raw'],inputs[tid+'__query_raw'])
            cegradient=s['parameter_support_gradient'].copy();nativeq=q['parameter_query_gradient'].copy()
        with np.load(run/r['path']) as z:
            gradients={}
            for kind,n in [('cross_predictive',5),('self_fitted',5),('query_ridge',13)]:
                b=z[kind+'__batches'];g=z[kind+'__gradient'];assert b.shape==(n,884736) and g.shape==(884736,)
                np.testing.assert_array_equal(b.astype(np.float64).sum(0),g);assert np.isfinite(g).all();gradients[kind]=g.copy()
                if kind+'__smoke_direct' in z:
                    d=z[kind+'__smoke_direct'];err=float(np.linalg.norm(d.astype(np.float64)-g)/np.linalg.norm(g))
                    assert err<=.0002 and abs(err-r[kind+'_direct_chain_relative_error'])<1e-10;smokes+=1
            np.testing.assert_array_equal(z['support_native_reference_raw'],inputs[tid+'__support_raw'])
            np.testing.assert_array_equal(z['query_native_reference_raw'],inputs[tid+'__query_raw'])
        candidates={k:gradients[k] for k in ['cross_predictive','self_fitted']};candidates['native_CE']=cegradient
        episodes.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],
                             query_ridge_alignment={k:metric(v,gradients['query_ridge']) for k,v in candidates.items()},
                             native_head_query_alignment={k:metric(v,nativeq) for k,v in candidates.items()}))
    assert smokes==2
    expected=read(run/'summary.json');close(episodes,expected['episodes'])
    metrics={k:stats({r['task_id']:r['query_ridge_alignment'][k]['cosine'] for r in episodes},tasks,cfg['datasets'])
             for k in ['cross_predictive','self_fitted','native_CE']}
    differences={k:stats({r['task_id']:r['query_ridge_alignment']['cross_predictive']['cosine']-r['query_ridge_alignment'][k]['cosine'] for r in episodes},tasks,cfg['datasets'])
                 for k in ['self_fitted','native_CE']}
    close(metrics,expected['query_ridge_alignment']);close(differences,expected['differences'])
    gates=dict(primary_cosine_at_least_point03=metrics['cross_predictive']['mean']>=.03-1e-12)
    for k,d in differences.items():
        gates[k+'_point']=d['mean']>=.03-1e-12;gates[k+'_CI']=d['CI95'][0]>1e-12
        gates[k+'_three_domains']=sum(v>1e-12 for v in d['by_dataset'].values())>=3;gates[k+'_worst_domain']=min(d['by_dataset'].values())>=-.02-1e-12
    assert gates==expected['gates'] and all(gates.values())==expected['predictive_objective_prerequisite_passed']
    assert not expected['accuracy_gain_measured'] and not expected['held_support_validation_claimed']
    gpu=sum(s['elapsed_seconds'] for s in m['stages'].values());assert gpu<=600 and all(s['status']=='completed' for s in m['stages'].values())
    peak=max(r['peak_GPU_reserved_bytes'] for r in records.values());assert peak<=5*1024**3
    elapsed=time.monotonic()-begin;cpu=m['CPU_prepare_seconds']+m['CPU_local_smoke_seconds']+m['CPU_summary_seconds']+elapsed
    assert cpu-m['CPU_prepare_seconds']<=120 and m['CPU_prepare_seconds']<=90
    report=dict(status='passed',tasks=8,images_checked=792,independent_SVD_finite_differences=32,direct_chain_checks=smokes,
                all_parameter_batches_reconstructed=True,statistics_replayed=True,CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,
                GPU_stage_seconds=gpu,peak_GPU_reserved_bytes=peak,new_neural_fits=0,accuracy_gain_measured=False,command=[sys.executable,*sys.argv])
    write(run/'audit.json',report);m['audit_sha256']=sha(run/'audit.json');m['status']='completed_audited';write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--stage',choices=['local','full'],default='full');a=p.parse_args()
    if a.stage=='local':local_audit(a.run.resolve())
    else:audit(a.run.resolve())
