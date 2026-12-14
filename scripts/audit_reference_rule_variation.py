"""Independent primal-SVD and pairwise-dispersion audit; no study imports."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
POOLS=['A','B','C'];ENCODERS=POOLS+['frozen']
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def normal(x):
    a=np.array(x,dtype=float,copy=True)
    return a/np.sqrt(np.einsum('ij,ij->i',a,a))[:,None]


def primal(x,ids,sigma):
    mu=np.sum(x[ids],axis=0)/len(ids);z=(x-mu)/sigma
    u,s,vt=np.linalg.svd(z[ids],full_matrices=False)
    labels=np.eye(5)[(np.asarray(ids)%25)//5]-.2
    w=vt.T@((s/(s*s+1))[:,None]*(u.T@labels))
    return z@w+.2


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-10,(a,b)
    else:assert a==b,(a,b)


def main():
    start=time.monotonic();ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);args=ap.parse_args()
    run=args.run.resolve();m=read(run/'metadata.json');cfg=m['config']
    def fail(*_):raise TimeoutError('Registered120second CPU audit limit')
    signal.signal(signal.SIGALRM,fail);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_seconds'])
    for path,h in m['pinned'].items():assert sha(Path(path))==h,path
    parent=ROOT/cfg['parent_run'];pm=read(parent/'metadata.json')
    rows={(r['task_id'],r['training_pool']):r for s in ['smoke','full'] for r in pm['stages'][s]['outputs']}
    tasks=read(run/'tasks.json');result=read(run/'results.json')
    perq=[json.loads(s) for s in (run/'per_query.jsonl').read_text().splitlines()]
    assert len(perq)==600 and len(result['episodes'])==8
    checked=0;max_error=0.;max_identity=0.;tables=[]
    for task,ep in zip(tasks,result['episodes']):
        assert task['task_id']==ep['task_id']
        ext=ROOT/pm['config']['reference_feature_run']/task['reference_output']['path']
        with np.load(ext,allow_pickle=False) as f:eb=[f[k][:50].copy() for k in ['initial_F','trained_F']]
        with np.load(task['cached']['output'],allow_pickle=False) as f:
            maps={'frozen':normal(np.concatenate([f['frozen_F'][:25],eb[0],f['frozen_F'][25:]])),
                  'A':normal(np.concatenate([f['adapted_F'][:25],eb[1],f['adapted_F'][25:]]))}
        for pool in ['B','C']:
            with np.load(parent/rows[task['task_id'],pool]['path'],allow_pickle=False) as f:maps[pool]=normal(f['F'])
        sigma=np.sqrt(np.var(maps['frozen'][:75],axis=0).sum());assert abs(sigma-ep['sigma_initial75'])<1e-12
        with np.load(run/ep['path'],allow_pickle=False) as f:
            assert sha(run/ep['path'])==ep['sha256'];actual=f['singleton_scores'].copy();full=f['full25_scores'].copy()
        eptable={};qq=[r for r in perq if r['task_id']==task['task_id']]
        assert len(qq)==75
        for pi,pool in enumerate(ENCODERS):
            eptable[pool]={}
            for ri,ref in enumerate(POOLS):
                calculated=np.stack([primal(maps[pool],[ri*25+c*5+l for c in range(5)],sigma)[75:] for l in range(5)])
                all25=primal(maps[pool],list(range(ri*25,(ri+1)*25)),sigma)[75:]
                max_error=max(max_error,float(abs(calculated-actual[pi,ri]).max()),float(abs(all25-full[pi,ri]).max()))
                np.testing.assert_allclose(calculated,actual[pi,ri],atol=1e-10,rtol=0)
                np.testing.assert_allclose(all25,full[pi,ri],atol=1e-10,rtol=0);checked+=6
                probs=np.exp(calculated-np.max(calculated,axis=2,keepdims=True));probs/=np.sum(probs,axis=2,keepdims=True)
                avg=np.sum(probs,axis=0)/5;lab=np.arange(75)//15;onehot=np.identity(5)[lab]
                loss=np.einsum('lqc,lqc->lq',probs-onehot,probs-onehot).mean(0)
                meanloss=np.einsum('qc,qc->q',avg-onehot,avg-onehot)
                # Sum of pairwise distances/H^2 independently reconstructs the dispersion.
                disp=sum(np.einsum('qc,qc->q',probs[a]-probs[b],probs[a]-probs[b]) for a in range(5) for b in range(a+1,5))/25
                max_identity=max(max_identity,float(abs(loss-meanloss-disp).max()))
                ip=probs.argmax(2);mp=avg.argmax(1);fp=all25.argmax(1);ic=ip==lab;mc=mp==lab;fc=fp==lab
                cell={'n':75,'individual_correct_counts':np.count_nonzero(ic,axis=1).tolist(),
                      'mean_correct':int(np.count_nonzero(mc)),'full25_correct':int(np.count_nonzero(fc)),
                      'mean_rescues_full25':int(np.count_nonzero(mc&~fc)),'mean_breaks_full25':int(np.count_nonzero(~mc&fc)),
                      'all_heads_wrong':int(np.count_nonzero(~np.any(ic,axis=0))),
                      'all_heads_same_wrong':int(np.count_nonzero(np.all(ip==ip[0],axis=0)&~ic[0])),
                      'full25_recovers_all_heads_wrong':int(np.count_nonzero(fc&~np.any(ic,axis=0))),
                      'individual_Brier':float(loss.mean()),'mean_Brier':float(meanloss.mean()),'reference_dispersion':float(disp.mean())}
                stored=ep['summary']['cells'][pool][ref]
                for key,val in cell.items():compare(val,stored[key])
                eptable[pool][ref]=cell
                for qi,q in enumerate(qq):
                    assert q['query_position']==qi and q['image_key']==task['all_image_keys'][75+qi] and q['label']==lab[qi]
                    compare(q['predictions'][pool][ref],{'individual':ip[:,qi].tolist(),'mean':int(mp[qi]),'full25':int(fp[qi])})
        tables.append((task['dataset'],eptable))
    def verify_aggregation(group,actual):
        accumulated={}
        for p in ENCODERS:
            accumulated[p]={}
            for r in POOLS:
                cc=[table[p][r] for _,table in group]; n=sum(c['n'] for c in cc)
                stored=actual['cells'][p][r];vals={}
                for key in cc[0]:
                    if key=='n':val=n
                    elif key in ['individual_Brier','mean_Brier','reference_dispersion']:val=sum(c[key]*c['n'] for c in cc)/n
                    else:val=np.asarray([c[key] for c in cc]).sum(axis=0).tolist()
                    compare(val,stored[key]);vals[key]=val
                vals['mean_accuracy_pct']=vals['mean_correct']*100/n
                vals['individual_mean_accuracy_pct']=float(np.mean(vals['individual_correct_counts'])*100/n)
                vals['full25_accuracy_pct']=vals['full25_correct']*100/n
                for key in ['mean_accuracy_pct','individual_mean_accuracy_pct','full25_accuracy_pct']:compare(vals[key],stored[key])
                accumulated[p][r]=vals
        weights=np.full((3,3),1/6);np.fill_diagonal(weights,-1/3)
        for key in actual['role_contrasts']:
            matrix=np.array([[accumulated[p][r][key] for r in POOLS] for p in POOLS]);contrast=float((matrix*weights).sum())
            compare(contrast,actual['role_contrasts'][key]['independent_minus_own'])
            own=float(matrix.diagonal().mean());compare(own,actual['role_contrasts'][key]['own'])
            compare(own+contrast,actual['role_contrasts'][key]['independent'])
            frozen=np.array([[accumulated['frozen'][r][key] for r in POOLS] for _ in POOLS])
            assert abs(float((frozen*weights).sum()))<1e-12
    verify_aggregation(tables,result['summary'])
    for d,val in result['by_dataset'].items():verify_aggregation([t for t in tables if t[0]==d],val)
    assert checked==576 and max_identity<1e-12
    audit={'status':'passed','auditor_sha256':sha(Path(__file__)),'command':sys.argv,
           'results_sha256':sha(run/'results.json'),'per_query_sha256':sha(run/'per_query.jsonl'),
           'primal_SVD_heads_reconstructed':checked,'max_score_error':max_error,
           'pairwise_dispersion_identity_max_error':max_identity,'query_assignments':len(perq),
           'all_cell_counts_predictions_and_role_aggregates_verified':True,'raw_images_redecoded':0,
           'parent_image_and_state_audit_reused':str(parent/'independent_audit.json'),
           'CPU_seconds':time.monotonic()-start,'GPU_seconds':0}
    (run/'independent_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit))


if __name__=='__main__':main()
