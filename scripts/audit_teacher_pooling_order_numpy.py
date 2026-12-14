"""Independent sigmoid, graph least-squares and scalar pooling audit."""
import argparse
import os
import sys
import time
import signal
import itertools
import numpy as np
def expit(x):
    x=np.asarray(x,dtype=np.float64);out=np.empty_like(x);positive=x>=0
    out[positive]=1/(1+np.exp(-x[positive]))
    e=np.exp(x[~positive]);out[~positive]=e/(1+e)
    return out


def logsumexp(x,axis=-1):
    return np.logaddexp.reduce(x,axis=axis)


def softmax(x,axis=-1):
    return np.exp(x-np.expand_dims(logsumexp(x,axis),axis))


def logit(x):
    return np.log(x)-np.log1p(-x)
from run_kd_readout_replication import ROOT,read,write,sha,timer


def direction(x):
    c=np.asarray(x-x.mean(-1,keepdims=True),np.float64)
    return c/np.linalg.norm(c,axis=-1,keepdims=True)


def main(run):
    start=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];timer(cfg['budget']['CPU_audit_seconds'])
    assert reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']}
    assert reg['source_hashes']=={p:sha(p) for p in reg['source_hashes']}
    marker=read(run/'predictions_frozen_before_outcomes.json');assert marker['scores_sha256']==sha(run/'scores.npz') and marker['tasks_sha256']==sha(run/'tasks.json')
    z=np.load(run/'scores.npz');orig=np.load(ROOT/cfg['origin_run']/'predictions.npz');src=np.load(ROOT/cfg['source_factorial_run']/'scores_and_predictions.npz');tgt=np.load(ROOT/cfg['target_profile_run']/'profiles_and_scores.npz')
    s=read(run/'summary.json');rows={r['key']:r for r in s['episodes']};tasks=read(run/'tasks.json');pairs=list(itertools.combinations(range(5),2));D=np.zeros((10,5))
    for i,(a,b) in enumerate(pairs):D[i,a]=1;D[i,b]=-1
    maximum=0.;pair_records=0
    for t in tasks:
        k=t['key'];heads=src[t['task_id']+'__T4'][:,25:] if t['source'] else tgt[t['task_id']+'__teacher_logits'][:,25:]
        np.testing.assert_array_equal(heads,z[k+'__heads']);j=orig[k+'__scores_joint'];np.testing.assert_array_equal(j,z[k+'__joint'])
        p=softmax(heads,axis=-1);arith=np.log(p.mean(0));geo=np.mean(heads,axis=0);edges=np.zeros((len(j),5,5));yl=[]
        for a,b in pairs:
            v=logit(np.mean(expit(heads[:,:,a]-heads[:,:,b]),axis=0));edges[:,a,b]=v;edges[:,b,a]=-v;yl.append(v)
        hodge=np.linalg.lstsq(D,np.array(yl),rcond=None)[0].T
        residual=np.array(yl).T-hodge@D.T
        np.testing.assert_allclose(residual@D,np.zeros((len(j),5)),rtol=0,atol=1e-12)
        expected=dict(arithmetic=arith,geometric=geo,pairwise_hodge=hodge)
        for name,v in expected.items():
            e=float(np.max(abs(v-z[k+'__'+name])));maximum=max(maximum,e);assert e<1e-12
        np.testing.assert_allclose(edges,z[k+'__edges'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(p.mean(0),orig[k+'__teacher_probability'],rtol=0,atol=1e-13)
        np.testing.assert_array_equal((direction(j)+direction(arith)).argmax(-1),orig[k+'__joint_teacher'])
        pair=np.argsort(-j,axis=-1,kind='stable')[:,:2];np.testing.assert_array_equal(pair,z[k+'__pair']);r=rows[k]
        y=np.repeat(np.arange(5),len(j)//5);jp=j.argmax(-1);correct={'joint':int((jp==y).sum())};fusion={}
        for name,v in expected.items():
            v=z[k+'__'+name];pr=v.argmax(-1);fr=(direction(j)+direction(v)).argmax(-1)
            correct[name]=sum(int(pi==yi) for pi,yi in zip(pr,y));correct['joint_'+name]=sum(int(pi==yi) for pi,yi in zip(fr,y))
            fusion[name]={'rescues':sum(int(ai!=yi and bi==yi) for ai,bi,yi in zip(jp,fr,y)),
                'breaks':sum(int(ai==yi and bi!=yi) for ai,bi,yi in zip(jp,fr,y)),'changes':sum(int(ai!=bi) for ai,bi in zip(jp,fr))}
        pc={f:0 for f in ['covered','reversals','covered_reversals','rescues','breaks','hodge_overturns_direct_equal']}
        gaps=[];covs=[]
        for qi,(a,b) in enumerate(pair):
            rr=expit(heads[:,qi,a]-heads[:,qi,b]);m=p[:,qi,a]+p[:,qi,b]
            eq=rr.mean();weighted=float((m@rr)/sum(m));cov=float(np.mean(m*rr)-np.mean(m)*np.mean(rr))
            for name,value in [('conditional',rr),('mass',m)]:np.testing.assert_allclose(z[k+'__pair_'+name][:,qi],value,rtol=0,atol=1e-13)
            for name,value in [('equal',eq),('weighted',weighted),('covariance',cov)]:np.testing.assert_allclose(z[k+'__pair_'+name][qi],value,rtol=0,atol=1e-13)
            np.testing.assert_allclose(weighted-eq,cov/m.mean(),rtol=0,atol=1e-13)
            other=[c for c in range(5) if c not in [a,b]];test=heads[:,qi,:].copy()
            test[:,other]+=((logsumexp(test[:,[a,b]],axis=-1)-logsumexp(test[:,other],axis=-1))[:,None])
            pp=softmax(test,axis=-1);np.testing.assert_array_equal(test[:,[a,b]],heads[:,qi,[a,b]].T if heads[:,qi,[a,b]].shape!=(5,2) else heads[:,qi,[a,b]])
            meanpp=pp.mean(0);neutral=meanpp[a]/(meanpp[a]+meanpp[b]);np.testing.assert_allclose(neutral,eq,rtol=0,atol=1e-13)
            np.testing.assert_allclose(z[k+'__pair_neutral'][qi],neutral,rtol=0,atol=1e-13)
            wp=a if z[k+'__pair_weighted'][qi]>=.5 else b;ep=a if z[k+'__pair_equal'][qi]>=.5 else b
            hp=a if z[k+'__pairwise_hodge'][qi,a]>=z[k+'__pairwise_hodge'][qi,b] else b
            covered=y[qi] in [a,b];changed=wp!=ep
            for name,v in [('covered',covered),('reversals',changed),('covered_reversals',covered and changed),('rescues',wp!=y[qi] and ep==y[qi]),('breaks',wp==y[qi] and ep!=y[qi]),('hodge_overturns_direct_equal',hp!=ep)]:pc[name]+=int(v)
            gaps.append(abs(weighted-eq));covs.append(abs(cov));pair_records+=1
        a,b=pair.T;wp=np.where(z[k+'__pair_weighted']>=.5,a,b);ep=np.where(z[k+'__pair_equal']>=.5,a,b)
        correct.update(pair_weighted=int((wp==y).sum()),pair_equal=int((ep==y).sum()))
        assert correct==r['correct'] and fusion==r['fusion']
        for name,value in pc.items():assert value==r['pair'][name]
        np.testing.assert_allclose(max(covs),r['pair']['covariance_max_abs'],atol=1e-13,rtol=0);np.testing.assert_allclose(np.mean(gaps),r['pair']['conditioned_gap_mean'],atol=1e-13,rtol=0)
    for name,g in s['aggregate'].items():
        rr=[r for r in rows.values() if (r['source'] if name=='source' else not r['source'] if name=='target_all' else r['dataset']==name)];assert g['n']==sum(r['nq'] for r in rr)
        assert g['correct']=={k:sum(r['correct'][k] for r in rr) for k in rr[0]['correct']}
        assert g['pair']=={k:sum(r['pair'][k] for r in rr) for k in g['pair']}
        for pool in g['fusion']:assert g['fusion'][pool]=={f:sum(r['fusion'][pool][f] for r in rr) for f in g['fusion'][pool]}
        clusters=[[r for r in rr if r['focal_class']==i] for i in range(16)] if name=='source' else [[r] for r in sorted(rr,key=lambda r:(r['dataset'],r['task_id']))]
        rng=np.random.default_rng(cfg['statistics']['seed']);B=cfg['statistics']['bootstrap_draws'];tail=.05/6
        draws=np.concatenate([rng.integers(i*20,(i+1)*20,(B,20)) for i in range(4)],axis=1) if name=='target_all' else rng.integers(0,len(clusters),(B,len(clusters)))
        for key,v in s['statistics'][name].items():
            alt,base=key.split('_minus_');raw=np.array([[sum(r['correct'][alt]-r['correct'][base] for r in c),sum(r['nq'] for r in c)] for c in clusters],float);bb=raw[draws].sum(1)
            np.testing.assert_allclose(v['mean_pp'],100*sum(raw[:,0])/sum(raw[:,1]),rtol=0,atol=1e-12)
            np.testing.assert_allclose(v['family_adjusted_descriptive_CI_pp'],np.quantile(100*bb[:,0]/bb[:,1],[tail,1-tail]),rtol=0,atol=1e-12)
    assert pair_records==6800 and len(tasks)==112
    audit=dict(status='passed',tasks=112,query_records=6800,graph_edge_records=68000,maximum_score_error=maximum,
        all_source_head_arrays_and_legacy_actions_exact=True,all_pair_counterfactuals_rebuilt=True,all_class_and_pair_scalar_counts_recomputed=True,all18statistical_contrasts_recomputed=True,
        source_hashes_checked=len(reg['source_hashes']),input_hashes_checked=len(reg['input_hashes']),GPU_seconds=0,new_fits=0,new_visual_forwards=0,
        CPU_audit_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv])
    audit.update(auditor_sha256=sha(__file__),audit_recovery_registration_sha256=sha(run/'audit_recovery_registration.json'))
    write(run/'audit.json',audit);signal.setitimer(signal.ITIMER_REAL,0);print(audit)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';main(ROOT/a.run)
