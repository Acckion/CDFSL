"""Independent QR/primal replay of the ridge-family diagnostic."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path('/home2/fbohan/CDFSL')
NAMES=['native','fusion','point_reject','challenger_reject','ellipse_reject','margin_matched','normalized_margin_matched','head_min_margin_matched']
STATES=['unchanged','invalid_anchor','point_witness','new_valid_witness','ellipse_order_certified','unresolved_constraints']
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(x):
    x=np.asarray(x,np.float64)
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def centered(x):return norm(x-x.mean(-1,keepdims=True))
def prob(x):
    e=np.exp(x-x.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)
def close(a,b):np.testing.assert_allclose(a,b,atol=2e-8,rtol=0,equal_nan=True)

def qrmodel(x):
    mu=x[:25].mean(0);s=np.sqrt(np.sum((x[:25]-mu)**2)/25)
    q,_=np.linalg.qr((x[:24]-x[24]).T,mode='reduced')
    f=np.column_stack([(x-mu)@q/s,np.ones(len(x))])
    g=f[:25].T@f[:25]+np.diag(np.r_[np.full(24,.8),0.])
    y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    w=np.linalg.solve(g,f[:25].T@y)
    return dict(mu=mu,scale=s,q=q,f=f,g=g,w=w)

def refprofile(c,ref):
    mu=ref.mean(0);s=np.sqrt(np.sum((ref-mu)**2)/25)
    u,sv,vh=np.linalg.svd((ref-mu)/s,full_matrices=False)
    raw=(vh.T*(sv/(sv*sv+.8)))@u.T@(np.eye(5)[np.repeat(np.arange(5),5)]-.2)/s
    w=np.vstack([c['scale']*c['q'].T@raw,(c['mu']-mu)@raw]);d=w-c['w']
    pred=(c['f'][:25]@w).argmax(1)
    return float(np.sum(d*(c['g']@d))),int((pred==np.repeat(np.arange(5),5)).sum())

def replay(c,rows,native,heads,budget):
    f=c['f'][rows];n=len(f);y=np.repeat(np.arange(5),5);sup=c['f'][:25]@c['w']
    fit=all(sup[i,y[i]]-max(sup[i,k] for k in range(5) if k!=y[i])>1e-10 for i in range(25))
    a=native.argmax(1);b=(centered(native)+centered(np.log(prob(heads).mean(0)))).argmax(1)
    state=[];margins=[];leverages=[];costs=[];wcosts=[];witnesses=0
    for j in range(n):
        m=float(f[j]@(c['w'][:,b[j]]-c['w'][:,a[j]]));v=np.linalg.solve(c['g'],f[j]);l=float(f[j]@v)
        cost=max(m,0)**2/(2*l);wc=(max(m,0)+1e-8)**2/(2*l)
        margins.append(m);leverages.append(l);costs.append(cost);wcosts.append(wc)
        if a[j]==b[j]:state.append(0);continue
        if not fit:state.append(1);continue
        if m<=-1e-8:state.append(2);continue
        if cost>budget:state.append(4);continue
        if wc>budget:state.append(5);continue
        d=np.zeros_like(c['w']);d[:,a[j]]=(m+1e-8)*v/(2*l);d[:,b[j]]=-d[:,a[j]]
        close(np.sum(d*(c['g']@d)),wc)
        w=c['w']+d;ws=c['f'][:25]@w
        close(f[j]@(w[:,b[j]]-w[:,a[j]]),-1e-8)
        ok=all(ws[i,y[i]]-max(ws[i,k] for k in range(5) if k!=y[i])>1e-10 for i in range(25))
        state.append(3 if ok else 5);witnesses+=int(ok)
    state=np.array(state);m=np.array(margins);l=np.array(leverages);cost=np.array(costs);wc=np.array(wcosts)
    change=a!=b;reject=np.isin(state,[2,3]);point=change&(m<=-1e-8);ellipse=change&((m<=-1e-8)|(cost<=budget))
    pred=[a,b,np.where(point,a,b),np.where(reject,a,b),np.where(ellipse,a,b)]
    hm=np.min(heads[:,np.arange(n),b]-heads[:,np.arange(n),a],axis=0)
    for score in [m,m/np.sqrt(2*l),hm]:
        mask=np.zeros(n,dtype=bool);ids=np.flatnonzero(change);order=sorted(ids,key=lambda i:(score[i],i))
        mask[order[:int(reject.sum())]]=True;pred.append(np.where(mask,a,b))
    return np.stack(pred,axis=1),state,m,l,cost,wc,change&(hm>1e-10),fit,witnesses

def main(run):
    begin=time.monotonic();reg=read(run/'registration.json');cfg=reg['config']
    for group in ['input_hashes','source_hashes']:
        for p,h in reg[group].items():assert sha(p)==h,p
    marker=read(run/'predictions_frozen_before_outcomes.json')
    for n,k in [('predictions.npz','predictions_sha256'),('tasks.json','tasks_sha256'),('source_budget_frozen.json','budget_sha256'),('source_reference_profiles.json','source_profiles_sha256'),('target_contexts.npz','contexts_sha256')]:assert sha(run/n)==marker[k]
    sf=ROOT/cfg['source_feature_run'];st=ROOT/cfg['source_task_run'];ss=ROOT/cfg['source_score_run'];tf=ROOT/cfg['target_feature_run'];ts=ROOT/cfg['target_score_run']
    with np.load(sf/'source_qwen_features.npz') as z:features={k:norm(z[k]) for k in z.files}
    tasks={t['task_id']:t for t in read(st/'tasks.json')};profiles=read(run/'source_reference_profiles.json');models={};costs=[]
    for r in profiles:
        t=tasks[r['task_id']];x=features[t['split']+'_V'][t['uniform']['rows']];c=qrmodel(x)
        cost,n=refprofile(c,x[25:]);close(cost,r['excess']);assert n==r['projected_reference_A_correct']
        if t['split']=='train':costs.append(cost)
        else:models[r['task_id']]=c
    frozen=read(run/'source_budget_frozen.json');assert len(frozen['source_excesses'])==128
    cap=sorted(costs)[math.ceil(.95*(len(costs)+1))-1];close(cap,frozen['budget'])
    # Use frozen cap for thresholding; independently reconstructed value is equal numerically.
    cap=frozen['budget'];records=read(run/'tasks.json');summary=read(run/'summary.json');byid={r['key']:r for r in summary['episodes']}
    count=0;witnesses=0;checks=[]
    with np.load(run/'predictions.npz') as z,np.load(ss/'scores.npz') as sz,np.load(ts/'scores.npz') as tz:
        for t in records:
            k=t['key'];tid=t['task_id']
            if t['source']:
                c=models[tid];old=tid+'__uniform';native=sz[old+'__full'][25:];heads=sz[old+'__teacher'][:,25:];idx=np.arange(25,50)
            else:
                with np.load(tf/'features'/(tid+'.npz')) as xz:x=norm(xz['V'])
                c=qrmodel(x);native=tz[k+'__joint'];heads=tz[k+'__heads'];idx=np.arange(25,100)
            p,state,m,l,cost,wc,unanimous,fit,nw=replay(c,idx,native,heads,cap)
            np.testing.assert_array_equal(p,z[k+'__predictions']);np.testing.assert_array_equal(state,z[k+'__state'])
            np.testing.assert_array_equal(unanimous,z[k+'__unanimous']);assert fit==z[k+'__anchor_all_correct']
            for name,v in [('margin',m),('leverage',l),('flip_cost',cost),('witness_cost',wc)]:close(v,z[k+'__'+name])
            close(4*c['f'][idx]@c['w']+.8,z[k+'__full_A_logits'])
            count+=p.size;witnesses+=nw
            y=np.repeat(np.arange(5),t['n']//5);r=byid[k];base=p[:,0]==y;fusion=p[:,1]==y;change=p[:,0]!=p[:,1]
            helpful=~base&fusion;harmful=base&~fusion;both=change&~base&~fusion
            for j,name in enumerate(NAMES):
                mask=change&(p[:,j]==p[:,0]);corr=p[:,j]==y
                actual=dict(correct=int(corr.sum()),rejected=int(mask.sum()),rescues=int((~base&corr).sum()),breaks=int((base&~corr).sum()),avoided_harmful=int((harmful&mask).sum()),lost_helpful=int((helpful&mask).sum()))
                assert actual==r['policies'][name]
            rejected=r['policies']['challenger_reject']['rejected'];fraction=rejected/change.sum() if change.any() else 0
            close(r['policies']['random_expected']['correct'],fusion.sum()+fraction*(harmful.sum()-helpful.sum()))
            for j,name in enumerate(STATES):
                mask=state==j
                assert r['states'][name]==dict(n=int(mask.sum()),helpful=int((mask&helpful).sum()),harmful=int((mask&harmful).sum()),both_wrong=int((mask&both).sum()))
            assert r['unanimous']['new_witness_harmful']==int((unanimous&harmful&(state==3)).sum())
            checks.append(t['key'])
    # Independent-reference target inclusion,not method fitting.
    er=ROOT/cfg['extra_reference_run'];ea=ROOT/cfg['extra_assignment_run']
    with np.load(er/'complete_features.npz') as z:lookup=dict(zip(read(er/'inventory.json')['wanted_keys'],norm(z['V'])))
    extra={r['task_id']:r for r in read(run/'extra_reference_profiles.json')['profiles']}
    for t in read(ea/'tasks.json'):
        tid=t['task_id']
        with np.load(tf/'features'/(tid+'.npz')) as z:c=qrmodel(norm(z['V']))
        cost,n=refprofile(c,np.stack([lookup[k] for k in t['image_keys'][25:50]]));close(cost,extra[tid]['excess']);assert n==extra[tid]['projected_reference_A_correct']
    intervals=0
    for dataset in cfg['datasets']+['target_all']:
        rr=sorted([r for r in summary['episodes'] if not r['source'] and (dataset=='target_all' or r['dataset']==dataset)],key=lambda r:(cfg['datasets'].index(r['dataset']),r['task_id']))
        rng=np.random.default_rng(cfg['statistics']['seed']);B=cfg['statistics']['bootstrap_draws'];tail=cfg['statistics']['family_alpha']/6
        draws=np.concatenate([rng.integers(20*g,20*g+20,(B,20)) for g in range(4)],1) if dataset=='target_all' else rng.integers(0,20,(B,20))
        for label,name in [('challenger_minus_fusion','fusion'),('challenger_minus_margin_matched','margin_matched'),('challenger_minus_normalized_margin_matched','normalized_margin_matched')]:
            v=np.array([r['policies']['challenger_reject']['correct']-r['policies'][name]['correct'] for r in rr]);answer=summary['statistics'][dataset][label]
            close(answer['mean_pp'],v.sum()/len(v)*100/75);close(answer['family_adjusted_descriptive_CI_pp'],np.quantile(v[draws].mean(1)*100/75,[tail,1-tail]));intervals+=1
    report=dict(status='passed',source_reference_QR_replays=len(profiles),target_extra_reference_replays=len(extra),
        task_functions_replayed=len(checks),policy_predictions_replayed=count,all_concrete_new_witnesses_verified=witnesses,
        contrast_intervals_replayed=intervals,all_original_source_and_input_pins_unchanged=True,
        source_sha256=sha(__file__),summary_sha256=sha(run/'summary.json'),predictions_sha256=sha(run/'predictions.npz'),
        command=[sys.executable,*sys.argv],CPU_seconds=time.monotonic()-begin,GPU_seconds=0,goal_complete=False)
    (run/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    main(ROOT/args.run)
