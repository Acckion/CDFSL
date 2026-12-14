"""Separate reference-head pooling from candidate conditioning using fixed caches."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from teacher_reference_span import unit_logit,probability,hwm

CONFIG=ROOT/'experiments/configs/teacher_pooling_order.json'
POOLS=['arithmetic','geometric','pairwise_hodge']


def pooling(logits):
    p=probability(logits);arith=np.log(p.mean(0));geo=logits.mean(0)
    difference=logits[:,:,:,None]-logits[:,:,None,:]
    r=1/(1+np.exp(-difference));mean=r.mean(0)
    edges=np.log(mean)-np.log1p(-mean)
    projected=edges.mean(-1)
    return dict(arithmetic=arith,geometric=geo,pairwise_hodge=projected),edges


def pair_quantities(logits,pair):
    p=probability(logits);qi=np.arange(logits.shape[1]);a,b=pair.T
    pa=p[:,qi,a];pb=p[:,qi,b];mass=pa+pb;r=pa/mass
    weighted=(mass*r).sum(0)/mass.sum(0);equal=r.mean(0)
    cov=(mass*r).mean(0)-mass.mean(0)*equal
    adjusted=logits.copy()
    for i,(aa,bb) in enumerate(pair):
        other=[c for c in range(5) if c not in [aa,bb]]
        ab=np.logaddexp(logits[:,i,aa],logits[:,i,bb]);v=logits[:,i,other]
        vmax=v.max(-1);lse=vmax+np.log(np.exp(v-vmax[:,None]).sum(-1))
        adjusted[:,i,other]=v+(ab-lse)[:,None]
    ap=probability(adjusted).mean(0)
    neutral=ap[qi,a]/(ap[qi,a]+ap[qi,b])
    np.testing.assert_array_equal(adjusted[:,qi,a],logits[:,qi,a]);np.testing.assert_array_equal(adjusted[:,qi,b],logits[:,qi,b])
    return dict(mass=mass,conditional=r,weighted=weighted,equal=equal,covariance=cov,neutral=neutral)


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    paths={k:ROOT/cfg[k] for k in ['origin_run','source_native_run','source_factorial_run','target_feature_run','target_profile_run']}
    for p in paths.values():assert read(p/'audit.json')['status']=='passed'
    source_tasks=read(paths['source_native_run']/'tasks.json');target_tasks=read(paths['target_feature_run']/'tasks.json')
    inputs=[p/'audit.json' for p in paths.values()]+[paths['origin_run']/'predictions.npz',paths['origin_run']/'summary.json',paths['source_native_run']/'tasks.json',
        paths['source_factorial_run']/'scores_and_predictions.npz',paths['source_factorial_run']/'registration.json',paths['target_feature_run']/'tasks.json',
        paths['target_profile_run']/'profiles_and_scores.npz',paths['target_profile_run']/'registration.json']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_pooling_order');run.mkdir();(run/'source').mkdir()
    sources=[Path(__file__),ROOT/'scripts/audit_teacher_pooling_order.py',CONFIG,ROOT/cfg['literature'],ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/teacher_reference_span.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    write(run/'registration.json',dict(status='registered_before_pooling_controls',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,input_hashes={str(p):sha(p) for p in inputs},
        source_hashes={str(p):sha(p) for p in sources},command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},old_development=True,no_query_label_fitting=True))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    toy=np.random.default_rng(cfg['statistics']['seed']).normal(size=(5,20,5));pair=np.tile([0,1],(20,1));v=pair_quantities(toy,pair)
    np.testing.assert_allclose(v['weighted']-v['equal'],v['covariance']/v['mass'].mean(0),rtol=0,atol=1e-14)
    np.testing.assert_allclose(v['neutral'],v['equal'],rtol=0,atol=1e-14)
    duplicate=np.repeat(toy[:1],5,axis=0);scores,edges=pooling(duplicate)
    for name in POOLS:np.testing.assert_allclose(unit_logit(scores[name]),unit_logit(toy[0]),rtol=0,atol=1e-13)
    with np.load(paths['origin_run']/'predictions.npz') as z:old={k:z[k] for k in z.files}
    src=np.load(paths['source_factorial_run']/'scores_and_predictions.npz');tgt=np.load(paths['target_profile_run']/'profiles_and_scores.npz')
    bank={};tasks=[];maximum=0.
    for source,records in [(True,source_tasks),(False,target_tasks)]:
        for t in records:
            tid=t['task_id'];k=('source__' if source else 'target__')+tid
            heads=src[tid+'__T4'][:,25:] if source else tgt[tid+'__teacher_logits'][:,25:]
            j=old[k+'__scores_joint'];pair=np.argsort(-j,axis=-1,kind='stable')[:,:2]
            scores,edges=pooling(heads);v=pair_quantities(heads,pair)
            error=float(np.max(abs(v['weighted']-v['equal']-v['covariance']/v['mass'].mean(0))));maximum=max(maximum,error)
            np.testing.assert_allclose(v['neutral'],v['equal'],rtol=0,atol=1e-13)
            np.testing.assert_allclose(probability(scores['arithmetic']),old[k+'__teacher_probability'],rtol=0,atol=1e-13)
            np.testing.assert_array_equal((unit_logit(j)+unit_logit(scores['arithmetic'])).argmax(-1),old[k+'__joint_teacher'])
            bank[k+'__heads']=heads;bank[k+'__joint']=j;bank[k+'__pair']=pair;bank[k+'__edges']=edges
            for name,score in scores.items():bank[k+'__'+name]=score
            for name,value in v.items():bank[k+'__pair_'+name]=value
            tasks.append(dict(key=k,task_id=tid,source=source,dataset='miniImageNet validation' if source else t['dataset'],
                focal_class=t['focal_class'] if source else None,nq=len(j)))
    np.savez_compressed(run/'scores.npz',**bank);write(run/'tasks.json',tasks)
    write(run/'smoke.json',dict(status='passed',duplicate_head_direction_invariance=True,all112arithmetic_actions_exact=True,
        pair_counterfactual_AB_logits_unchanged=True,neutralized_equals_equal_binary=True,max_covariance_identity_error=maximum,GPU_seconds=0))
    write(run/'predictions_frozen_before_outcomes.json',dict(UTC=datetime.now(timezone.utc).isoformat(),scores_sha256=sha(run/'scores.npz'),tasks_sha256=sha(run/'tasks.json'),
        CPU_prepare_seconds=time.monotonic()-begin,peak_host_RSS_bytes=hwm(),new_fits=0,new_visual_forwards=0,GPU_seconds=0))
    assert hwm()<cfg['budget']['host_memory_MiB']*1024**2;signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)))


def task_result(t,z):
    k=t['key'];y=np.repeat(np.arange(5),t['nq']//5);j=z[k+'__joint'];jp=j.argmax(-1);pair=z[k+'__pair'];a,b=pair.T
    out=dict(**t,correct={'joint':int((jp==y).sum())},fusion={},pair={})
    for name in POOLS:
        score=z[k+'__'+name];p=score.argmax(-1);f=(unit_logit(j)+unit_logit(score)).argmax(-1)
        out['correct'][name]=int((p==y).sum());out['correct']['joint_'+name]=int((f==y).sum())
        out['fusion'][name]=dict(rescues=int(((jp!=y)&(f==y)).sum()),breaks=int(((jp==y)&(f!=y)).sum()),changes=int((jp!=f).sum()))
    weighted=z[k+'__pair_weighted'];equal=z[k+'__pair_equal'];wp=np.where(weighted>=.5,a,b);ep=np.where(equal>=.5,a,b);within=(y==a)|(y==b);changed=wp!=ep
    hs=z[k+'__pairwise_hodge'];hp=np.where(hs[np.arange(t['nq']),a]>=hs[np.arange(t['nq']),b],a,b)
    out['correct'].update(pair_weighted=int((wp==y).sum()),pair_equal=int((ep==y).sum()))
    out['pair']=dict(covered=int(within.sum()),reversals=int(changed.sum()),covered_reversals=int((within&changed).sum()),rescues=int(((wp!=y)&(ep==y)).sum()),
        breaks=int(((wp==y)&(ep!=y)).sum()),hodge_overturns_direct_equal=int((hp!=ep).sum()),
        covariance_max_abs=float(np.max(abs(z[k+'__pair_covariance']))),conditioned_gap_mean=float(np.mean(abs(weighted-equal))))
    return out


def analyze(run):
    begin=time.monotonic();cfg=read(run/'registration.json')['config'];timer(cfg['budget']['CPU_analysis_seconds']);m=read(run/'predictions_frozen_before_outcomes.json')
    assert sha(run/'scores.npz')==m['scores_sha256'] and sha(run/'tasks.json')==m['tasks_sha256']
    with np.load(run/'scores.npz') as z:rows=[task_result(t,z) for t in read(run/'tasks.json')]
    aggregate={};stats={};tail=cfg['statistics']['two_sided_family_alpha']/(2*cfg['statistics']['family_comparisons'])
    for name in ['source',*cfg['datasets'],'target_all']:
        rr=[r for r in rows if (r['source'] if name=='source' else not r['source'] if name=='target_all' else r['dataset']==name)];n=sum(r['nq'] for r in rr)
        aggregate[name]=dict(tasks=len(rr),n=n,correct={k:sum(r['correct'][k] for r in rr) for k in rr[0]['correct']},
            fusion={p:{f:sum(r['fusion'][p][f] for r in rr) for f in ['rescues','breaks','changes']} for p in POOLS},
            pair={f:sum(r['pair'][f] for r in rr) for f in ['covered','reversals','covered_reversals','rescues','breaks','hodge_overturns_direct_equal']})
        clusters=[[r for r in rr if r['focal_class']==i] for i in range(16)] if name=='source' else [[r] for r in sorted(rr,key=lambda r:(r['dataset'],r['task_id']))]
        rng=np.random.default_rng(cfg['statistics']['seed']);B=cfg['statistics']['bootstrap_draws']
        draws=np.concatenate([rng.integers(i*20,(i+1)*20,(B,20)) for i in range(4)],1) if name=='target_all' else rng.integers(0,len(clusters),(B,len(clusters)))
        stat={}
        for alt,base in [('joint_geometric','joint_arithmetic'),('joint_pairwise_hodge','joint_arithmetic'),('pair_equal','pair_weighted')]:
            raw=np.array([[sum(r['correct'][alt]-r['correct'][base] for r in c),sum(r['nq'] for r in c)] for c in clusters],float);boot=raw[draws].sum(1)
            stat[alt+'_minus_'+base]=dict(mean_pp=float(raw[:,0].sum()*100/raw[:,1].sum()),family_adjusted_descriptive_CI_pp=np.quantile(boot[:,0]*100/boot[:,1],[tail,1-tail]).tolist())
        stats[name]=stat
    result=dict(status='completed_pending_independent_audit',aggregate=aggregate,statistics=stats,episodes=rows,old_development=True,
        GPU_seconds=0,new_fits=0,new_visual_forwards=0,new_method_claim=False,goal_complete=False,CPU_analysis_seconds=time.monotonic()-begin,command=[sys.executable,*sys.argv])
    write(run/'summary.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    print({name:dict(correct=g['correct'],pair=g['pair']) for name,g in aggregate.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','analyze']);p.add_argument('--run');a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if a.stage=='prepare':prepare()
    else:analyze(ROOT/a.run)
