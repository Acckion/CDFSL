"""Independent support extraction, geometric identities and finite differences."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
from audit_balanced_predictive_objective import score,ce

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(x,y):
    if isinstance(x,dict):
        assert set(x)==set(y)
        for k in x:close(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):close(a,b)
    elif isinstance(x,(str,bool,int)) or x is None:assert x==y
    else:assert abs(x-y)<1e-10+1e-8*abs(x)


def point(x,a):
    # Independent class block construction, rather than repeat/reshape operator.
    result=x.copy()
    for c in range(5):
        ids=np.arange(c*5,c*5+5);center=x[ids].sum(0)/5
        result[ids]=center+(x[ids]-center)*a
    return result


def geometry(x):
    z=x/np.sqrt(np.square(x).sum(1))[:,None];within=0.;directional=[]
    means=np.stack([z[c*5:c*5+5].sum(0)/5 for c in range(5)])
    for c in range(5):
        block=z[c*5:c*5+5]
        within+=np.square(block[:,None,:]-block[None,:,:]).sum()/10
        for d in range(5):
            if c==d:continue
            gap=means[d]-means[c];dd=gap@gap
            # Explicit projected variance, independently of residual dot formula.
            projections=block@gap;directional.append(float(np.square(projections-projections.mean()).mean()/dd**2))
    total=np.square(z[:,None,:]-z[None,:,:]).sum()/50
    return dict(W=float(within/total),empirical_directional_CDNV=float(np.mean(directional)))


def metric(c,s):
    nc=float(np.sqrt(np.einsum('ij,ij->',c,c)));ns=float(np.sqrt(np.einsum('ij,ij->',s,s)))
    defined=nc>1e-12 and ns>1e-12
    return dict(cross_gradient_norm=nc,self_gradient_norm=ns,gradient_max_absolute_error=float(np.max(abs(c-s))),
                D=float(np.sqrt(np.square(c-s).sum())/(nc+ns)) if nc+ns>0 else None,
                cosine=float(np.clip(np.einsum('ij,ij->',c,s)/(nc*ns),-1,1)) if defined else None,
                A=float(np.sqrt(np.square(c/nc-s/ns).sum())/2) if defined else None,direction_defined=defined)


def losses(x):
    out=dict(cross_predictive=[],self_fitted=[])
    for j in range(5):
        held=np.arange(j,25,5);fit=np.setdiff1d(np.arange(25),held)
        y=score(x,fit,np.arange(25))
        out['cross_predictive'].append(ce(y[held],held//5));out['self_fitted'].append(ce(y[fit],fit//5))
    return {k:float(np.mean(v)) for k,v in out.items()}


def stat(values,tasks,datasets):
    arrays=[np.array([values[t['task_id']] for t in tasks if t['dataset']==d]) for d in datasets]
    draw=np.random.default_rng(83918).integers(20,size=(4000,4,20))
    samples=np.stack([arrays[i][draw[:,i]].mean(1) for i in range(4)]).mean(0)
    return dict(mean=float(np.mean(arrays)),CI95=np.percentile(samples,[2.5,97.5],method='linear').tolist(),
                by_dataset={d:float(arrays[i].mean()) for i,d in enumerate(datasets)})


def audit(run):
    begin=time.monotonic();m=read(run/'metadata.json');assert m['status']=='computed_pending_audit' and not m['failures']
    used=m['CPU_prepare_seconds']+m['CPU_compute_seconds']
    def stop(*_):raise TimeoutError('Cumulative CPU180s cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,180-used)
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    cfg=m['config'];tasks=read(run/'tasks.json');records=read(run/'records.json');toys=read(run/'toy.json')
    inputs=np.load(run/'support_features.npz');grads=np.load(run/'gradients.npz');scales=read(run/'scale_controls.json');expected=read(run/'summary.json')
    assert len(tasks)==80 and len(records)==640 and len(toys)==64 and len(scales)==160
    assert {d:[t['episode_id'] for t in tasks if t['dataset']==d] for d in cfg['datasets']}=={d:list(range(20)) for d in cfg['datasets']}
    lookup={(r['task_id'],r['state'],r['level']):r for r in records};finite=[];counter=0
    alphas=dict(collapse=0.,quarter=.25,half=.5,original=1.)
    for t in tasks:
        tid=t['task_id']
        with np.load(t['source_output']) as z:
            for state,key in [('frozen','frozen_F'),('adapted','adapted_F')]:
                source=z[key][:25].astype(np.float64);source/=np.linalg.norm(source,axis=1,keepdims=True)
                np.testing.assert_array_equal(source,inputs[tid+'__'+state])
        for state in ['frozen','adapted']:
            x=inputs[tid+'__'+state]
            for level,alpha in alphas.items():
                row=lookup[(tid,state,level)];f=point(x,alpha);prefix=tid+'__'+state+'__'+level
                c,s=grads[prefix+'__cross'],grads[prefix+'__self'];assert c.shape==s.shape==(25,512) and np.isfinite(c).all() and np.isfinite(s).all()
                close(metric(c,s),{k:row[k] for k in metric(c,s)})
                close(geometry(f),{k:row[k] for k in ['W','empirical_directional_CDNV']})
                assert abs(row['loss_difference']-(row['cross_predictive']-row['self_fitted']))<1e-14
                if level!='collapse':assert row['direction_defined']
                if t['episode_id']==0 and level in ['half','original']:
                    actual=losses(f);close(actual,{k:row[k] for k in actual})
                    for name,g in [('cross_predictive',c),('self_fitted',s)]:
                        direction=np.random.default_rng(83919+counter).standard_normal(f.shape);direction/=np.linalg.norm(direction)
                        pp=losses(f+direction*1e-4)[name];mm=losses(f-direction*1e-4)[name]
                        fd=(pp-mm)/2e-4;analytic=float(np.sum(g*direction));err=abs(fd-analytic)
                        assert err<=1e-8 or err/max(abs(fd),abs(analytic),1e-30)<=1e-5
                        finite.append(dict(task_id=tid,state=state,level=level,objective=name,absolute_error=err));counter+=1
            scale=next(s for s in scales if s['task_id']==tid and s['state']==state)
            scaling_errors=[]
            for kind in ['cross','self']:
                original=grads[tid+'__'+state+'__original__'+kind]
                scaled=grads[tid+'__'+state+'__scale_control__'+kind]
                scaling_errors.append(float(np.linalg.norm(scaled*.25-original)/np.linalg.norm(original)))
            assert abs(max(scaling_errors)-scale['gradient_scaling_relative_error'])<1e-12
    assert counter==32
    # Independent arbitrary-center toy reconstruction and scalar endpoint check.
    for seed in range(83900,83916):
        rng=np.random.default_rng(seed);centers=rng.standard_normal((5,16))+.3;noise=rng.standard_normal((5,5,16));noise-=noise.mean(1,keepdims=True)
        x=(centers[:,None,:]+noise).reshape(25,16)
        for level,alpha in alphas.items():
            row=next(r for r in toys if r['seed']==seed and r['level']==level)
            real=losses(point(x,alpha));close(real,{k:row[k] for k in real})
            prefix='toy_'+str(seed)+'__'+level
            measured=metric(grads[prefix+'__cross'],grads[prefix+'__self'])
            close(measured,{k:row[k] for k in measured})
    assert max(s['gradient_scaling_relative_error'] for s in scales)<=1e-10
    assert max(s['maximum_loss_difference'] for s in scales)<=1e-12
    primary={}
    for name in ['W','D','A']:
        a={t['task_id']:lookup[(t['task_id'],'frozen','original')][name] for t in tasks}
        b={t['task_id']:lookup[(t['task_id'],'adapted','original')][name] for t in tasks}
        primary[name]=dict(frozen=stat(a,tasks,cfg['datasets']),adapted=stat(b,tasks,cfg['datasets']),
                           reduction=stat({k:a[k]-b[k] for k in a},tasks,cfg['datasets']),tasks_adapted_at_most_half=sum(b[k]<=a[k]/2+1e-12 for k in a))
    close(primary,expected['primary'])
    collapsed=[r for r in records+toys if r['level']=='collapse'];maxloss=max(abs(r['loss_difference']) for r in collapsed);maxgrad=max(r['gradient_max_absolute_error'] for r in collapsed)
    quarter=sum(lookup[(t['task_id'],'adapted','quarter')]['A']<=lookup[(t['task_id'],'adapted','original')]['A']/2+1e-12 for t in tasks)
    gates=dict(collapsed_loss_identity=maxloss<=1e-12,collapsed_gradient_identity=maxgrad<=1e-10,
               scale_control=max(s['gradient_scaling_relative_error'] for s in scales)<=1e-10,
               W_mean_halved=primary['W']['adapted']['mean']<=primary['W']['frozen']['mean']/2,
               W_sixty_tasks=primary['W']['tasks_adapted_at_most_half']>=60,W_reduction_CI=primary['W']['reduction']['CI95'][0]>0,
               native_quarter_direction_sixty_tasks=quarter>=60)
    for name,minimum in [('D',.05),('A',.025)]:
        p=primary[name];gates[name+'_mean_reduction']=p['reduction']['mean']>=minimum-1e-12;gates[name+'_sixty_tasks']=p['tasks_adapted_at_most_half']>=60
        gates[name+'_reduction_CI']=p['reduction']['CI95'][0]>0;gates[name+'_three_domains']=sum(v>1e-12 for v in p['reduction']['by_dataset'].values())>=3
    assert gates==expected['gates'] and all(gates.values())==expected['real_contraction_explanation_prerequisite_passed']
    assert expected['collapsed_cases']==len(collapsed) and expected['native_quarter_direction_count']==quarter
    assert not expected['query_information_used'] and not expected['classification_gain_measured'] and not expected['prior_failed_method_reopened']
    elapsed=time.monotonic()-begin;assert used+elapsed<=180
    report=dict(status='passed',tasks=80,support_rows_per_task=25,states_per_task=2,real_contraction_gradient_cases=640,real_scale_control_cases=160,arbitrary_center_toy_cases=64,
                independent_finite_difference_checks=32,maximum_FD_absolute_error=max(r['absolute_error'] for r in finite),
                support_sources_and_all_metrics_replayed=True,CPU_audit_seconds=elapsed,CPU_total_seconds=used+elapsed,
                GPU_seconds=0,new_neural_fits=0,query_information_used=False,command=[sys.executable,*sys.argv])
    write(run/'audit.json',report);write(run/'finite_difference_checks.json',finite);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);audit(p.parse_args().run.resolve())
