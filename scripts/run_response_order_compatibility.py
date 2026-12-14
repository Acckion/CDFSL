"""Support-only compatibility of mixed endpoints and teacher evidence order."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/response_order_compatibility.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def prob(x):
    a=np.asarray(x,float);p=np.exp(a-a.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def contrast(p,pref,other):
    a=p[np.arange(len(p)),:,pref];b=p[np.arange(len(p)),:,other];v=a/(a+b);return v[:,1]-v[:,0]
def timer(t):
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered support-only CPU cap')));signal.setitimer(signal.ITIMER_REAL,t)


def toy():
    q0=np.array([[.98,.005,.005,.005,.005]]);qv=np.array([[[.09,.01,.30,.30,.30],[.76,.04,.07,.07,.06]]])
    y=np.eye(5)[[0]];m0=.5*y+.5*q0;mv=.5*y[:,None]+.5*qv
    t=contrast(qv,np.array([0]),np.array([1]))[0];m=contrast(mv,np.array([0]),np.array([1]))[0]
    assert abs(t-.05)<1e-14 and m<0 and np.all(mv.argmax(2)==0)
    extension=prob(np.log(m0)[:,None]+np.log(qv)-np.log(q0)[:,None])
    assert contrast(extension,np.array([0]),np.array([1]))[0]>0
    return dict(status='passed',teacher_low_minus_high=float(t),ideal_mixed_low_minus_high=float(m),both_mixed_argmax_preserve_original_label=True)


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';timer(cfg['budget']['CPU_seconds'])
    old=ROOT/cfg['parent'];finite=ROOT/cfg['finite'];tasks=read(old/'tasks.json');subset={t['task_id']:t for t in read(finite/'tasks.json')}
    for r in [old,finite]:
        m=read(r/'metadata.json');assert m['status']=='completed_audited' and read(r/'audit.json')['status']=='passed' and sha(r/'audit.json')==m['audit_sha256']
    oldin={x['task_id']:x for x in read(old/'inputs.json')};oldout={(x['task_id'],x['condition']):x for x in read(old/'baseline_outputs.json')+rows(old/'full_conditions.jsonl')}
    newout={(x['task_id'],x['condition']):x for x in rows(finite/'full_conditions.jsonl')};registry=[];pinned=[CONFIG,ROOT/cfg['literature'],ROOT/'docs/EXPERIMENT_RULES.md']
    for r in [old,finite]:pinned += [r/n for n in ['metadata.json','audit.json','tasks.json','inputs.json','full_conditions.jsonl']]
    pinned += [old/'baseline_outputs.json',old/'targets.npz']
    for t in tasks:
        tid=t['task_id'];i=oldin[tid];tp=old/i['teacher_path'];assert sha(tp)==i['teacher_sha256'];pinned.append(tp);outputs={}
        for c in ['native','RAW_full','response']:
            o=oldout[tid,c];p=old/o['output'];assert sha(p)==o['output_sha256'];pinned.append(p);outputs[c]=str(p)
        if tid in subset:
            assert t==subset[tid]
            for c in ['common_reference','probability_normmatched']:
                o=newout[tid,c];p=finite/o['output'];assert sha(p)==o['output_sha256'];pinned.append(p);outputs[c]=str(p)
        registry.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],in_finite16=tid in subset,teacher=str(tp),outputs=outputs))
    assert len(registry)==64 and sum(x['in_finite16'] for x in registry)==16
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_order_compatibility');run.mkdir()
    shutil.copyfile(__file__,run/'source.py');shutil.copyfile(CONFIG,run/'config.json');write(run/'inputs.json',registry);smoke=toy();write(run/'CPU_smoke.json',smoke)
    reg=dict(status='registered',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,source_sha256=sha(__file__),config_sha256=sha(CONFIG),inputs_sha256=sha(run/'inputs.json'),
         parent_hashes={str(p):sha(p) for p in dict.fromkeys(pinned)},CPU_prepare_seconds=time.monotonic()-begin,
         python=sys.version,numpy=np.__version__,environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
         command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write(run/'registration.json',reg);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(run=str(run.relative_to(ROOT)),toy=smoke)),flush=True)


def analyze(run):
    begin=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    timer(cfg['budget']['CPU_seconds']-reg['CPU_prepare_seconds'])
    assert sha(__file__)==sha(run/'source.py')==reg['source_sha256'] and sha(CONFIG)==sha(run/'config.json')==reg['config_sha256'] and sha(run/'inputs.json')==reg['inputs_sha256']
    for p,h in reg['parent_hashes'].items():assert sha(p)==h
    oldtargets=np.load(ROOT/cfg['parent']/'targets.npz');episodes=[];scalar_checks=0;extension_checks=0;max_formula_error=0.
    for item in read(run/'inputs.json'):
        tid=item['task_id'];ii=np.arange(25);labels=ii//5;y=np.eye(5)[labels]
        with np.load(item['teacher']) as t:
            original=t['original'][ii%5,ii];changed=t['changed'][ii%5,ii];pair=t['pair'][:25];direction=t['direction'][:25]
        q0=prob(original);qv=prob(changed);assert np.all(q0>0) and np.all(qv>0)
        np.testing.assert_array_equal(q0,oldtargets[tid+'__point_q'])
        pref=np.where(direction>0,pair[:,0],pair[:,1]);other=np.where(direction>0,pair[:,1],pair[:,0])
        assert np.all(pair[:,0]==labels)
        m0=.5*y+.5*q0;mv=.5*y[:,None]+.5*qv
        np.testing.assert_allclose(mv-m0[:,None],oldtargets[tid+'__response'],atol=1e-15,rtol=0)
        assert np.all(m0.argmax(1)==labels) and np.all(mv.argmax(2)==labels[:,None])
        tc=contrast(qv,pref,other);mc=contrast(mv,pref,other)
        ext=prob(np.log(m0)[:,None]+np.log(qv)-np.log(q0)[:,None]);ec=contrast(ext,pref,other)
        mass=qv[ii,:,pref]+qv[ii,:,other];r=qv[ii,:,pref]/mass;inpair=(labels==pref)|(labels==other)
        reconstructed=((labels==pref)[:,None]+mass*r)/(inpair[:,None]+mass)
        error=float(np.max(abs((reconstructed[:,1]-reconstructed[:,0])-mc)));max_formula_error=max(max_formula_error,error);assert error<1e-14
        fixedmass=mass.mean(1,keepdims=True);fixed=((labels==pref)[:,None]+fixedmass*r)/(inpair[:,None]+fixedmass);fc=fixed[:,1]-fixed[:,0]
        assert np.all(tc*ec>=-1e-14) and np.all(tc*fc>=-1e-14);extension_checks+=25
        for i in range(25):
            def sigmoid(v):return 1/(1+math.exp(-float(v)))
            v=sigmoid(changed[i,1,pref[i]]-changed[i,1,other[i]])-sigmoid(changed[i,0,pref[i]]-changed[i,0,other[i]])
            assert abs(v-tc[i])<1e-14;scalar_checks+=1
        strong=abs(tc)>=.005;correct=q0.argmax(1)==labels
        masks={'all_support':np.ones(25,bool),'teacher_original_correct':correct,'all_support_strong_gap':strong,'primary':correct&strong}
        nonzero=abs(tc)>1e-12;conflict=nonzero&(abs(mc)>1e-12)&(tc*mc<0)
        students={}
        for c,path in item['outputs'].items():
            with np.load(path) as z:
                logits=z['changed'][:25].astype(float);point=prob(z['original'][:25])
            probabilities=prob(logits);sc=contrast(probabilities,pref,other)
            for i in range(25):
                v=1/(1+math.exp(-float(logits[i,1,pref[i]]-logits[i,1,other[i]])))-1/(1+math.exp(-float(logits[i,0,pref[i]]-logits[i,0,other[i]])))
                assert abs(v-sc[i])<1e-14;scalar_checks+=1
            residual=(probabilities-point[:,None])-.5*(qv-q0[:,None])
            np.testing.assert_allclose(probabilities-mv,(point-m0)[:,None]+residual,atol=1e-15,rtol=0)
            students[c]=dict(contrast=sc.tolist(),endpoint_MSE=float(np.mean((probabilities-mv)**2)),groups={})
            for g,mask in masks.items():
                bad=nonzero&((tc*sc<=0)|(abs(sc)<=1e-12));aligned_mix=(mc*sc>0)&(abs(mc)>1e-12)&(abs(sc)>1e-12)
                students[c]['groups'][g]=dict(teacher_nonzero_n=int(np.sum(mask&nonzero)),teacher_order_disagreements=int(np.sum(mask&bad)),
                    ideal_conflicts=int(np.sum(mask&conflict)),actual_disagreements_in_ideal_conflicts=int(np.sum(mask&bad&conflict)),
                    mixed_aligned_in_ideal_conflicts=int(np.sum(mask&conflict&aligned_mix)))
        groups={g:dict(n=int(mask.sum()),conflicts=int(np.sum(mask&conflict)),teacher_gap_mass=float(abs(tc[mask]).sum()),
               conflict_gap_mass=float(abs(tc[mask&conflict]).sum()),mixed_ties=int(np.sum(mask&nonzero&(abs(mc)<=1e-12)))) for g,mask in masks.items()}
        episodes.append(dict(**{k:item[k] for k in ['task_id','dataset','episode_id','in_finite16']},teacher_contrast=tc.tolist(),mixed_contrast=mc.tolist(),extension_contrast=ec.tolist(),groups=groups,students=students))
    oldtargets.close();summary={}
    for cohort,n,conditions in [('replication64',16,['native','RAW_full','response']),('finite16',4,['native','RAW_full','response','common_reference','probability_normmatched'])]:
        ep=[e for e in episodes if cohort=='replication64' or e['in_finite16']];assert len(ep)==4*n
        draws=np.random.default_rng(84397).integers(n,size=(8000,4,n))
        matrix=lambda get:np.array([[get(e) for e in ep if e['dataset']==d] for d in cfg['datasets']])
        def stats(a,b):
            ds=[]
            for i in range(4):ds.append(float(a[i].sum()/b[i].sum()) if b[i].sum()>0 else None)
            den=np.stack([b[i,draws[:,i]].sum(1) for i in range(4)]);invalid=int(np.any(den<=0,axis=0).sum());ci=None
            if invalid==0:
                boot=np.stack([a[i,draws[:,i]].sum(1)/den[i] for i in range(4)]).mean(0)
                scalar=sum(sum(a[i,draws[:,i,j]] for j in range(n))/den[i] for i in range(4))/4
                np.testing.assert_allclose(boot,scalar,atol=1e-12,rtol=0);ci=np.quantile(boot,[.025,.975]).tolist()
            return dict(mean=float(np.mean(ds)) if all(v is not None for v in ds) else None,CI95=ci,by_dataset={d:ds[i] for i,d in enumerate(cfg['datasets'])},invalid_bootstrap_draws=invalid)
        out={}
        for g in ['all_support','teacher_original_correct','all_support_strong_gap','primary']:
            get=lambda k:matrix(lambda e:e['groups'][g][k]);count=get('n');conf=get('conflicts');mass=get('teacher_gap_mass');cmass=get('conflict_gap_mass')
            actual={}
            for c in conditions:
                sg=lambda k:matrix(lambda e:e['students'][c]['groups'][g][k])
                actual[c]=dict(teacher_order_disagreement=stats(sg('teacher_order_disagreements'),sg('teacher_nonzero_n')),
                   disagreement_share_in_ideal_conflicts=stats(sg('actual_disagreements_in_ideal_conflicts'),sg('teacher_order_disagreements')),
                   mixed_alignment_on_ideal_conflicts=stats(sg('mixed_aligned_in_ideal_conflicts'),sg('ideal_conflicts')))
            out[g]=dict(n=int(count.sum()),conflicts=int(conf.sum()),by_dataset_n={d:int(count[i].sum()) for i,d in enumerate(cfg['datasets'])},
                by_dataset_conflicts={d:int(conf[i].sum()) for i,d in enumerate(cfg['datasets'])},conflict_rate=stats(conf,count),weighted_conflict_mass=stats(cmass,mass),actual_students=actual)
        summary[cohort]=out
    for p,h in reg['parent_hashes'].items():assert sha(p)==h
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert peak<2*1024**3
    write(run/'episodes.json',episodes)
    out=dict(status='completed_arithmetic_audited',config=cfg,cohorts=summary,registration_sha256=sha(run/'registration.json'),episodes_sha256=sha(run/'episodes.json'),
        audit=dict(status='passed',teacher_support_comparisons=1600,scalar_pair_probability_checks=scalar_checks,known_extension_and_fixed_mass_checks=extension_checks,
            maximum_mixed_formula_error=max_formula_error,original_support_targets_reproduced=True,actual_endpoint_identity_verified=True,scalar_bootstrap_verified=True,
            scope='Support-only conditional-endpoint algebra;not neural attainability,actual changed-image truth,a novel operator or a classification intervention.'),
        resources=dict(CPU_prepare_seconds=reg['CPU_prepare_seconds'],CPU_analysis_seconds=time.monotonic()-begin,peak_host_RSS_bytes=peak,GPU_seconds=0,new_fits=0),command=[sys.executable,*sys.argv])
    write(run/'summary.json',out);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=out['status'],primary={c:v['primary'] for c,v in summary.items()},audit=out['audit'],resources=out['resources']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:analyze(a.run.resolve())
