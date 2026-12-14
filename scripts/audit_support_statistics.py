"""Independent spectral discriminants, distance ISO, SVD ridge and paired event audit."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def unit(x):
    x=np.asarray(x,float);return x/np.maximum(np.sqrt(np.sum(x*x,axis=-1,keepdims=True)),1e-12)

def independent_readout(raw,train,y,positions,ti,bi,cfg):
    x=unit(raw);tr=x[train];mu=np.array([tr[y==c].mean(0) for c in range(5)]);r=np.array([v-mu[c] for v,c in zip(tr,y)]);t=float(np.einsum('nd,nd->',r,r)/(len(tr)-1));prior=np.array([np.sum(y==c)/len(y) for c in range(5)]);lp=np.log(prior);q=x[positions];delta=q[:,None]-mu[None];distance=np.sum(delta*delta,axis=-1);d=x.shape[1]
    scores={'ISO':-.5*(d/t)*distance+lp if t>0 else np.tile(lp,(len(q),1)),'MEAN_COS':q@unit(mu).T};med=[]
    for c in range(5):
        idx=np.asarray(train)[y==c];s=[float(np.dot(x[j],unit(mu[c]))) for j in idx];med.append(idx[int(np.argmax(s))])
    scores['MEDOID_COS']=q@x[med].T
    ev,u=np.linalg.eigh(r@r.T)
    for seed in [None]+cfg['random_seeds']:
        if seed is None:rr=r;key='FULL'
        else:
            rng=np.random.default_rng(np.random.SeedSequence([seed,ti,bi]));perm=rng.permutation(d);sign=rng.choice([-1.,1.],d);rr=r[:,perm]*sign;key=f'ROTATED_{seed}';np.testing.assert_allclose(rr@rr.T,r@r.T,atol=1e-12,rtol=1e-12)
        if t==0:scores[key]=np.tile(lp,(len(q),1));continue
        # Independent spectral inverse in sample space, followed by explicit quadratic expansion.
        project=u@((u.T@(rr@mu.T))/(ev+t)[:,None]);pmu=(d/t)*(mu.T-rr.T@project);bias=-.5*np.einsum('cd,dc->c',mu,pmu)+lp;scores[key]=q@pmu+bias
    centered=x-x[train].mean(0);centered/=np.sqrt(np.mean(np.sum(centered[train]**2,axis=1)));u0,ss,vt=np.linalg.svd(centered[train],full_matrices=False);target=np.eye(5)[y];ym=target.mean(0);w=(vt.T*(ss/(ss*ss+1)))@u0.T@(target-ym);scores['RIDGE']=centered[positions]@w+ym
    return {k:v.argmax(1).tolist() for k,v in scores.items()}

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];s=read(run/'summary.json');assert m['status']=='completed_pending_audit' and m['stages']['diagnostic']['status']=='completed'
    def timeout(*_):raise TimeoutError('Fixed120second independent CPU audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_independent_audit_max_seconds'])
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'];source=ROOT/cfg['source_run'];cache=ROOT/cfg['visual_cache_run']
        for name,h in m['source_run_hashes'].items():assert sha(source/name)==h
        for name,h in m['visual_cache_hashes'].items():assert sha(cache/name)==h
        assert read(source/'audit.json')['status']==read(cache/'audit.json')['status']=='passed';tasks=read(run/'tasks.json');assert tasks==read(source/'tasks.json')==read(cache/'tasks.json');labels=np.repeat(np.arange(5),5);truth=np.repeat(np.arange(5),15);allcounts=[];previous=read(source/'summary.json')
        for ti,(task,expected) in enumerate(zip(tasks,s['episodes'])):
            tid=task['task_id'];assert tid==expected['task_id'];assert sha(cache/(tid+'_visual.npz'))==m['visual_hashes'][tid] and sha(task['cached']['output'])==m['baseline_feature_hashes'][tid]
            with np.load(cache/(tid+'_visual.npz')) as z:v=z['V'].copy()
            with np.load(task['cached']['output']) as z:f=z['frozen_F'].copy();j=z['adapted_F'].copy();native=z['native_logits'][25:].argmax(1).tolist()
            pv=m['source_provenance'][task['dataset']];data=ROOT/'datasets'/pv['disk'];assert sha(data/'novel.json')==pv['index_sha256'] and sha(data/'episodes_5shot_seed0.json')==pv['manifest_sha256']
            sp={};qp={'native':native}
            for bi,(bank,features) in enumerate([('V',v),('F0',f),('J',j)]):
                if bank!='J':
                    for i in range(25):
                        train=np.array([k for k in range(25) if k!=i]);pred=independent_readout(features,train,labels[train],[i],ti,bi,cfg)
                        for key,prediction in pred.items():sp.setdefault(bank+'_'+key,[]).append(prediction[0])
                pred=independent_readout(features,np.arange(25),labels,np.arange(25,100),ti,bi,cfg)
                for key,prediction in pred.items():qp[bank+'_'+key]=prediction
                if bank!='J':
                    key='DC_V_GDA' if bank=='V' else 'F0_GDA';pe=next(e for e in previous['support_screen']['episodes'] if e['task_id']==tid);qe=next(e for e in previous['query_screen']['episodes'] if e['task_id']==tid);assert sp[bank+'_FULL']==pe['predictions'][key] and qp[bank+'_FULL']==qe['predictions'][key]
            assert not any(k.startswith('J_') for k in sp);assert sp==expected['support_predictions'] and qp==expected['query_predictions']
            sc={k:int(sum(np.array(pred)==labels)) for k,pred in sp.items()};qc={k:int(sum(np.array(pred)==truth)) for k,pred in qp.items()}
            for bank in ['V','F0','J']:
                if bank!='J':sc[bank+'_ROTATED_mean']=sum(sc[f'{bank}_ROTATED_{seed}'] for seed in cfg['random_seeds'])/5
                qc[bank+'_ROTATED_mean']=sum(qc[f'{bank}_ROTATED_{seed}'] for seed in cfg['random_seeds'])/5
            assert sc==expected['support_correct'] and qc==expected['query_correct'];allcounts.append(dict(dataset=task['dataset'],support=sc,query=qc))
        # Integer-scaled paired bootstrap, independent of runner summary helpers.
        rng=np.random.default_rng(83466);draws=rng.integers(0,2,(4000,4,2));ds=cfg['datasets']
        def check(obj,split,left,right=None):
            denominator=25 if split=='support' else 75;a=np.array([[round(5*(e[split][left]-(e[split][right] if right else 0))) for e in allcounts if e['dataset']==domain] for domain in ds],int);boot=np.stack([a[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/(5*denominator)
            assert abs(obj['mean_pp']-a.mean()*100/(5*denominator))<1e-12;np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0);assert obj['by_dataset_pp']=={domain:float(a[i].mean()*100/(5*denominator)) for i,domain in enumerate(ds)}
        for key,obj in s['support_accuracy'].items():check(obj,'support',key)
        for key,obj in s['query_accuracy'].items():check(obj,'query',key)
        for split in ['support','query']:
            for key,obj in s[split+'_deltas'].items():bank,ref=key.split('_FULL_minus_');check(obj,split,bank+'_FULL',ref if ref=='native' else bank+'_'+ref)
        og=cfg['continue_conditions']['orientation_evidence'];ot={}
        for ref in ['ISO','ROTATED_mean']:
            key='V_FULL_minus_'+ref;ot['support_gain_'+ref]=s['support_deltas'][key]['mean_pp']>=og['support_gain_over_ISO_and_ROTATED_mean_min_pp'];ot['query_gain_'+ref]=s['query_deltas'][key]['mean_pp']>=og['query_gain_over_ISO_and_ROTATED_mean_min_pp'];ot['CI_'+ref]=s['query_deltas'][key]['CI95_pp'][0]>0
        ot['positive_domains']=sum(v>0 for v in s['query_deltas']['V_FULL_minus_ISO']['by_dataset_pp'].values())>=og['positive_domains_vs_ISO_min'];jg=cfg['continue_conditions']['joint_relevance'];jt={}
        for ref in ['native','RIDGE']:
            obj=s['query_deltas']['J_FULL_minus_'+ref];jt['gain_'+ref]=obj['mean_pp']>=jg['FULL_gain_over_native_and_RIDGE_min_pp'];jt['CI_'+ref]=obj['CI95_pp'][0]>0
        vals=list(s['query_deltas']['J_FULL_minus_native']['by_dataset_pp'].values());jt['positive_domains']=sum(v>0 for v in vals)>=jg['positive_domains_vs_native_min'];jt['worst_domain']=min(vals)>=jg['worst_domain_vs_native_min_pp'];assert ot==s['orientation_gates'] and jt==s['joint_gates'];assert all(ot.values())==s['orientation_passed'] and all(jt.values())==s['joint_passed'] and (all(ot.values()) and all(jt.values()))==s['route_passed']
        assert m['CPU_prepare_seconds']<=60 and m['stages']['diagnostic']['elapsed_seconds']<=120 and read(run/'smoke.json')['status']=='passed';result=dict(status='passed',CPU_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),independent_spectral_GDA_direct_ISO_and_primal_SVD_predictions_exact=True,all_random_orientation_Gram_invariants_verified=True,all_paired_CIs_and_gates_verified=True,joint_support_LOO_prohibited_and_absent=True,source_V_F0_FULL_prediction_parity=True,GPU_seconds=0,baseline_preserved=True)
        write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m);s.update(status='completed_audited',audit=result,source_hashes=m['source_hashes'],git_commit=m['git_commit'],data_registry_sha256=m['data_registry_sha256'],model_manifest_sha256=m['model_manifest_sha256']);write(run/'summary.json',s)
        curated=copy.deepcopy(s)
        for e in curated['episodes']:e.pop('support_predictions');e.pop('query_predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/support_statistics_20261019.json',curated);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();audit(a.run.resolve())
