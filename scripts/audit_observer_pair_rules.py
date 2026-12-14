"""Independent SVD folds, classwise pair accumulation and inference replay."""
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
Y=np.repeat(np.arange(5),5)
PAIRS=[(a,b) for a in range(5) for b in range(a+1,5)]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def direction(z):
    x=np.asarray(z,np.float64);x=x-x.mean(axis=1)[:,None]
    return x/np.sqrt(np.einsum('nc,nc->n',x,x))[:,None]
def predict(features,train):
    x=np.asarray(features,np.float64);x=x/np.sqrt(np.einsum('nd,nd->n',x,x))[:,None];x=x-x[train].mean(axis=0)
    x=x/np.sqrt(np.einsum('nd,nd->',x[train],x[train])/len(train));u,s,vt=np.linalg.svd(x[train],full_matrices=False)
    target=np.eye(5)[Y[train]]-.2;coef=(vt.T*(s/(s*s+1))[None,:])@u.T@target
    return x@coef+.2
def fits(d,v):
    full=[];held=[];counts=[]
    for x in [d,v]:
        oo=np.zeros((25,5))
        for f in range(5):
            test=np.arange(5)*5+f;train=np.array([i for i in range(25) if i not in test]);assert np.bincount(Y[train]).tolist()==[4]*5
            oo[test]=predict(x[:25],train)[test]
        held.append(oo);full.append(predict(x,np.arange(25)));cs=[]
        for a,b in PAIRS:
            mask=(Y==a)|(Y==b);p=np.asarray([a,b])[np.argmax(oo[mask][:,[a,b]],axis=1)];cs.append(int(sum(p==Y[mask])))
        counts.append(cs)
    counts=np.array(counts);weight=(np.sign(counts[0]-counts[1])+1)/2
    ec=np.array([sum(o.argmax(1)==Y) for o in held]);ew=float((np.sign(ec[0]-ec[1])+1)/2)
    return dict(D=full[0],V=full[1],OOF_D=held[0],OOF_V=held[1],audit_counts=counts,pair_weights=weight,episode_counts=ec,episode_weight=ew)
def independent_pair(j,d,v,weights):
    j,d,v=direction(j),direction(d),direction(v);w=np.asarray(weights);single=w.ndim==1
    if single:w=w[None,:]
    result=np.zeros((len(w),len(j),5))
    for i,(a,b) in enumerate(PAIRS):
        md=d[:,a]-d[:,b];mv=v[:,a]-v[:,b];mj=j[:,a]-j[:,b]
        margin=(mj[None]+w[:,i,None]*md[None]+(1-w[:,i,None])*mv[None])/10
        result[:,:,a]+=margin;result[:,:,b]-=margin
    return result[0] if single else result
def independent_scores(j,fit):
    jn,d,v=direction(j),direction(fit['D'][25:]),direction(fit['V'][25:]);w=fit['episode_weight']
    return dict(native=j,single_DINO=(jn+d)/2,single_Qwen=(jn+v)/2,equal_aux=.5*jn+.25*d+.25*v,
                episode_selector=.5*jn+.5*(w*d+(1-w)*v),DINO_Qwen_only=(d+v)/2,
                pair_rules=independent_pair(j,fit['D'][25:],fit['V'][25:],fit['pair_weights']))

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='completed_pending_audit';cfg=m['config'];used=m['CPU_prepare_seconds']+m['stages']['diagnosis']['elapsed_seconds'];remaining=min(120,300-used);assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed pair-rule audit cap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
        for p,h in m['parent_hashes'].items():assert sha(p)==h
        for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'];tasks=read(run/'tasks.json');records=read(run/'records.json');s=read(run/'summary.json');truth=np.repeat(np.arange(5),15);maximum=0.;perms=[]
        assert len(tasks)==len(records)==len(s['episodes'])==80
        for ti,(task,record,row) in enumerate(zip(tasks,records,s['episodes'])):
            tid=task['task_id'];assert tid==record['task_id']==row['task_id'];assert sha(run/record['path'])==record['sha256'];assert sha(task['cached']['output'])==task['cached']['output_sha256']
            p=m['source_provenance'][task['dataset']];folder=ROOT/'datasets'/p['disk'];assert sha(folder/'novel.json')==p['index_sha256'];assert sha(folder/'episodes_5shot_seed0.json')==p['manifest_sha256']
            with np.load(ROOT/cfg['dino_run']/'features'/f'{tid}.npz') as z:d=z['dino_avg'].copy()
            with np.load(ROOT/cfg['qwen_run']/'features'/f'{tid}.npz') as z:v=z['V'].copy()
            with np.load(task['cached']['output']) as z:j=z['native_logits'][25:].copy()
            fit=fits(d,v);expected=independent_scores(j,fit)
            with np.load(run/record['path']) as actual:
                for key,ref in [('D','D_scores'),('V','V_scores'),('OOF_D','OOF_D'),('OOF_V','OOF_V')]:
                    error=float(np.max(abs(fit[key]-actual[ref])));maximum=max(maximum,error);assert error<1e-8
                for key in ['audit_counts','pair_weights','episode_counts','episode_weight']:np.testing.assert_array_equal(fit[key],actual[key]);assert np.asarray(fit[key]).tolist()==row[key]
                for key,value in expected.items():
                    error=float(np.max(abs(value-actual[key])));maximum=max(maximum,error);assert error<1e-8;pred=value.argmax(1)
                    assert pred.tolist()==row['predictions'][key] and int(sum(pred==truth))==row['counts'][key]
                rng=np.random.default_rng(np.random.SeedSequence([cfg['permutation']['seed'],ti]));pw=np.array([rng.permutation(fit['pair_weights']) for _ in range(1000)])
                np.testing.assert_array_equal(pw,actual['permutation_weights']);ps=independent_pair(j,fit['D'][25:],fit['V'][25:],pw);pc=(ps.argmax(2)==truth[None]).sum(1)
                np.testing.assert_array_equal(pc,actual['permutation_correct_counts']);assert int(pc.sum())==row['permutation_count_sum'];perms.append(pc)
                with np.load(ROOT/cfg['dino_run']/'scores'/f'{tid}.npz') as old:
                    for key,ref in [('single_DINO','J_DINO_avg'),('single_Qwen','J_V')]:np.testing.assert_allclose(actual[key],old[ref][25:],atol=1e-9,rtol=0)
                dc,vc=direction(fit['D'][25:]),direction(fit['V'][25:]);binary=dict(selected=0,equal=0,DINO=0,Qwen=0)
                for i,(a,b) in enumerate(PAIRS):
                    ids=np.where((truth==a)|(truth==b))[0];md=dc[ids,a]-dc[ids,b];mv=vc[ids,a]-vc[ids,b];w=fit['pair_weights'][i]
                    for key,margin in [('selected',w*md+(1-w)*mv),('equal',.5*(md+mv)),('DINO',md),('Qwen',mv)]:binary[key]+=int(sum(np.where(margin>=0,a,b)==truth[ids]))
                assert binary==row['binary_counts']
        perms=np.stack(perms)
        with np.load(run/'permutation_counts.npz') as z:np.testing.assert_array_equal(z['counts'],perms)
        ids=[i for i,r in enumerate(s['episodes']) if r['episode_id'] in cfg['analysis_episode_ids']];assert len(ids)==72;rows=[s['episodes'][i] for i in ids];perms=perms[ids];draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
        def check(obj,fn,den=75):
            a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],np.int64);boot=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],axis=1).sum(1)*100/(72*den)
            assert abs(obj['mean_pp']-a.sum()*100/(72*den))<1e-12;np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0)
            assert obj['by_dataset_pp']=={d:float(a[i].sum()*100/(18*den)) for i,d in enumerate(cfg['datasets'])}
        for key,obj in s['accuracy'].items():check(obj,lambda r:r['counts'][key])
        for key,obj in s['deltas'].items():check(obj,lambda r:r['counts']['pair_rules']-r['counts'][key])
        check(s['primary_minus_permutation'],lambda r:1000*r['counts']['pair_rules']-r['permutation_count_sum'],75000)
        check(s['binary_rule_gain'],lambda r:r['binary_counts']['selected']-r['binary_counts']['equal'],300)
        pc=perms.sum(0);actual_count=sum(r['counts']['pair_rules'] for r in rows);pg=dict(mean_accuracy_pp=float((pc*100/5400).mean()),CI95_null_accuracy_pp=np.quantile(pc*100/5400,[.025,.975]).tolist(),percentile95=float(np.quantile(pc*100/5400,.95)),one_sided_p=float((1+sum(pc>=actual_count))/1001))
        for key,value in pg.items():np.testing.assert_allclose(value,s['permutation'][key],atol=1e-12,rtol=0)
        g=cfg['mechanism_gates'];b=s['binary_rule_gain'];p=s['primary_minus_permutation'];mechanism=dict(binary_gain=b['mean_pp']>=g['binary_pairrule_gain_vs_equal_aux_min_pp'],binary_CI=b['CI95_pp'][0]>0,
            permutation_gain=p['mean_pp']>=g['primary_minus_permutation_mean_min_pp'],permutation_CI=p['CI95_pp'][0]>0,above_permutation95=actual_count>np.quantile(pc,.95))
        u=cfg['utility_gates'];utility={}
        for key in ['equal_aux','episode_selector','single_Qwen']:utility['gain_'+key]=s['deltas'][key]['mean_pp']>=u['primary_minus_equal_aux_episode_selector_and_single_Qwen_min_pp'];utility['CI_'+key]=s['deltas'][key]['CI95_pp'][0]>0
        dom=list(s['deltas']['equal_aux']['by_dataset_pp'].values());utility['positive_domains']=sum(x>0 for x in dom)>=u['positive_domains_vs_equal_aux_min'];utility['worst_domain']=min(dom)>=u['worst_domain_vs_equal_aux_min_pp']
        assert mechanism==s['mechanism_gates'] and utility==s['utility_gates'];assert all(mechanism.values())==s['mechanism_passed'];assert all(utility.values())==s['utility_passed'];assert (all(mechanism.values()) and all(utility.values()))==s['continue_gate_met'];assert read(run/'smoke.json')['status']=='passed'
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],independent_primal_SVD_and_scores_max_error=maximum,
                    all80_full_and_heldout_predictions_rules_and_permutations_verified=True,all_intervals_and_gates_verified=True,baseline_preserved=True,GPU_seconds=0)
        assert used+result['CPU_seconds']<=300;write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m)
        s.update(status='completed_audited',audit=result,git_commit=m['git_commit'],source_hashes=m['source_hashes'],source_provenance=m['source_provenance']);write(run/'summary.json',s)
        curated=copy.deepcopy(s)
        for row in curated['episodes']:row.pop('predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/observer_pair_rules_20261019.json',curated);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);audit(parser.parse_args().run.resolve())
