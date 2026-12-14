"""Independent thin-SVD scope intervention and integer paired-statistics replay."""
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];PAIRS=list(itertools.combinations(range(5),2))
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def precision(residual,floor):
    _u,s,v=np.linalg.svd(residual,full_matrices=False);scale=s*s/(floor*(s*s+floor))
    def apply(value):
        proj=v@value;weighted=scale*proj if value.ndim==1 else scale[:,None]*proj
        return value/floor-v.T@weighted
    return apply

def independently(features,ti,bi,cfg,legacy):
    x=features.astype(float);ys=np.repeat(np.arange(5),5);mu=np.array([np.mean(x[:25][ys==c],axis=0) for c in range(5)]);r=x[:25]-mu[ys];floor=np.einsum('nd,nd->',r,r)/24;pg=precision(r,floor);margins={k:[] for k in ['local','global','scaled_local']+[f'rotated_{seed}' for seed in cfg['random_seeds']]};geo=[];identity=0.
    for col,(a,b) in enumerate(PAIRS):
        ids=np.concatenate([np.arange(5*a,5*a+5),np.arange(5*b,5*b+5)]);other=np.setdiff1d(np.arange(25),ids);delta=mu[a]-mu[b];center=(mu[a]+mu[b])/2;rf=r[ids];ro=r[other];wl=precision(rf,floor)(delta);wg=pg(delta);ml=(x-center)@wl;mg=(x-center)@wg
        z=x[ids]-center;u,s,vt=np.linalg.svd(z,full_matrices=False);targets=np.r_[np.ones(5),-np.ones(5)];beta=vt.T@((s/(s*s+floor))*(u.T@targets));scaled=(x-center)@beta;beta1=vt.T@((s/(s*s+1))*(u.T@targets));old=(x-center)@beta1;err=float(np.max(abs(old-legacy['local_margins'][:,col])));identity=max(identity,err);assert err<=1e-9
        margins['local'].append(ml);margins['global'].append(mg);margins['scaled_local'].append(scaled);nl=np.linalg.norm(wl);ng=np.linalg.norm(wg);sep=delta@wl;ratio=float(delta@wg/sep) if sep>0 else 1.;assert -1e-10<=ratio<=1+1e-10
        geo.append(dict(a=a,b=b,boundary_cosine=float(wl@wg/(nl*ng)) if nl>0 and ng>0 else 1.,support_separation_ratio=ratio,other_residual_alignment=float(np.sum((ro@wl)**2)/(np.sum(ro*ro)*nl*nl)) if np.sum(ro*ro)>0 and nl>0 else 0.))
        for seed in cfg['random_seeds']:
            rng=np.random.default_rng(np.random.SeedSequence([seed,ti,bi,col]));perm=rng.permutation(x.shape[1]);sign=rng.choice([-1.,1.],x.shape[1]);rot=ro[:,perm]*sign;np.testing.assert_allclose(rot@rot.T,ro@ro.T,atol=1e-12,rtol=1e-12);w=precision(np.vstack([rf,rot]),floor)(delta);margins[f'rotated_{seed}'].append((x-center)@w)
    margins={key:np.stack(value,axis=1) for key,value in margins.items()};scores={}
    for key,mat in margins.items():
        score=np.zeros((len(x),5))
        for col,(a,b) in enumerate(PAIRS):score[:,a]+=mat[:,col]/5;score[:,b]-=mat[:,col]/5
        scores[key]=score
    p_mu=pg(mu.T);g=x@p_mu-.5*np.sum(mu*p_mu.T,axis=1)[None];g-=g.mean(1,keepdims=True);relative=float(np.max(abs(g-scores['global']))/max(1.,np.max(abs(g))));assert relative<=1e-8;scores.update(legacy_local=legacy['local'],ridge=legacy['standard']);margins['legacy_local']=legacy['local_margins'];return scores,margins,geo,float(floor),identity

def events(scores,margins,cfg):
    ys=np.repeat(np.arange(5),15);counts={};binary={};predictions={};flags={}
    for name,score in scores.items():
        pred=np.argmax(score[25:],axis=1);predictions[name]=pred.tolist();counts[name]=int(np.sum(pred==ys));mat=margins.get(name)
        if mat is None:mat=np.array([score[:,a]-score[:,b] for a,b in PAIRS]).T
        ff=[]
        for col,(a,b) in enumerate(PAIRS):mask=(ys==a)|(ys==b);ff.extend(((mat[25:,col][mask]>=0)==(ys[mask]==a)).tolist())
        flags[name]=np.array(ff);binary[name]=int(np.sum(ff))
    assert np.array_equal(flags['local'],flags['scaled_local'])
    for values in [counts,binary]:values['rotated_mean']=sum(values[f'rotated_{seed}'] for seed in cfg['random_seeds'])/5
    transitions={}
    for ref in ['global']+[f'rotated_{seed}' for seed in cfg['random_seeds']]:
        a=flags['local'];b=flags[ref];transitions[ref]=dict(corrected=int(sum(a&~b)),broken=int(sum(~a&b)),both_wrong=int(sum(~a&~b)),both_correct=int(sum(a&b)))
    return dict(correct_counts=counts,binary_correct_counts=binary,predictions=predictions,binary_local_transitions=transitions)

def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];summary=read(run/'summary.json');assert m['status']=='completed_pending_audit';budget=cfg['budget'];used=m['CPU_prepare_seconds']+m['stages']['diagnosis']['elapsed_seconds'];remaining=min(budget['CPU_audit_max_seconds'],budget['CPU_total_seconds_including_prepare_diagnosis_and_audit']-used);assert remaining>0
    def timeout(*_):raise TimeoutError('Predeclared CPU scope-audit budget')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['provenance']['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        source=ROOT/cfg['source_run']
        for name,h in m['parent_hashes'].items():assert sha(source/name)==h
        tasks=read(run/'tasks.json');assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'legacy_rows.json')==m['legacy_rows_sha256'];legacy_rows=read(run/'legacy_rows.json');records=read(run/'records.json');assert len(tasks)==len(records)==len(summary['episodes'])==80;maximum=0.;identity=0.;recomputed=[]
        for ti,(task,row,expected) in enumerate(zip(tasks,records,summary['episodes'])):
            tid=task['task_id'];assert tid==row['task_id']==expected['task_id'];assert sha(task['cached']['output'])==task['cached']['output_sha256'];assert sha(source/legacy_rows[tid]['output'])==legacy_rows[tid]['output_sha256'];assert sha(run/row['output'])==row['output_sha256'];assert not row['query_labels_used_for_fitting'];pv=m['provenance']['source_provenance'][task['dataset']];data=ROOT/'datasets'/pv['disk'];assert sha(data/'novel.json')==pv['index_sha256'] and sha(data/'episodes_5shot_seed0.json')==pv['manifest_sha256']
            with np.load(task['cached']['output']) as cache,np.load(source/legacy_rows[tid]['output']) as old,np.load(run/row['output']) as actual:
                episode=dict(dataset=task['dataset'])
                for bi,bank in enumerate(['adapted','frozen']):
                    legacy={key:old[bank+'_'+key] for key in ['local','local_margins','standard']};scores,margins,geo,floor,err=independently(cache[bank+'_F'],ti,bi,cfg,legacy);identity=max(identity,err);scores['native']=cache['native_logits'];dg=row['diagnostics'][bank];assert abs(floor-dg['ridge_floor'])<=1e-12
                    for g,record in zip(geo,dg['pair_geometry']):
                        for key in ['boundary_cosine','support_separation_ratio','other_residual_alignment']:assert abs(g[key]-record[key])<=1e-8
                    for kind,values in [('score',scores),('margin',margins)]:
                        for key,expected_array in values.items():
                            array=actual[bank+'_'+kind+'_'+key];relative=float(np.max(abs(array-expected_array))/max(1.,np.max(abs(expected_array))));maximum=max(maximum,relative);assert relative<=1e-8
                    event=events(scores,margins,cfg);assert event==expected[bank];episode[bank]=event
                recomputed.append(episode)
        rng=np.random.default_rng(cfg['statistics']['seed']);draws=rng.integers(0,20,(4000,4,20));ds=cfg['datasets']
        def check(obj,bank,kind,left,right=None):
            den=75 if kind=='correct_counts' else 300;a=np.array([[round(5*(e[bank][kind][left]-(e[bank][kind][right] if right else 0))) for e in recomputed if e['dataset']==d] for d in ds],int);boot=np.stack([a[k][draws[:,k]].mean(1) for k in range(4)],1).mean(1)*100/(5*den);assert abs(obj['mean_pp']-a.mean()*100/(5*den))<=1e-12;np.testing.assert_allclose(obj['CI95_pp'],np.quantile(boot,[.025,.975]),atol=1e-12,rtol=0);assert obj['by_dataset_pp']=={d:float(a[k].mean()*100/(5*den)) for k,d in enumerate(ds)}
        for bank,table in summary['accuracy'].items():
            for kind,values in table.items():
                for key,obj in values.items():check(obj,bank,kind,key)
            for key,obj in summary['deltas'][bank].items():
                if key.startswith('binary_'):check(obj,bank,'binary_correct_counts','local' if 'local' in key else 'rotated_mean','global')
                else:check(obj,bank,'correct_counts','local',key.removeprefix('local_minus_'))
        a=summary['deltas']['adapted'];mg=cfg['gates']['mechanism'];mt={}
        for key,threshold in [('binary_local_minus_global',mg['local_minus_global_binary_min_pp']),('binary_rotated_minus_global',mg['rotated_mean_minus_global_binary_min_pp'])]:mt[key+'_gain']=a[key]['mean_pp']>=threshold;mt[key+'_CI']=a[key]['CI95_pp'][0]>0
        mt['positive_domains']=sum(v>0 for v in a['binary_local_minus_global']['by_dataset_pp'].values())>=mg['positive_domains_local_minus_global_min'];ug=cfg['gates']['utility'];ut={}
        for ref in ['native','ridge','global','rotated_mean','legacy_local','scaled_local']:
            obj=a['local_minus_'+ref];threshold=ug['local_minus_native_and_multiclass_ridge_and_global_min_pp'] if ref in ['native','ridge','global'] else ug['local_minus_rotated_mean_and_legacy_local_and_scaled_local_min_pp'];ut['gain_'+ref]=obj['mean_pp']>=threshold;ut['CI_'+ref]=obj['CI95_pp'][0]>0
        values=list(a['local_minus_native']['by_dataset_pp'].values());ut['positive_domains']=sum(v>0 for v in values)>=ug['positive_domains_vs_native_min'];ut['worst_domain']=min(values)>=ug['worst_domain_vs_native_min_pp'];assert mt==summary['mechanism_gates'] and ut==summary['utility_gates'];assert all(mt.values())==summary['mechanism_passed'] and all(ut.values())==summary['utility_passed'] and (all(mt.values()) and all(ut.values()))==summary['continue_gate_met'];assert read(run/'smoke.json')['status']=='passed'
        result=dict(status='passed',CPU_seconds=time.monotonic()-start,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],max_relative_score_error=maximum,max_legacy_lambda1_identity_error=identity,all160bank_task_predictions_and_binary_events_replayed=True,independent_SVD_GDA_and_pair_ridge_identity_verified=True,all_geometry_rotation_invariants_and_bootstraps_verified=True,total_experiment_CPU_seconds=used+time.monotonic()-start,GPU_seconds=0,baseline_preserved=True);assert result['total_experiment_CPU_seconds']<=300;write(run/'audit.json',result);m.update(status='completed_audited',audit=result);write(run/'metadata.json',m);summary.update(status='completed_audited',audit=result,source_hashes=m['source_hashes'],git_commit=m['git_commit'],provenance=m['provenance']);write(run/'summary.json',summary);curated=copy.deepcopy(summary)
        for e in curated['episodes']:
            for bank in ['adapted','frozen']:e[bank].pop('predictions')
        curated['full_prediction_record']=str(run/'summary.json');write(ROOT/'experiments/results/conditional_covariance_scope_20261019.json',curated);print(json.dumps(result),flush=True)
    except BaseException as error:
        write(run/'audit_failure.json',dict(type=type(error).__name__,message=str(error),CPU_seconds=time.monotonic()-start));raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();audit(a.run.resolve())
