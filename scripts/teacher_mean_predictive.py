"""Finite original-support mean uncertainty and a fixed rejection intervention."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import unit, unit_logit, probability, hwm
from teacher_reference_moments import statistics

CONFIG=ROOT/'experiments/configs/teacher_mean_predictive.json'
RUN_PATH=None
METHODS=['native','point_fusion','old_fold_winner_gate','central_mean_gate',
         'empirical_mean_gate','rotated_mean_gate']


def scores(x, origins, residuals, contrasts, labels):
    h=residuals+contrasts[:,labels]
    scale2=np.mean(np.sum(h*h,axis=-1),axis=-1)
    assert (scale2>1e-12).all()
    gram=h @ h.transpose(0,2,1)+.8*scale2[:,None,None]*np.eye(20)[None]
    target=np.broadcast_to(np.eye(5)[labels]-.2,(5,20,5))
    weights=np.linalg.solve(gram,target)
    value=4*((x[None]-origins[:,None]) @ h.transpose(0,2,1)) @ weights+.8
    assert np.isfinite(value).all()
    return value,h,scale2


def independent_svd(x,origins,h,scale2,expected):
    maximum=0.
    for f in range(5):
        u,s,vh=np.linalg.svd(h[f],full_matrices=False)
        labels=np.repeat(np.arange(5),4)
        target=np.eye(5)[labels]-.2
        beta=4*(vh.T*(s/(s*s+.8*scale2[f]))) @ u.T @ target
        z=(x-origins[f]) @ beta+.8
        maximum=max(maximum,float(np.max(np.abs(z-expected[f]))))
    assert maximum<3e-11,maximum
    return maximum


def risk_auc(pos,neg):
    a=np.array(pos);b=np.array(neg)
    if not len(a) or not len(b):return None
    return float(((a[:,None]>b[None])+.5*(a[:,None]==b[None])).mean())


def forecast(samples,truth):
    lo,hi=np.quantile(samples,[.05,.95],axis=0)
    mean=samples.mean(0)
    interval=hi-lo+20*np.maximum(lo-truth,0)+20*np.maximum(truth-hi,0)
    return dict(n=int(truth.size),covered=int(((truth>=lo)&(truth<=hi)).sum()),
        interval_score_sum=float(interval.sum()),width_sum=float((hi-lo).sum()),
        squared_mean_error_sum=float(np.sum((mean-truth)**2)),
        sample_SD_sum=float(samples.std(0,ddof=1).sum()))


def combine(rows):
    ans={k:sum(r[k] for r in rows) for k in rows[0]}
    n=ans['n']
    if n:
        ans.update(coverage_fraction=ans['covered']/n,mean_interval_score=ans['interval_score_sum']/n,
            mean_width=ans['width_sum']/n,RMSE=float(np.sqrt(ans['squared_mean_error_sum']/n)),
            mean_sample_SD=ans['sample_SD_sum']/n)
    return ans


def main():
    global RUN_PATH
    begin=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    pc=read(ROOT/cfg['parent_result']);parent=ROOT/pc['run']
    assert sha(parent/'summary.json')==pc['summary_sha256']
    pr=read(parent/'registration.json')['config'];features=ROOT/pr['feature_run'];source=ROOT/pr['source_run']
    pins=read(parent/'final_input_hashes.json');assert pins=={p:sha(p) for p in pins}
    mc=read(ROOT/cfg['moment_result']);mr=ROOT/mc['run'];assert sha(mr/'summary.json')==mc['summary_sha256']
    refs=read(parent/'references_frozen_before_fitting.json')['references']
    tasks={t['task_id']:t for t in read(source/'tasks.json')}
    inputs={t['task_id']:t for t in read(source/'inputs.json')};splits=read(source/'splits.json')
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_mean_predictive')
    run.mkdir();RUN_PATH=run;(run/'source').mkdir()
    sources=[Path(__file__).resolve(),CONFIG,ROOT/cfg['literature'],ROOT/'docs/EXPERIMENT_RULES.md',ROOT/'AGENTS.md',
        ROOT/'scripts/teacher_reference_span.py',ROOT/'scripts/teacher_reference_moments.py',ROOT/'scripts/run_kd_readout_replication.py']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    registration=dict(status='registered_before_predictive_draws',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,config_sha256=sha(CONFIG),source_sha256=sha(Path(__file__)),
        source_hashes={str(p):sha(p) for p in sources},parent_summary_sha256=sha(parent/'summary.json'),
        moment_summary_sha256=sha(mr/'summary.json'),moment_outputs_sha256=sha(mr/'factor_predictions.npz'),
        result_input_hashes={f:sha(ROOT/f) for f in [cfg['parent_result'],cfg['moment_result'],cfg['sampling_result']]},
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        old_outcomes_exposed=True,reference_labels_for_predictive_model=25,query_labels_used_for_generation=False)
    write(run/'registration.json',registration)
    with np.load(parent/'predictions.npz',allow_pickle=False) as z:old={k:z[k] for k in z.files}
    with np.load(mr/'factor_predictions.npz',allow_pickle=False) as z:moment={k:z[k] for k in z.files}
    rng=np.random.default_rng(cfg['seed']);bank={};checks=[];seen=set();draw_pins={}
    draw_bank={}
    for tid in refs:
        path=features/'features'/(tid+'.npz');assert sha(path)==pins[str(path)]
        with np.load(path,allow_pickle=False) as z:x=unit(z['V'])
        train=x[:25].reshape(5,5,-1);fullmean=train.mean(1);rr=train-fullmean[:,None]
        oldstats=[statistics(x[:25],np.array([i for i in range(25) if i%5!=f])) for f in range(5)]
        origins=np.array([s[0] for s in oldstats]);residuals=np.array([s[2] for s in oldstats]);ds=np.array([s[1] for s in oldstats])
        labels=np.repeat(np.arange(5),4)
        oz,_,_=scores(x,origins,residuals,ds,labels)
        endpoint=float(np.max(np.abs(oz-old[tid+'__old_logits'])))
        assert endpoint<3e-11,endpoint
        native_path=Path(inputs[tid]['native']['path']);assert sha(native_path)==pins[str(native_path)]
        with np.load(native_path,allow_pickle=False) as z:native_logits=np.asarray(z['original'],np.float64)
        native=unit_logit(native_logits);a=native.argmax(-1)
        pointp=probability(oz).mean(0);point=(native+unit_logit(np.log(pointp))).argmax(-1)
        np.testing.assert_array_equal(point,old[tid+'__old_fused'])
        central_d=np.broadcast_to(fullmean-fullmean.mean(0),(5,5,x.shape[-1]))
        cz,_,_=scores(x,origins,residuals,central_d,labels)
        centralp=probability(cz).mean(0);central=(native+unit_logit(np.log(centralp))).argmax(-1)
        coeff0=rng.standard_normal((cfg['draws']//2,5,6,5));coeff=np.concatenate([coeff0,-coeff0])
        permutation=rng.permutation(x.shape[-1]);sign=rng.choice([-1.,1.],size=x.shape[-1])
        draw_bank[tid+'__coefficients']=coeff;draw_bank[tid+'__permutation']=permutation;draw_bank[tid+'__sign']=sign
        mcprob={name:[] for name in ['empirical','rotated']};norm_error=0.;gram_error=0.;svd_error=0.
        for b,cc in enumerate(coeff):
            noise=np.einsum('cjk,ckd->cjd',cc,rr,optimize=True)
            noise[:,0]/=np.sqrt(20);noise[:,1:]/=2
            rotated=noise[:,:,permutation]*sign
            norm_error=max(norm_error,float(np.max(np.abs(np.sum(noise**2,axis=-1)-np.sum(rotated**2,axis=-1)))))
            flat=noise.reshape(30,-1);flatrot=rotated.reshape(30,-1)
            gram_error=max(gram_error,float(np.max(np.abs(flat@flat.T-flatrot@flatrot.T))))
            for name,v in [('empirical',noise),('rotated',rotated)]:
                eps=v[:,1:]
                means=fullmean[:,None]+v[:,0,None]+(eps.sum(1)[:,None]-eps)/4
                contrasts=means.transpose(1,0,2);contrasts=contrasts-contrasts.mean(1,keepdims=True)
                zz,h,s2=scores(x,origins,residuals,contrasts,labels)
                if b==0 and name=='empirical' and tasks[tid]['dataset'] not in seen:
                    svd_error=independent_svd(x,origins,h,s2,zz);seen.add(tasks[tid]['dataset'])
                mcprob[name].append(probability(zz).mean(0))
        assert max(norm_error,gram_error)<3e-11
        fold_winners=(native[None]+unit_logit(oz)).argmax(-1)
        predictions=dict(native=a,point_fusion=point,
            old_fold_winner_gate=np.where((fold_winners==point[None]).all(0),point,a),
            central_mean_gate=np.where(central==point,point,a))
        for name in ['empirical','rotated']:
            pp=np.array(mcprob[name]);winner=(native[None]+unit_logit(np.log(pp))).argmax(-1)
            support=(winner==point[None]).mean(0)
            predictions[name+'_mean_gate']=np.where(support>=.9,point,a)
            bank[tid+'__'+name+'_probability']=pp;bank[tid+'__'+name+'_winner_support']=support
        for name,value in [('native_logits',native_logits),('old_logits',oz),('old_probability',pointp),('central_probability',centralp),('observed_mean_probability',moment[tid+'__probability'][2])]:
            bank[tid+'__'+name]=value
        for name,v in predictions.items():bank[tid+'__'+name]=v
        checks.append(dict(task_id=tid,endpoint_max_error=endpoint,rotation_noise_norm_max_error=norm_error,
            rotation_noise_Gram_max_error=gram_error,independent_SVD_max_error=svd_error))
    np.savez_compressed(run/'draws.npz',**draw_bank);np.savez_compressed(run/'predictions.npz',**bank)
    write(run/'predictions_frozen_before_truth_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        predictions_sha256=sha(run/'predictions.npz'),draws_sha256=sha(run/'draws.npz'),checks=checks,
        original_support_labels=25,replacement_labels_used_for_MC_or_gate=False,query_labels_used_for_MC_or_gate=False))
    episodes=[];forecast_rows=[];events=[]
    original_pairs={(e['task_id'],e['image_row']):e for e in read(mr/'summary.json')['pairs'] if e['group'] in ['helpful','harmful']}
    for tid in refs:
        ids=np.array(splits[tid]['E']);task=tasks[tid]
        truth=np.array([c for c,imgs in enumerate(task['assignments']['query']) for _ in imgs])[ids-25]
        a=bank[tid+'__native'][ids];b=bank[tid+'__point_fusion'][ids];changed=a!=b
        ph=(b==truth)&(a!=truth);pb=(b!=truth)&(a==truth)
        count=int(changed.sum());h=int(ph.sum());broken=int(pb.sum())
        correct={};utility={}
        for method in METHODS:
            pred=bank[tid+'__'+method][ids];accepted=changed&(pred==b)
            correct[method]=int((pred==truth).sum())
            utility[method]=dict(accepted=int(accepted.sum()),rescues=int(((a!=truth)&(pred==truth)).sum()),
                breaks=int(((a==truth)&(pred!=truth)).sum()),retained_point_rescues=int((accepted&ph).sum()),
                retained_point_breaks=int((accepted&pb).sum()),random_same_count_expected_net=(accepted.sum()/count*(h-broken) if count else 0.))
        episodes.append(dict(task_id=tid,dataset=task['dataset'],n=len(ids),correct=correct,
            point_changes=count,point_rescues=h,point_breaks=broken,utility=utility))
        native=unit_logit(bank[tid+'__native_logits'])
        observed_log=np.log(bank[tid+'__observed_mean_probability'])
        observed_fusion=native+unit_logit(observed_log)
        ia,ib=np.triu_indices(5,1)
        old_log=np.log(bank[tid+'__old_probability'])
        for kind in ['empirical','rotated']:
            lp=np.log(bank[tid+'__'+kind+'_probability']);fusion=native[None]+unit_logit(lp)
            allp=lp[:,ids][:,:,ib]-lp[:,ids][:,:,ia];actual=observed_log[ids][:,ib]-observed_log[ids][:,ia]
            row=dict(task_id=tid,dataset=task['dataset'],kind=kind,all_pairs=forecast(allp,actual))
            ii=ids[changed];aa=a[changed];bb=b[changed]
            sample=lp[:,ii,bb]-lp[:,ii,aa];actual=observed_log[ii,bb]-observed_log[ii,aa]
            fs=fusion[:,ii,bb]-fusion[:,ii,aa];fo=observed_fusion[ii,bb]-observed_fusion[ii,aa]
            row['changed_pair']=forecast(sample,actual);row['changed_operating_margin']=forecast(fs,fo)
            forecast_rows.append(row)
        for j,i in enumerate(ids):
            if not changed[j]:continue
            entry=dict(task_id=tid,dataset=task['dataset'],image_row=int(i),native=int(a[j]),candidate=int(b[j]),truth=int(truth[j]),
                group='helpful' if ph[j] else ('harmful' if pb[j] else 'wrong_to_wrong'),
                empirical_stability=float(bank[tid+'__empirical_winner_support'][i]),rotated_stability=float(bank[tid+'__rotated_winner_support'][i]),
                old_pair_strength=float(abs(old_log[i,b[j]]-old_log[i,a[j]])),
                old_unanimous_group=original_pairs.get((tid,int(i)),{}).get('group'))
            events.append(entry)
    aggregate={m:dict(correct=sum(e['correct'][m] for e in episodes),
        accepted=sum(e['utility'][m]['accepted'] for e in episodes),rescues=sum(e['utility'][m]['rescues'] for e in episodes),
        breaks=sum(e['utility'][m]['breaks'] for e in episodes),
        random_same_count_expected_net=float(sum(e['utility'][m]['random_same_count_expected_net'] for e in episodes))) for m in METHODS}
    risk={}
    for subset in ['all_point_changes','old_unanimous']:
        rows=events if subset=='all_point_changes' else [e for e in events if e['old_unanimous_group'] in ['helpful','harmful']]
        pos=[e for e in rows if e['group']=='harmful'];neg=[e for e in rows if e['group']=='helpful']
        risk[subset]=dict(n_harmful=len(pos),n_helpful=len(neg),
            empirical_AUROC=risk_auc([-e['empirical_stability'] for e in pos],[-e['empirical_stability'] for e in neg]),
            rotated_AUROC=risk_auc([-e['rotated_stability'] for e in pos],[-e['rotated_stability'] for e in neg]),
            old_pair_strength_AUROC=risk_auc([-e['old_pair_strength'] for e in pos],[-e['old_pair_strength'] for e in neg]))
    fore={kind:{scope:combine([f[scope] for f in forecast_rows if f['kind']==kind]) for scope in ['all_pairs','changed_pair','changed_operating_margin']} for kind in ['empirical','rotated']}
    assert pins=={p:sha(p) for p in pins}
    resources=dict(CPU_wall_seconds=time.monotonic()-begin,peak_host_RSS_bytes=hwm(),GPU_seconds=0,
        new_neural_fits=0,new_visual_forwards=0,new_reference_families=0,virtual_and_replayed_head_solutions=9750,independent_SVD_checks=20)
    assert resources['CPU_wall_seconds']<cfg['budget']['CPU_wall_seconds']
    assert resources['peak_host_RSS_bytes']<cfg['budget']['host_memory_MiB']*2**20
    summary=dict(status='completed_checked',UTC=datetime.now(timezone.utc).isoformat(),registration_sha256=sha(run/'registration.json'),
        predictions_sha256=sha(run/'predictions.npz'),draws_sha256=sha(run/'draws.npz'),checks=checks,
        aggregate=aggregate,episodes=episodes,forecasts=fore,forecast_episodes=forecast_rows,risk=risk,events=events,
        resources=resources,primary_rejection_threshold=.9,draws=64,old_outcomes_exposed=True,confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',summary);timer(0)
    print(__import__('json').dumps(dict(run=str(run.relative_to(ROOT)),aggregate=aggregate,forecasts=fore,risk=risk,resources=resources),ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        if RUN_PATH is not None:
            write(RUN_PATH/'failure.json',dict(status='technical_failure',type=type(error).__name__,message=str(error),peak_host_RSS_bytes=hwm()))
        timer(0)
        raise
