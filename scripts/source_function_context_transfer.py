"""Frozen cached-source function transfer; no fitting or new image inputs."""
from datetime import datetime,timezone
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
STARTED=time.monotonic()
import numpy as np
import source_shared_role_feature_control as common

ROOT=Path(__file__).resolve().parents[1]
read,save,sha=common.read,common.save,common.sha


def normalize(x):return x/np.linalg.norm(x,axis=1,keepdims=True)


def head(feature,ids,svd=False):
    x=normalize(np.asarray(feature[ids],dtype=np.float64));x-=x[:25].mean(0)
    x/=np.sqrt(np.square(x[:25]).sum(1).mean())
    y=np.eye(5)[np.arange(5).repeat(5)]-.2
    if svd:
        u,s,vt=np.linalg.svd(x[:25],full_matrices=False)
        w=vt.T@((s/(1+s*s))[:,None]*(u.T@y))
        return x[25:]@w+.2
    return x[25:]@x[:25].T@np.linalg.solve(x[:25]@x[:25].T+np.eye(25),y)+.2


def teacher_target(score):
    d=score-score.mean(-1,keepdims=True)
    d=(d/np.linalg.norm(d,axis=-1,keepdims=True)).astype(np.float32).astype(np.float64)
    z=4*d;z-=z.max(-1,keepdims=True);q=np.exp(z);q/=q.sum(-1,keepdims=True)
    y=np.arange(5).repeat(5);rows=np.arange(25);top=q.argmax(-1)
    rest=q.copy();rest[rows,y]=0
    A=q[rows,top];k=(1-A[:,None])*q/rest.sum(-1,keepdims=True)
    k[rows,y]=A;k[top==y]=q[top==y]
    return q,(np.eye(5)[y]+k)/2


def measure(scores,q,m):
    n=len(q);truth=np.tile(np.arange(5).repeat(5),n//25)
    mask=np.eye(5)[truth].astype(bool);rest=q[~mask].reshape(n,4);rest/=rest.sum(1,keepdims=True)
    wrong=q.argmax(-1)!=truth;values={}
    for arm,s in scores.items():
        lp=common.np_logp(s)
        lr=lp[~mask].reshape(n,4);lr-=np.log(np.exp(lr).sum(1,keepdims=True))
        cond=(rest*(np.log(rest)-lr)).sum(1)
        full=(m*(np.log(m)-lp)).sum(1)
        pred=s.argmax(-1);good=pred==truth
        values[arm]=dict(conditional=cond,full=full,correct=good,
            summary=dict(accuracy_percent=100*float(good.mean()),original_conditional_KL_on_teacher_errors=float(cond[wrong].mean()) if wrong.any() else None,
                         mean_effective_target_KL=float(full.mean()),copied_teacher_errors=int((pred[wrong]==q[wrong].argmax(1)).sum())))
    return truth,wrong,values


def bootstrap(values,wrong,qids,class_size,seed):
    nclass=(int(qids.max())+class_size)//class_size
    nimage=nclass*class_size;rng=np.random.default_rng(seed)
    denominator=np.bincount(qids,weights=wrong.astype(int),minlength=nimage)
    counts=np.bincount(qids,minlength=nimage)
    pairs={a:(values[a]['correct'].astype(int)-values['identity']['correct'].astype(int)) for a in ['keep','shuffle','CE']}
    kl=values['identity']['conditional']-values['keep']['conditional']
    kl_n=np.bincount(qids,weights=kl*wrong,minlength=nimage)
    bootden=np.zeros(4000);bootcount=np.zeros(4000);bootkl=np.zeros(4000)
    bootacc={a:np.zeros(4000) for a in pairs}
    weights={a:np.bincount(qids,weights=v,minlength=nimage) for a,v in pairs.items()}
    for c in range(nclass):
        draws=rng.integers(0,class_size,size=(4000,class_size))+c*class_size
        bootden+=denominator[draws].sum(1);bootcount+=counts[draws].sum(1);bootkl+=kl_n[draws].sum(1)
        for a in pairs:bootacc[a]+=weights[a][draws].sum(1)
    zero=int((bootden==0).sum());assert np.all(bootcount>0)
    ci=None if zero else np.quantile(bootkl/bootden,[.025,.975]).tolist()
    return dict(identity_minus_keep_conditional_KL=dict(mean=float(kl[wrong].mean()) if wrong.any() else None,CI95=ci,zero_denominator_draws=zero),
        accuracy_difference_pp={a:dict(mean_pp=100*float(v.mean()),CI95_pp=np.quantile(100*bootacc[a]/bootcount,[.025,.975]).tolist(),
             rescued=int((values[a]['correct']&~values['identity']['correct']).sum()),damaged=int((~values[a]['correct']&values['identity']['correct']).sum())) for a,v in pairs.items()})


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cfg_path=ROOT/'experiments/configs/source_function_context_transfer.json';cfg=read(cfg_path)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered240secondCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,240-(time.monotonic()-STARTED))
    fr=ROOT/cfg['function_run'];base=ROOT/cfg['feature_run'];tr=ROOT/cfg['teacher_run'];cr=ROOT/cfg['context_run']
    assert read(fr/'curation.json')['status']=='independently_curated'
    assert read(tr/'audit.json')['status']=='passed'
    assert read(base/'source_images.json')==read(tr/'source_images.json')
    context_origin=ROOT/read(cr/'metadata.json')['config']['source_run']/'source_images.json'
    assert read(context_origin)==read(base/'source_images.json')
    teacher_path=tr/'source_qwen_features.npz'
    assert sha(teacher_path)==read(tr/'metadata.json')['feature_sha256']
    feature_path=base/'source_raw_ce_kd_relation_preserving_repair_features.npz'
    assert sha(feature_path)==read(base/'source_raw_ce_kd_relation_preserving_repair_record.json')['output_hashes'][feature_path.name]
    frozen=read(fr/'all_endpoints_frozen_before_validation.json')
    for a,h in frozen['endpoint_sha256'].items():assert sha(fr/f'endpoint_{a}.npz')==h
    files=[cfg_path,Path(__file__).resolve(),ROOT/'scripts/source_shared_role_feature_control.py',ROOT/cfg['literature_scope'],ROOT/cfg['prior_evidence'],
       ROOT/'docs/EXPERIMENT_RULES.md',fr/'result.json',fr/'curation.json',fr/'registration.json',base/'source_schedule.npz',
       base/'source_images.json',base/'environment.json',feature_path,teacher_path,tr/'metadata.json',tr/'source_images.json',
       cr/'tasks.json',cr/'metadata.json',cr/'audit.json',context_origin,ROOT/cfg['target_file']]+[fr/f'endpoint_{a}.npz' for a in ['keep','shuffle','CE']]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_function_context_transfer');run.mkdir()
    for f in [cfg_path,Path(__file__).resolve()]:shutil.copy2(f,run/f.name)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    save(run/'registration.json',dict(status='registered_before_frozen_context_outputs',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,pid=os.getpid(),input_and_code_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,environment_inherited=str(base/'environment.json'),GPU_seconds=0,new_fits=0))
    print(json.dumps(dict(stage='registered',run=str(run.relative_to(ROOT)),pid=os.getpid())),flush=True)
    with np.load(feature_path) as z:features={s:np.asarray(z[s],dtype=np.float64) for s in ['train','validation']}
    with np.load(teacher_path) as z:teacher={s:np.asarray(z[s+'_V'],dtype=np.float64) for s in features}
    with np.load(base/'source_schedule.npz') as z:seen_ids=z['indices'].copy()
    legacy=read(cr/'tasks.json');contexts={}
    for split,size,cohort in [('train',32,'source_new_context'),('validation',16,'novel_class')]:
        selected=[t for t in legacy if t['split']==split];rows=[]
        for t in selected:
            u=t['uniform'];row=np.array(u['rows']);classes=np.array(u['classes'])
            assert len(set(row.tolist()))==50
            assert np.all(row%size>=4)
            np.testing.assert_array_equal(row//size,np.r_[classes.repeat(5),classes.repeat(5)])
            rows.append(row)
        contexts[cohort]=(split,np.array(rows))
    assert len(contexts['source_new_context'][1])==128 and len(contexts['novel_class'][1])==96
    # Compare full support/query assignments after canonical global-class sorting,
    # so a local class permutation cannot disguise a repeated training task.
    def signature(row,size):
        ss=row[:25].reshape(5,5);qq=row[25:].reshape(5,5)
        return tuple(sorted((int(s[0]//size),tuple(sorted(s.tolist())),tuple(sorted(q.tolist()))) for s,q in zip(ss,qq)))
    old={signature(row,32) for row in seen_ids}
    assert all(signature(row,32) not in old for row in contexts['source_new_context'][1])
    contexts={'seen':('train',seen_ids),**contexts}
    matrices={'identity':np.eye(512)}
    for a in ['keep','shuffle','CE']:
        with np.load(fr/f'endpoint_{a}.npz') as z:matrices[a]=z['W'].copy()
    arrays={};independent_SVD=0;maxerror=0.
    with np.load(ROOT/cfg['target_file']) as z:seenq=z['original'].copy()
    for cohort,(split,ids) in contexts.items():
        banks={a:normalize(normalize(features[split])@W) for a,W in matrices.items()}
        raw={a:[] for a in matrices};q=[];m=[]
        for i,row in enumerate(ids):
            ts=head(teacher[split],row);qq,mm=teacher_target(ts);q.append(qq);m.append(mm)
            for a,feat in banks.items():raw[a].append(head(feat,row))
            if i<8:
                for feat,sc in [(teacher[split],ts)]+[(banks[a],raw[a][-1]) for a in matrices]:
                    err=float(np.abs(head(feat,row,True)-sc).max());assert err<1e-12
                    maxerror=max(maxerror,err);independent_SVD+=1
        q,m=np.array(q),np.array(m)
        if cohort=='seen':
            np.testing.assert_allclose(q,seenq,atol=1e-14,rtol=0)
            for a in ['keep','shuffle','CE']:
                with np.load(fr/f'endpoint_{a}.npz') as z:np.testing.assert_allclose(np.array(raw[a]),z['source_score'],atol=1e-12,rtol=0)
        arrays[cohort+'__query_images']=ids[:,25:].reshape(-1)
        arrays[cohort+'__q']=q.reshape(-1,5);arrays[cohort+'__m']=m.reshape(-1,5)
        for a,sc in raw.items():arrays[cohort+'__'+a]=np.array(sc).reshape(-1,5)
    np.savez_compressed(run/'frozen_context_arrays.npz',**arrays)
    save(run/'scores_and_targets_frozen_before_summaries.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'frozen_context_arrays.npz'),new_fits=0))
    summaries={};per_episode={};bootstrap_results={}
    for cohort,(split,ids) in contexts.items():
        score={a:arrays[cohort+'__'+a] for a in matrices};q=arrays[cohort+'__q'];m=arrays[cohort+'__m']
        truth,wrong,values=measure(score,q,m);qids=arrays[cohort+'__query_images']
        for a in matrices:
            sc=values[a]['summary']
            if cohort=='seen':
                ref=read(fr/'result.json')['source_metrics'].get(a)
                if ref:
                    assert abs(sc['original_conditional_KL_on_teacher_errors']-ref['original_conditional_KL_on_teacher_errors'])<1e-12
            per_episode[cohort+'__'+a]=dict(correct=values[a]['correct'].reshape(-1,25).sum(1).tolist(),
                mean_effective_KL=values[a]['full'].reshape(-1,25).mean(1).tolist(),
                wrong_teacher_conditional_KL_sum=(values[a]['conditional']*wrong).reshape(-1,25).sum(1).tolist())
        idkl=values['identity']['summary']['original_conditional_KL_on_teacher_errors'];kkl=values['keep']['summary']['original_conditional_KL_on_teacher_errors']
        relative=1-kkl/idkl if idkl else None
        bs=bootstrap(values,wrong,qids,32 if split=='train' else 16,20261109)
        lower=bs['identity_minus_keep_conditional_KL']['CI95']
        substantial=bool(relative is not None and relative>=.5 and wrong.sum()>=30 and lower is not None and lower[0]>0)
        summaries[cohort]=dict(tasks=len(ids),query_allocations=len(q),teacher_errors=int(wrong.sum()),
            methods={a:v['summary'] for a,v in values.items()},relative_conditional_KL_reduction=relative,
            descriptive_substantial_transfer_reference=substantial,classification_Keep_minus_identity_pp=bs['accuracy_difference_pp']['keep']['mean_pp'])
        bootstrap_results[cohort]=bs
    save(run/'per_episode.json',per_episode)
    elapsed=time.monotonic()-STARTED;assert elapsed<240
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert rss<3*1024**3
    result=dict(status='completed_frozen_function_context_transfer',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        summaries=summaries,conditional_query_image_bootstrap=bootstrap_results,
        verification=dict(source_specs_exact=True,no_training_context_repeats=True,all_seen_targets_replayed=True,
                          all1536seen_function_scores_replayed=True,independent_SVD_readouts=independent_SVD,max_SVD_score_error=maxerror),
        resources=dict(CPU_wall_seconds=elapsed,CPU_cap_seconds=240,peak_RSS_bytes=rss,GPU_seconds=0,new_fits=0,new_visual_forwards=0,new_target_fits=0),
        limits=['All exposed development data; new contexts share images/classes already used to fit the matrix and common encoder.',
                'Validation16classes differ from source64classes and use a different image pool; differences do not uniquely identify class novelty as the cause.',
                'Conditional query-image intervals fix the fitted matrices, support contexts and classes, without training-seed or new-context uncertainty.',
                'No teacher repair, model selection or target-query-label fitting performed; source labels are evaluation-only.',
                'This adds no deployable method or four-domain joint-baseline gain.'],
        new_method_claim=False,major_progress_claim=False,independent_confirmation=False,goal_complete=False)
    save(run/'result.json',result)
    print(json.dumps(dict(status=result['status'],run=result['run'],summaries=summaries,resources=result['resources'])),flush=True)


if __name__=='__main__':main()
