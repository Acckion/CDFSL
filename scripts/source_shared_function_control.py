"""Fixed cached-source shared-function acquisition and development utility control."""
from datetime import datetime, timezone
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
import torch
import torch.nn.functional as F
import source_shared_role_feature_control as common

ROOT=Path(__file__).resolve().parents[1]
read=common.read
save=common.save
sha=common.sha


def loss(score,target,arm):
    if arm=='CE':
        return F.cross_entropy(common.logits(score).reshape(-1,5),torch.arange(5).repeat_interleave(5).repeat(len(score)))
    return common.objective(score,target)


def normalize(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def readout(feature,task,primal=False):
    support=np.array(task['support']).reshape(-1)
    query=np.array(task['query']).reshape(-1)
    s,q=feature[support],feature[query]
    mu=s.mean(0);ss=s-mu
    sigma=np.sqrt(np.square(ss).sum(1).mean())
    ss/=sigma;qq=(q-mu)/sigma
    y=np.eye(5)[np.arange(5).repeat(5)]-.2
    if primal:
        w=np.linalg.solve(ss.T@ss+np.eye(512),ss.T@y)
        return qq@w+.2
    return qq@ss.T@np.linalg.solve(ss@ss.T+np.eye(25),y)+.2


def smoke(X,ids,m,archive):
    W=torch.eye(512,dtype=torch.float64,requires_grad=True)
    with torch.no_grad():
        identity=torch.cat([common.scores(X@W,ids[i:i+32]) for i in range(0,512,32)]).numpy()
    err=float(np.abs(identity-archive).max());assert err<1e-12
    s=common.scores(X@W,ids[:2])
    l=common.objective(s,m[:2]);g=torch.autograd.grad(l,W)[0]
    table=X.detach().clone().requires_grad_(True)
    tg=torch.autograd.grad(common.objective(common.scores(table,ids[:2]),m[:2]),table)[0]
    ge=float((g-X.T@tg).abs().max());assert ge<1e-11
    errors=[]
    for i,j in [(0,0),(19,77),(311,125)]:
        plus=W.detach().clone();minus=W.detach().clone();plus[i,j]+=1e-5;minus[i,j]-=1e-5
        fd=float((common.objective(common.scores(X@plus,ids[:2]),m[:2])-common.objective(common.scores(X@minus,ids[:2]),m[:2]))/2e-5)
        errors.append(abs(fd-float(g[i,j])))
    assert max(errors)<1e-7
    rng=np.random.default_rng(20261025);Q=np.linalg.qr(rng.normal(size=(512,512)))[0]
    with torch.no_grad():
        rotated=common.scores(X@torch.from_numpy(Q),ids[:4]).numpy()
    oe=float(np.abs(rotated-identity[:4]).max());assert oe<1e-12
    return dict(status='passed',all512identity_score_error=err,shared_function_chain_gradient_error=ge,
                finite_difference_max_error=max(errors),orthogonal_invariance_error=oe,
                support_and_query_gradients_live=True),identity


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cfg_path=ROOT/'experiments/configs/source_shared_function_control.json';cfg=read(cfg_path)
    p,b=cfg['protocol'],cfg['budget']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered480secondCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,b['CPU_total_seconds']-(time.monotonic()-STARTED))
    torch.set_num_threads(b['CPU_threads']);torch.set_num_interop_threads(1)
    torch.manual_seed(p['seed']);torch.use_deterministic_algorithms(True)
    parent=ROOT/cfg['parent_run'];ev=ROOT/cfg['evaluation_run'];lookup=ROOT/cfg['lookup_run']
    assert read(parent/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    assert read(lookup/'result.json')['strong_approximate_witness']
    base_name='raw_ce_kd_relation_preserving_repair'
    train_path=parent/f'source_{base_name}_features.npz';val_path=parent/f'features_{base_name}.npy'
    assert sha(train_path)==read(parent/f'source_{base_name}_record.json')['output_hashes'][train_path.name]
    bank=next(x for x in read(parent/'features_frozen_before_correctness.json')['banks'] if x['condition']==base_name)
    assert sha(val_path)==bank['sha256']
    images=read(parent/'source_images.json');candidate=read(ev/'candidate_images.json')
    assert not set(images['train']['class_names'])&set(candidate['class_names'])
    assert images['validation']['class_names']==candidate['class_names']
    files=[cfg_path,Path(__file__).resolve(),ROOT/'scripts/source_shared_role_feature_control.py',ROOT/cfg['literature'],
           ROOT/'docs/EXPERIMENT_RULES.md',parent/'registration.json',parent/'environment.json',
           parent/'source_schedule.npz',parent/'seen_comparison_scores.npz',parent/'scores.npz',parent/'analysis.json',
           parent/'source_images.json',parent/'features_frozen_before_correctness.json',train_path,val_path,
           ev/'tasks.json',ev/'candidate_images.json',ev/'image_bootstrap_draws.npz',ROOT/cfg['target_file'],lookup/'result.json']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_shared_function_control');run.mkdir()
    for f in [cfg_path,Path(__file__).resolve(),ROOT/cfg['literature']]:shutil.copy2(f,run/f.name)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    save(run/'registration.json',dict(status='registered_before_shared_function_fits',UTC=datetime.now(timezone.utc).isoformat(),
        pid=os.getpid(),config=cfg,input_and_code_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,torch=torch.__version__,
        environment_inherited=str(parent/'environment.json'),CPU_threads=torch.get_num_threads(),
        validation_class_disjoint_from_source=True,new_target_images_opened=False))
    print(json.dumps(dict(stage='registered',run=str(run.relative_to(ROOT)),pid=os.getpid(),CPU_cap_seconds=b['CPU_total_seconds'])),flush=True)
    with np.load(train_path) as z:X=torch.from_numpy(normalize(np.asarray(z['train'],dtype=np.float64)))
    with np.load(parent/'source_schedule.npz') as z:ids=torch.from_numpy(z['indices'].copy())
    with np.load(ROOT/cfg['target_file']) as z:
        original=z['original'].copy();qkeep=z['corrected_mass_original_relations'].copy();qshuffle=z['corrected_mass_original_relations_shuffled'].copy()
    yy=np.broadcast_to(np.eye(5)[np.arange(5).repeat(5)],(512,25,5)).copy()
    target={'keep':torch.from_numpy((yy+qkeep)/2),'shuffle':torch.from_numpy((yy+qshuffle)/2),'CE':torch.from_numpy(yy)}
    wrong=original.reshape(-1,5).argmax(1)!=yy.reshape(-1,5).argmax(1);assert int(wrong.sum())==382
    with np.load(parent/'seen_comparison_scores.npz') as z:
        archived=z[base_name].copy();R=z['raw_ce_kd_real'].copy();PS=z['raw_ce_kd_probability_shift'].copy()
    checks,identity=smoke(X,ids,target['keep'],archived);save(run/'smoke.json',checks)
    print(json.dumps(dict(stage='smoke_passed',gradient_error=checks['shared_function_chain_gradient_error'])),flush=True)
    source_scores={'identity':identity};matrices={'identity':np.eye(512)};traces={};source_metrics={}
    primal_errors={};before=time.monotonic()
    for arm in p['arms']:
        W=torch.nn.Parameter(torch.eye(512,dtype=torch.float64))
        opt=torch.optim.Adam([W],lr=p['lr'],betas=tuple(p['betas']),eps=p['eps'],weight_decay=0)
        trace=[]
        try:
            for step in range(p['updates_per_arm']):
                start=(step*p['episode_batch'])%512;sl=slice(start,start+p['episode_batch'])
                opt.zero_grad(set_to_none=True)
                value=loss(common.scores(X@W,ids[sl]),target[arm][sl],arm)
                assert torch.isfinite(value);value.backward();assert torch.isfinite(W.grad).all();opt.step()
                trace.append(float(value.detach()))
                assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<b['host_RSS_GiB']*1024**3
                if (step+1)%128==0:
                    print(json.dumps(dict(stage='shared_function_fit',arm=arm,updates=step+1,elapsed_seconds=time.monotonic()-STARTED)),flush=True)
        except BaseException as error:
            np.savez_compressed(run/f'partial_{arm}.npz',W=W.detach().numpy(),loss=np.array(trace))
            save(run/'failure.json',dict(status='stopped_without_scientific_rejection',arm=arm,updates=len(trace),error=repr(error),elapsed_seconds=time.monotonic()-STARTED))
            raise
        assert int(opt.state[W]['step'])==512
        matrices[arm]=W.detach().numpy().copy();traces[arm]=np.array(trace)
        transformed=normalize(X.numpy()@matrices[arm])
        source_scores[arm]=np.array([common.numpy_score(transformed,row.numpy()) for row in ids])
        with torch.no_grad():torch_scores=torch.cat([common.scores(torch.from_numpy(transformed),ids[i:i+32]) for i in range(0,512,32)]).numpy()
        np.testing.assert_allclose(source_scores[arm],torch_scores,atol=1e-12,rtol=0)
        primal_errors[arm]=max(float(np.abs(common.numpy_score(transformed,ids[i].numpy(),True)-source_scores[arm][i]).max()) for i in range(0,512,16))
        assert primal_errors[arm]<1e-12
        source_metrics[arm]=common.metrics(source_scores[arm],original,target['keep'].numpy(),wrong)
        np.savez_compressed(run/f'endpoint_{arm}.npz',W=matrices[arm],source_score=source_scores[arm],loss=traces[arm])
        save(run/f'endpoint_{arm}_record.json',dict(arm=arm,updates=512,sha256=sha(run/f'endpoint_{arm}.npz'),
             source_metrics=source_metrics[arm],validation_outcomes_opened=False,elapsed_seconds=time.monotonic()-STARTED))
    save(run/'all_endpoints_frozen_before_validation.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
         endpoint_sha256={a:sha(run/f'endpoint_{a}.npz') for a in p['arms']},new_target_data_opened=False))
    val=normalize(np.asarray(np.load(val_path),dtype=np.float64));assert val.shape==(4096,512)
    banks={a:normalize(val@W) for a,W in matrices.items()}
    np.savez_compressed(run/'validation_feature_banks.npz',**banks)
    tasks=[t for t in read(ev/'tasks.json') if t['mode']=='uniform'];assert len(tasks)==192
    eval_scores={};max_primal=0.
    with np.load(parent/'scores.npz') as archive:
        for n,t in enumerate(tasks):
            for arm,feature in banks.items():
                sc=readout(feature,t);eval_scores[t['task_id']+'__'+arm]=sc
                if n%24==0:max_primal=max(max_primal,float(np.abs(sc-readout(feature,t,True)).max()))
            np.testing.assert_allclose(eval_scores[t['task_id']+'__identity'],archive[t['task_id']+'__uniform__'+base_name],atol=1e-12,rtol=0)
    assert max_primal<1e-12
    np.savez_compressed(run/'validation_scores.npz',**eval_scores)
    save(run/'validation_scores_frozen_before_correctness.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'validation_scores.npz'),feature_banks_sha256=sha(run/'validation_feature_banks.npz')))
    counts=np.zeros(4096,dtype=np.int64);correct={a:np.zeros(4096,dtype=np.int64) for a in banks};per_episode=[]
    for t in tasks:
        f=t['focal_local'];query=np.array(t['query'][f]);assert len(query)==224
        counts[query]+=1
        row=dict(task_id=t['task_id'],focal_class=t['focal_class'],correct={})
        for arm in banks:
            pred=eval_scores[t['task_id']+'__'+arm][224*f:224*(f+1)].argmax(1)
            hits=pred==f;correct[arm][query]+=hits;row['correct'][arm]=int(hits.sum())
            # Independent scalar argmax accounting over the same fixed query rows.
            sc=eval_scores[t['task_id']+'__'+arm]
            assert sum(max(range(5),key=lambda c:float(sc[224*f+j,c]))==f for j in range(224))==row['correct'][arm]
        per_episode.append(row)
    assert int(counts.sum())==43008 and int((counts>0).sum())==3584
    assert np.all(counts[counts>0]==12)
    accuracy={a:100*float(v.sum())/43008 for a,v in correct.items()}
    image_rates={a:(v.reshape(16,256)[:,32:]/counts.reshape(16,256)[:,32:]) for a,v in correct.items()}
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    assert draws.shape==(16,4000,224)
    paired={}
    for other in ['identity','CE','shuffle']:
        delta=image_rates['keep']-image_rates[other]
        boot=np.zeros(4000)
        for c in range(16):boot+=delta[c][draws[c]].mean(1)/16
        boot*=100
        for k in range(8):
            scalar=100*math.fsum(math.fsum(float(delta[c,j]) for j in draws[c,k])/224 for c in range(16))/16
            assert abs(scalar-boot[k])<1e-12
        paired['keep_minus_'+other]=dict(mean_pp=accuracy['keep']-accuracy[other],CI95_pp=np.quantile(boot,[.025,.975]).tolist(),
           rescued=int(np.maximum(correct['keep']-correct[other],0).sum()),damaged=int(np.maximum(correct[other]-correct['keep'],0).sum()),
           rescue_damage_scope='Differences in per-image correct-context counts, not paired per-allocation transition counts')
    rm=common.metrics(R,original,target['keep'].numpy(),wrong)['original_conditional_KL_on_teacher_errors']
    pm=common.metrics(PS,original,target['keep'].numpy(),wrong)['original_conditional_KL_on_teacher_errors']
    ss=source_metrics['keep'];restored=(pm-ss['original_conditional_KL_on_teacher_errors'])/(pm-rm)
    strong=bool(ss['original_conditional_KL_on_teacher_errors']<=.1 and restored>=.5 and ss['copied_original_teacher_errors']<=8 and ss['mean_effective_target_KL']<=.01)
    prioritize=bool(strong and all(paired['keep_minus_'+x]['mean_pp']>=.10 and paired['keep_minus_'+x]['CI95_pp'][0]>0 for x in ['CE','shuffle']))
    elapsed=time.monotonic()-STARTED;assert elapsed<480
    np.savez_compressed(run/'per_image_validation_counts.npz',counts=counts,**correct)
    save(run/'per_episode_validation.json',per_episode)
    result=dict(status='completed_and_verified_shared_function_control',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        smoke=checks,source_metrics=source_metrics,fraction_of_PS_excess_conditional_KL_reversed=float(restored),
        strong_source_acquisition=strong,validation_focal_accuracy_percent=accuracy,paired_development_image_CI=paired,
        registered_target_comparison_prioritization=prioritize,
        checks=dict(source_numpy_dual_readouts=1536,source_numpy_primal_readouts=96,validation_dual_readouts=768,
                    validation_primal_readouts=32,all192identity_archive_replays=True,validation_max_primal_score_error=max_primal,
                    source_max_primal_score_errors=primal_errors,all_three_endpoints_frozen_before_validation=True,
                    all_scores_frozen_before_correctness=True,independent_scalar_focal_predictions=172032,scalar_bootstrap_replays=24),
        resources=dict(CPU_wall_seconds=elapsed,CPU_cap_seconds=480,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                       GPU_seconds=0,new_cached_linear_fits=3,new_encoder_fits=0,new_visual_forwards=0,new_target_fits=0),
        limits=['Exposed source-validation classes and conditional image intervals, one training seed; not independent confirmation.',
                'Shared linear metric is an existing diagnostic, not new information or a novel teacher method.',
                'Common encoder initialization already received real Keep teacher supervision; only incremental effects of these fixed follow-up fits are estimated.',
                'No target joint CoOp+LoRA classification, nonlinear impossibility, optimizer incapacity or unique causal explanation established.'],
        new_method_claim=False,major_progress_claim=False,goal_complete=False)
    save(run/'result.json',result)
    save(run/'completed_research_unit_receipt.json',dict(status='completed_and_curated',result_sha256=sha(run/'result.json'),
         CPU_seconds=elapsed,GPU_seconds=0,no_live_workers_after_exit=True))
    print(json.dumps({k:v for k,v in result.items() if k in ['status','run','strong_source_acquisition','validation_focal_accuracy_percent','registered_target_comparison_prioritization','resources']}),flush=True)


if __name__=='__main__':main()
