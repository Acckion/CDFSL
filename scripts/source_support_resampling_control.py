"""Fixed-budget source support coverage intervention with matched controls."""
from datetime import datetime,timezone
import json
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
import source_shared_function_control as legacy
import source_function_context_transfer as context
import source_shared_role_feature_control as common

ROOT=Path(__file__).resolve().parents[1]
read,save,sha=common.read,common.save,common.sha


def signature(row):
    s=row[:25].reshape(5,5);q=row[25:].reshape(5,5)
    return tuple(sorted((int(a[0]//32),tuple(sorted(a.tolist())),tuple(sorted(b.tolist()))) for a,b in zip(s,q)))


def prepare_fresh(run,old,classes,permutations,T,held,cfg):
    rng=np.random.default_rng(cfg['protocol']['support_resampling_seed'])
    ids=np.broadcast_to(old,(32,512,50)).copy();real=np.empty((32,512,25,5),dtype=np.float64)
    shuffle=np.empty_like(real)
    np.testing.assert_array_equal(permutations//5,np.broadcast_to(np.arange(25)//5,(512,25)))
    held_keys={signature(row) for row in held};old_keys={signature(row) for row in old}
    collisions=0
    for cycle in range(32):
        for i,(row,cl) in enumerate(zip(old,classes)):
            for j,c in enumerate(cl):
                query=row[25+5*j:25+5*(j+1)]
                pool=np.setdiff1d(np.arange(32*c,32*(c+1)),query)
                assert len(pool)==27
                ids[cycle,i,5*j:5*(j+1)]=rng.choice(pool,5,replace=False)
            new=ids[cycle,i]
            assert len(set(new.tolist()))==50
            assert signature(new) not in held_keys
            collisions+=int(signature(new) in old_keys)
            q,m=context.teacher_target(context.head(T,new))
            real[cycle,i]=m
            # Same-class donors have identical onehot labels; gather the full
            # effective target directly, avoiding a round-trip subtraction.
            shuffle[cycle,i]=m[permutations[i]]
        if (cycle+1)%8==0:print(json.dumps(dict(stage='teacher_context_cache',cycles=cycle+1,planned=32,elapsed_seconds=time.monotonic()-STARTED)),flush=True)
    np.testing.assert_array_equal(ids[:,:,25:],np.broadcast_to(old[:,25:],(32,512,25)))
    np.testing.assert_array_equal(ids//32,np.broadcast_to(old//32,(32,512,50)))
    assert collisions==0
    np.savez_compressed(run/'fresh_context_training.npz',indices=ids,real_effective=real,shuffle_effective=shuffle,
                        original_query_donors=permutations,classes=classes)
    save(run/'fresh_contexts_frozen_before_fit.json',dict(sha256=sha(run/'fresh_context_training.npz'),
         episodes=16384,same_query_and_class_schedule=True,source_images=2048,
         exact_original_context_collisions=collisions,exact_held_context_collisions=0))
    return torch.from_numpy(ids.reshape(-1,50)),{'keep':torch.from_numpy(real.reshape(-1,25,5)),
               'shuffle':torch.from_numpy(shuffle.reshape(-1,25,5))}


def fit(X,ids,targets,arm,run,name,cfg,reference=None,steps=512):
    W=torch.nn.Parameter(torch.eye(512,dtype=torch.float64))
    opt=torch.optim.Adam([W],lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0)
    traces=[]
    try:
        for step in range(steps):
            start=(step*32)%len(ids);sl=slice(start,start+32)
            opt.zero_grad(set_to_none=True)
            target=None if arm=='CE' else targets[arm][sl]
            value=legacy.loss(common.scores(X@W,ids[sl]),target,arm)
            assert torch.isfinite(value);value.backward();assert torch.isfinite(W.grad).all();opt.step()
            traces.append(float(value.detach()))
            assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<3*1024**3
            if reference is not None:assert traces[-1]==float(reference[step]),(name,step,traces[-1],reference[step])
            if steps>2 and (step+1)%128==0:
                print(json.dumps(dict(stage='matrix_fit',condition=name,updates=step+1,planned=steps,elapsed_seconds=time.monotonic()-STARTED)),flush=True)
    except BaseException as error:
        np.savez_compressed(run/f'partial_{name}.npz',W=W.detach().numpy(),loss=np.array(traces))
        save(run/f'failure_{name}.json',dict(error=repr(error),updates=len(traces),scientific_rejection=False))
        raise
    assert int(opt.state[W]['step'])==steps
    return W.detach().numpy().copy(),np.array(traces)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cp=ROOT/'experiments/configs/source_support_resampling_control.json';cfg=read(cp)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered450secondmainCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,450-(time.monotonic()-STARTED))
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(20261025);torch.use_deterministic_algorithms(True)
    fr=ROOT/cfg['function_run'];base=ROOT/cfg['feature_run'];tr=ROOT/cfg['teacher_run'];hr=ROOT/cfg['held_support_run'];ev=ROOT/cfg['evaluation_run']
    assert read(fr/'curation.json')['status']==read(hr/'curation.json')['status']=='independently_curated'
    assert read(base/'source_images.json')==read(tr/'source_images.json')
    original_inputs=read(fr/'registration.json')['input_and_code_sha256']
    feature_path=base/'source_raw_ce_kd_relation_preserving_repair_features.npz'
    val_path=base/'features_raw_ce_kd_relation_preserving_repair.npy';teacher_path=tr/'source_qwen_features.npz'
    for path in [feature_path,val_path]:assert sha(path)==original_inputs[str(path.relative_to(ROOT))]
    assert sha(teacher_path)==read(tr/'metadata.json')['feature_sha256']
    files=[cp,Path(__file__).resolve(),ROOT/cfg['literature_scope'],ROOT/'docs/EXPERIMENT_RULES.md',
        ROOT/'scripts/source_shared_function_control.py',ROOT/'scripts/source_shared_role_feature_control.py',ROOT/'scripts/source_function_context_transfer.py',
        fr/'registration.json',fr/'result.json',fr/'curation.json',fr/'validation_scores.npz',
        base/'registration.json',base/'environment.json',base/'source_images.json',base/'source_schedule.npz',feature_path,val_path,
        teacher_path,tr/'metadata.json',ROOT/cfg['target_file'],hr/'matched_assignments.npz',hr/'frozen_arrays.npz',hr/'curation.json',
        ev/'tasks.json',ev/'candidate_images.json',ev/'image_bootstrap_draws.npz']+[fr/f'endpoint_{a}.npz' for a in ['keep','shuffle','CE']]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_support_resampling_control');run.mkdir()
    for f in [cp,Path(__file__).resolve(),ROOT/cfg['literature_scope']]:shutil.copy2(f,run/f.name)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    save(run/'registration.json',dict(status='registered_before_resampling_training_outputs',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,pid=os.getpid(),input_and_code_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],
        python=sys.version,numpy=np.__version__,torch=torch.__version__,CPU_threads=torch.get_num_threads(),
        CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],environment_inherited=str(base/'environment.json'),
        new_target_or_source_test_data=False))
    print(json.dumps(dict(stage='registered',run=str(run.relative_to(ROOT)),pid=os.getpid(),CPU_total_cap_seconds=480)),flush=True)
    with np.load(feature_path) as z:X=torch.from_numpy(legacy.normalize(np.asarray(z['train'],dtype=np.float64)))
    with np.load(teacher_path) as z:T=np.asarray(z['train_V'],dtype=np.float64)
    with np.load(base/'source_schedule.npz') as z:old=z['indices'].copy();classes=z['classes'].copy();donors=z['permutations'].copy()
    with np.load(hr/'matched_assignments.npz') as z:held=z['replaced'].copy();np.testing.assert_array_equal(z['original'],old)
    with np.load(ROOT/cfg['target_file']) as z:q=z['original'].copy();qk=z['corrected_mass_original_relations'].copy();qs=z['corrected_mass_original_relations_shuffled'].copy()
    labels=np.broadcast_to(np.eye(5)[np.arange(5).repeat(5)],(512,25,5)).copy()
    fixed_targets={'keep':torch.from_numpy((labels+qk)/2),'shuffle':torch.from_numpy((labels+qs)/2)}
    fixed_ids=torch.from_numpy(old)
    with np.load(base/'seen_comparison_scores.npz') as z:identity=z['raw_ce_kd_relation_preserving_repair'].copy()
    checks,_=legacy.smoke(X,fixed_ids,fixed_targets['keep'],identity)
    for i in range(8):np.testing.assert_allclose(context.teacher_target(context.head(T,old[i]))[0],q[i],atol=1e-14,rtol=0)
    for arm in ['keep','shuffle','CE']:
        with np.load(fr/f'endpoint_{arm}.npz') as z:reference=z['loss'].copy()
        fit(X,fixed_ids,fixed_targets,arm,run,'smoke_'+arm,cfg,reference=reference,steps=2)
    save(run/'smoke.json',dict(status='passed',inherited_checks=checks,three_fixed_two_step_losses_bitexact=True,teacher_target_replay8=True))
    fresh_ids,fresh_targets=prepare_fresh(run,old,classes,donors,T,held,cfg)
    matrices={'identity':np.eye(512)}
    for condition in cfg['protocol']['conditions']:
        mode,arm=condition.split('_',1)
        references=None;oldW=None
        if mode=='fixed':
            with np.load(fr/f'endpoint_{arm}.npz') as z:references=z['loss'].copy();oldW=z['W'].copy()
        W,trace=fit(X,fixed_ids if mode=='fixed' else fresh_ids,fixed_targets if mode=='fixed' else fresh_targets,
                    arm,run,condition,cfg,reference=references)
        if oldW is not None:np.testing.assert_array_equal(W,oldW)
        matrices[condition]=W
        np.savez_compressed(run/f'endpoint_{condition}.npz',W=W,loss=trace)
        save(run/f'endpoint_{condition}_record.json',dict(condition=condition,updates=512,sha256=sha(run/f'endpoint_{condition}.npz'),
             fixed_weight_and_full_trace_bitexact=mode=='fixed',classification_outcomes_opened=False,elapsed_seconds=time.monotonic()-STARTED))
    save(run/'all_six_endpoints_frozen_before_evaluation.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
       endpoint_sha256={a:sha(run/f'endpoint_{a}.npz') for a in cfg['protocol']['conditions']},no_validation_selection=True))
    # Source and held-support scores share the same targets across all models.
    source_banks={a:legacy.normalize(X.numpy()@W) for a,W in matrices.items()};source_scores={};primal_error=0.
    for cohort,ids in [('seen',old),('held',held)]:
        for a,bank in source_banks.items():
            sc=np.array([common.numpy_score(bank,row) for row in ids]);source_scores[cohort+'__'+a]=sc
            for i in range(0,512,64):
                primal_error=max(primal_error,float(np.abs(common.numpy_score(bank,ids[i],True)-sc[i]).max()))
    assert primal_error<1e-12
    np.savez_compressed(run/'source_scores.npz',**source_scores)
    val=legacy.normalize(np.asarray(np.load(val_path),dtype=np.float64));banks={a:legacy.normalize(val@W) for a,W in matrices.items()}
    tasks=[t for t in read(ev/'tasks.json') if t['mode']=='uniform'];assert len(tasks)==192
    vs={};val_primal_error=0.
    with np.load(fr/'validation_scores.npz') as archive:
        for i,t in enumerate(tasks):
            for a,bank in banks.items():
                sc=legacy.readout(bank,t);vs[t['task_id']+'__'+a]=sc
                if i%24==0:val_primal_error=max(val_primal_error,float(np.abs(sc-legacy.readout(bank,t,True)).max()))
                oldname='identity' if a=='identity' else (a[6:] if a.startswith('fixed_') else None)
                if oldname:np.testing.assert_array_equal(sc,archive[t['task_id']+'__'+oldname])
    assert val_primal_error<1e-12
    np.savez_compressed(run/'validation_scores.npz',**vs)
    save(run/'all_scores_frozen_before_summaries.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        source_scores_sha256=sha(run/'source_scores.npz'),validation_scores_sha256=sha(run/'validation_scores.npz')))
    wrong=q.reshape(-1,5).argmax(1)!=labels.reshape(-1,5).argmax(1);assert wrong.sum()==382
    with np.load(hr/'frozen_arrays.npz') as z:hq=z['replaced__q'].copy();hm=z['replaced__m'].copy()
    source_summary={};conditional={}
    for cohort,qq,mm in [('seen',q.reshape(-1,5),fixed_targets['keep'].numpy().reshape(-1,5)),('held',hq,hm)]:
        _,dynamic_wrong,value=context.measure({a:source_scores[cohort+'__'+a].reshape(-1,5) for a in matrices},qq,mm)
        source_summary[cohort]={a:dict(**v['summary'],conditional_KL_on_fixed382=float(v['conditional'][wrong].mean())) for a,v in value.items()}
        conditional[cohort]=value
    delta=conditional['held']['fixed_keep']['conditional']-conditional['held']['resampled_keep']['conditional']
    image=old[:,25:].reshape(-1);num=np.bincount(image,weights=delta*wrong,minlength=2048);den=np.bincount(image,weights=wrong,minlength=2048)
    rng=np.random.default_rng(20261113);bn=np.zeros(4000);bd=np.zeros(4000)
    for c in range(64):
        draw=rng.integers(0,32,(4000,32))+32*c;bn+=num[draw].sum(1);bd+=den[draw].sum(1)
    assert np.all(bd>0);fci=np.quantile(bn/bd,[.025,.975]).tolist();fmean=float(delta[wrong].mean())
    fidelity=dict(fixed_minus_resampled_Keep_KL=fmean,conditional_query_image_CI95=fci,teacher_error_rows=382,
                  meaningful_repair=bool(fmean>=.05 and fci[0]>0))
    correct={a:np.zeros(4096,dtype=np.int64) for a in matrices};counts=np.zeros(4096,dtype=np.int64);per_episode=[]
    for t in tasks:
        f=t['focal_local'];images=np.array(t['query'][f]);counts[images]+=1;row=dict(task_id=t['task_id'],correct={})
        for a in matrices:
            good=vs[t['task_id']+'__'+a][224*f:224*(f+1)].argmax(1)==f
            correct[a][images]+=good;row['correct'][a]=int(good.sum())
        per_episode.append(row)
    assert counts.sum()==43008 and np.all(counts[counts>0]==12)
    accuracy={a:100*float(v.sum())/43008 for a,v in correct.items()}
    contrasts={
      'resampled_keep_minus_fixed_keep':{'resampled_keep':1,'fixed_keep':-1},
      'resampled_keep_minus_identity':{'resampled_keep':1,'identity':-1},
      'resampled_keep_minus_resampled_CE':{'resampled_keep':1,'resampled_CE':-1},
      'resampled_keep_minus_resampled_shuffle':{'resampled_keep':1,'resampled_shuffle':-1},
      'resampling_Keep_minus_CE_interaction':{'resampled_keep':1,'fixed_keep':-1,'resampled_CE':-1,'fixed_CE':1},
      'resampling_Keep_minus_shuffle_interaction':{'resampled_keep':1,'fixed_keep':-1,'resampled_shuffle':-1,'fixed_shuffle':1}}
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    paired={}
    for name,coefficients in contrasts.items():
        dd=sum(k*correct[a] for a,k in coefficients.items()).reshape(16,256)[:,32:];boot=np.zeros(4000)
        for c in range(16):boot+=100*dd[c][draws[c]].sum(1)/43008
        paired[name]=dict(mean_pp=100*float(dd.sum())/43008,conditional_image_CI95_pp=np.quantile(boot,[.025,.975]).tolist())
    prioritize=bool(fidelity['meaningful_repair'] and paired['resampled_keep_minus_identity']['mean_pp']>=.1 and
          all(paired[k]['conditional_image_CI95_pp'][0]>0 for k in ['resampled_keep_minus_identity','resampled_keep_minus_resampled_CE','resampled_keep_minus_resampled_shuffle']))
    save(run/'per_episode_validation.json',per_episode)
    np.savez_compressed(run/'per_image_counts.npz',counts=counts,**correct)
    save(run/'contrast_coefficients.json',contrasts)
    elapsed=time.monotonic()-STARTED;assert elapsed<450
    result=dict(status='completed_source_support_resampling_control',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
       source_summary=source_summary,held_support_fidelity=fidelity,validation_accuracy_percent=accuracy,paired_accuracy=paired,
       target_comparison_prioritization_reference=prioritize,
       verification=dict(three_fixed_traces_and_final_weights_bitexact=True,source_dual_readouts=7168,source_primal_readouts=112,
          validation_dual_readouts=1344,validation_primal_readouts=56,max_source_primal_error=primal_error,max_validation_primal_error=val_primal_error,
          all768legacy_validation_score_arrays_bitexact=True,all_six_models_and_scores_frozen_before_summaries=True),
       resources=dict(CPU_wall_seconds=elapsed,CPU_total_cap_seconds=480,CPU_main_cap_seconds=450,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
          GPU_seconds=0,cached_matrix_fits=6,replay_fits=3,new_scientific_fits=3,new_encoder_fits=0,new_visual_forwards=0,new_target_fits=0),
       limitations=['Exposed development images/classes,one seed,shared matrix after a common real-Keep-trained source encoder;no independent confirmation.',
          'Support draws change contextual teacher targets and source sample reuse,while image pool/query/class schedule/update budget stay fixed.',
          'Image-bootstrap intervals condition on fitted models,classes andsupport contexts;no seed/context-population uncertainty.',
          'Resampling/linear metrics are established. Repairing the current fixed-cache limitation is not a novelCDFSLmethod or four-target joint-baseline gain.'],
       new_method_claim=False,independent_confirmation=False,major_progress_claim=False,goal_complete=False)
    save(run/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k in ['status','run','held_support_fidelity','validation_accuracy_percent','target_comparison_prioritization_reference','resources']}),flush=True)


if __name__=='__main__':main()
