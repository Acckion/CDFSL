"""Registered new-image source analysis; all predictors and scores freeze first."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import signal
import time

import numpy as np

from source_new_image_runtime import ROOT, read, sha, create, put, check
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal


def unit(value):
    value=value-value.mean(1,keepdims=True)
    norm=np.linalg.norm(value,axis=1,keepdims=True);assert (norm>1e-12).all()
    return value/norm


def events(good, selected, names):
    B,L,T=[good[names.index(m)] for m in ['baseline','ce_labels','Qwen']]
    cells={}
    for b in [0,1]:
        for l in [0,1]:
            for t in [0,1]:
                mask=selected&(B==b)&(L==l)&(T==t)
                cells[f'B{b}_L{l}_T{t}']=dict(n=int(mask.sum()),
                    correct={m:int((mask&good[j]).sum()) for j,m in enumerate(names)})
    pairs={}
    for left,right in [('ce_kd_real','ce_kd_self'),('ce_kd_real','ce_labels'),
                       ('ce_kd_real','ce_kd_shuffle'),('ce_kd_self','ce_labels')]:
        a,b=good[names.index(left)],good[names.index(right)]
        pairs[left+'_minus_'+right]=dict(wins=int((selected&a&~b).sum()),losses=int((selected&~a&b).sum()))
    return dict(n=int(selected.sum()),correct={m:int((selected&good[j]).sum()) for j,m in enumerate(names)},
        rescues={m:int((selected&good[j]&~B).sum()) for j,m in enumerate(names)},
        damage={m:int((selected&~good[j]&B).sum()) for j,m in enumerate(names)},cells=cells,pairs=pairs)


def pool(rows,names):
    count={m:sum(r['correct'][m] for r in rows) for m in names};n=sum(r['n'] for r in rows)
    cells={key:dict(n=sum(r['cells'][key]['n'] for r in rows),correct={m:sum(r['cells'][key]['correct'][m] for r in rows) for m in names}) for key in rows[0]['cells']}
    assert sum(v['n'] for v in cells.values())==n
    for m in names:assert sum(v['correct'][m] for v in cells.values())==count[m]
    return dict(query_allocations=n,correct=count,accuracy_percent={m:100*v/n for m,v in count.items()},
        rescues={m:sum(r['rescues'][m] for r in rows) for m in names},
        damage={m:sum(r['damage'][m] for r in rows) for m in names},cells=cells,
        pairs={key:{k:sum(r['pairs'][key][k] for r in rows) for k in ['wins','losses']} for key in rows[0]['pairs']})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args()
    run=(ROOT/args.run).resolve();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();cfg=read(run/'registration.json')['config']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300s CPU analysis cap')))
    signal.alarm(cfg['budget']['CPU_analysis_seconds'])
    reg=check(run,full=True)
    assert read(run/'state.json')['status']=='features_complete'
    frozen=read(run/'features_frozen_before_correctness.json');names=cfg['banks']
    features={}
    for m in names:
        item=frozen['banks'][m];assert sha(run/item['path'])==item['sha256']
        features[m]=np.load(run/item['path'],mmap_mode='r')
        assert features[m].shape==(4096,2048 if m=='Qwen' else 512)
    roles=read(run/'roles.json');supports=read(run/'support_draws.json')
    original=features['baseline'];prototypes=[]
    for role in roles:
        anchor=np.array(original[role['anchor_rows']],dtype=np.float64)
        anchor/=np.linalg.norm(anchor,axis=1,keepdims=True);p=anchor.mean(0)
        prototypes.append(p/np.linalg.norm(p))
    prototypes=np.array(prototypes);cos=prototypes@prototypes.T
    neighbors={c:sorted([k for k in range(16) if k!=c],key=lambda k:(-float(cos[c,k]),k))[:4] for c in range(16)}
    tasks=[]
    for t in read(run/'uniform_tasks.json'):
        for mode in ['uniform','similar']:
            cl=t['uniform_classes'] if mode=='uniform' else np.array([t['focal_class'],*neighbors[t['focal_class']]])[t['local_order']].tolist()
            ss=[supports[t['repetition']][c] for c in cl];qq=[roles[c]['query_rows'] for c in cl]
            assert cl.index(t['focal_class'])==t['focal_local']
            assert len(set(sum(ss,[])+sum(qq,[])))==1145
            if mode=='uniform':assert ss==t['uniform_support'] and qq==t['uniform_query']
            tasks.append(dict(task_id=t['task_id'],mode=mode,focal_class=t['focal_class'],
                repetition=t['repetition'],focal_local=t['focal_local'],classes=cl,support=ss,query=qq,rows=sum(ss,[])+sum(qq,[])))
    create(run/'tasks.json',tasks)
    create(run/'similar_tasks_frozen_before_correctness.json',dict(tasks_sha256=sha(run/'tasks.json'),
        anchor_only_original_CLIP=True,teacher_or_query_features_used_for_selection=False,
        neighbors=neighbors,new_query_outcomes_opened=False))
    # The larger query batch cannot alter fitted support statistics or an individual score.
    first=tasks[0];raw=np.asarray(features['baseline'][first['rows']])
    np.testing.assert_allclose(task_numpy(raw)[0],task_numpy(raw[:26])[0],atol=1e-12,rtol=0)
    create(run/'readout_smoke.json',dict(status='passed',large_query_batch_independent=True,
        known_class_prior=.2,support_only_center_RMS=True))
    scores={};solutions=0;maxerr=0.
    for t in tasks:
        for m in names:
            raw=features[m][t['rows']]
            a=task_numpy(raw);b=primal(raw);solutions+=1
            np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
            np.testing.assert_array_equal(a.argmax(1),b.argmax(1))
            maxerr=max(maxerr,float(abs(a-b).max()))
            scores[t['task_id']+'__'+t['mode']+'__'+m]=a
    assert solutions==2304
    np.savez_compressed(run/'scores.npz',**scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        score_arrays=len(scores),sha256=sha(run/'scores.npz'),new_query_outcomes_opened=False,
        target_inputs_opened=False,independent_primal_solutions=solutions,max_primal_dual_error=maxerr))
    truth=np.repeat(np.arange(5),224);rows=[]
    correct=np.zeros((2,16,224,len(names)),dtype=np.int16)
    rescue=np.zeros_like(correct);damage=np.zeros_like(correct)
    cell_membership=np.zeros((2,16,224,8),dtype=np.int16)
    cell_correct=np.zeros((2,16,224,8,len(names)),dtype=np.int16)
    for t in tasks:
        z={m:scores[t['task_id']+'__'+t['mode']+'__'+m] for m in names}
        good=np.array([z[m].argmax(1)==truth for m in names])
        mi=['uniform','similar'].index(t['mode']);c=t['focal_class'];f=t['focal_local'];sl=slice(224*f,224*(f+1))
        selected=np.zeros(1120,dtype=bool);selected[sl]=True
        focal=events(good,selected,names);full=events(good,np.ones(1120,dtype=bool),names)
        g=good[:,sl].T;B,L,T=[g[:,names.index(m)] for m in ['baseline','ce_labels','Qwen']]
        correct[mi,c]+=g;rescue[mi,c]+=g&~B[:,None];damage[mi,c]+=~g&B[:,None]
        for b in [0,1]:
            for l in [0,1]:
                for v in [0,1]:
                    j=4*b+2*l+v;mask=(B==b)&(L==l)&(T==v)
                    cell_membership[mi,c,:,j]+=mask;cell_correct[mi,c,:,j]+=mask[:,None]&g
        u={m:unit(value) for m,value in z.items()}
        rows.append(dict(task_id=t['task_id'],mode=t['mode'],focal_class=c,repetition=t['repetition'],
            full=full,focal=focal,teacher_direction_MSE={m:float(np.square(u[m]-u['Qwen']).mean()) for m in names}))
    assert np.all(cell_membership.sum(-1)==12)
    np.savez_compressed(run/'per_unique_query_image_counts.npz',correct=correct,rescue=rescue,damage=damage,
        cell_membership=cell_membership,cell_correct=cell_correct)
    # Every bootstrap draw resamples unique query identities, retaining all12contexts.
    rng=np.random.default_rng(20261112);draws=np.empty((16,4000,224),dtype=np.int16)
    samples=np.zeros((2,4000,len(names)),dtype=np.float64)
    for c in range(16):
        draws[c]=rng.integers(224,size=(4000,224),dtype=np.int16)
        for mi in range(2):samples[mi]+=correct[mi,c][draws[c]].mean(1)*(100/(16*12))
    np.savez_compressed(run/'image_bootstrap_draws.npz',draws=draws)
    real=names.index('ce_kd_real');primary={};scalar_error={}
    for ref in ['ce_kd_self','ce_labels']:
        j=names.index(ref);delta=samples[0,:,real]-samples[0,:,j]
        integer=correct[0,:,:,real]-correct[0,:,:,j]
        scalar=np.empty(4000)
        for k in range(4000):
            total=0
            for c in range(16):total+=int(np.dot(np.bincount(draws[c,k],minlength=224),integer[c].astype(np.int64)))
            scalar[k]=100*total/(16*224*12)
        np.testing.assert_allclose(delta,scalar,atol=1e-12,rtol=0)
        key='ce_kd_real_minus_'+ref
        primary[key]=dict(mean_pp=float(100*integer.mean()/12),
            conditional_image_block_descriptive_97_5CI_pp=np.quantile(delta,[.0125,.9875]).tolist())
        scalar_error[key]=float(abs(delta-scalar).max())
    class_draws=np.random.default_rng(20261113).integers(16,size=(4000,16))
    class_means=correct.mean(2)/12
    class_samples=100*class_means[:,class_draws].mean(2)
    summary={}
    for mi,mode in enumerate(['uniform','similar']):
        rr=[r for r in rows if r['mode']==mode]
        focal=pool([r['focal'] for r in rr],names);full=pool([r['full'] for r in rr],names)
        assert focal['query_allocations']==43008 and full['query_allocations']==215040
        for j,m in enumerate(names):assert int(correct[mi,:,:,j].sum())==focal['correct'][m]
        unique={}
        for b in [0,1]:
            for l in [0,1]:
                for t in [0,1]:
                    k=4*b+2*l+t;n=cell_membership[mi,:,:,k]
                    unique[f'B{b}_L{l}_T{t}']=dict(contextual_allocations=int(n.sum()),
                        unique_images_in_any_context=int((n>0).sum()),unique_images_in_all12contexts=int((n==12).sum()),
                        correct_allocations={m:int(cell_correct[mi,:,:,k,j].sum()) for j,m in enumerate(names)})
        secondary={};sensitivity={}
        for ref in ['ce_kd_self','ce_labels','ce_kd_shuffle']:
            j=names.index(ref);key='ce_kd_real_minus_'+ref
            delta=samples[mi,:,real]-samples[mi,:,j];cd=class_samples[mi,:,real]-class_samples[mi,:,j]
            secondary[key]=dict(mean_pp=float(100*(correct[mi,:,:,real]-correct[mi,:,:,j]).mean()/12),
                descriptive_image_block_CI95_pp=np.quantile(delta,[.025,.975]).tolist())
            sensitivity[key]=dict(descriptive_class_block_97_5CI_pp=np.quantile(cd,[.0125,.9875]).tolist())
        summary[mode]=dict(focal=focal,full=full,unique_query_images=3584,unique_query_cohorts=unique,
            cohort_unique_image_counts_may_overlap_across_contexts=True,
            unique_images_ever_rescued={m:int((rescue[mi,:,:,j]>0).sum()) for j,m in enumerate(names)},
            unique_images_ever_damaged={m:int((damage[mi,:,:,j]>0).sum()) for j,m in enumerate(names)},
            secondary_image_contrasts=secondary,class_sensitivity=sensitivity,
            focal_image_block_descriptive_CI95_percent={m:np.quantile(samples[mi,:,j],[.025,.975]).tolist() for j,m in enumerate(names)},
            teacher_direction_MSE={m:float(np.mean([r['teacher_direction_MSE'][m] for r in rr])) for m in names})
    interaction={}
    for ref in ['ce_kd_self','ce_labels','ce_kd_shuffle']:
        j=names.index(ref);delta=(samples[1,:,real]-samples[1,:,j])-(samples[0,:,real]-samples[0,:,j])
        point=100*((correct[1,:,:,real]-correct[1,:,:,j])-(correct[0,:,:,real]-correct[0,:,:,j])).mean()/12
        interaction['ce_kd_real_minus_'+ref]=dict(mean_pp=float(point),descriptive_image_block_CI95_pp=np.quantile(delta,[.025,.975]).tolist())
    output=dict(status='completed_registered_fixed_model_new_image_evaluation',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),primary_uniform_focal=primary,summary=summary,secondary_context_interactions=interaction,
        rows=rows,independent_primal_solutions=solutions,max_primal_dual_error=maxerr,
        primary_image_bootstrap_integer_scalar_replayed=True,scalar_replay_max_errors=scalar_error,
        CPU_seconds=time.monotonic()-started,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        new_neural_fits=0,new_target_fits=0,target_inputs_opened=False,new_method_claim=False,
        validation_classes_previously_exposed=True,new_query_images_avoid_audited_recorded_exposure=True,
        conditional_on_classes_supports_and_trained_checkpoints=True,major_progress_claim=False,goal_complete=False)
    create(run/'analysis.json',output)
    create(ROOT/'experiments/results/source_new_image_evaluation_20261024.json',{k:v for k,v in output.items() if k!='rows'})
    state=read(run/'state.json');state.update(status='analysis_complete',no_live_workers=True);put(run/'state.json',state)
    print(json.dumps(dict(status=output['status'],primary=primary,
        focal_accuracy={mode:summary[mode]['focal']['accuracy_percent'] for mode in summary},
        CPU_seconds=output['CPU_seconds']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
