"""Independent teacher, trace, replay and statistical checks for one intervention."""
import argparse
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
from run_kd_readout_replication import ROOT, read, write, sha, timer
from audit_support_negative_class_distillation import state_hash


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def audit_targets(run,m):
    cfg = m['config']
    old = read(ROOT/cfg['source_run']/'metadata.json')
    values = np.load(run/'teacher_targets.npz')
    archived = np.load(ROOT/cfg['source_run']/'teacher_targets.npz')
    largest = 0.
    count = 0
    for t in read(run/'tasks.json'):
        tid = t['task_id']
        path = ROOT/old['config']['qwen_feature_run']/'features'/(tid+'.npz')
        assert sha(path) == m['parent_hashes'][str(path)]
        with np.load(path) as z:
            features = np.array(z['V'][:25],dtype=np.float64)
        features /= np.sqrt(np.einsum('nd,nd->n',features,features))[:,None]
        scores = np.zeros((25,5))
        for k in range(5):
            held = np.arange(k,25,5)
            train = np.array([i for i in range(25) if i not in set(held)])
            assert set(train).isdisjoint(held) and np.bincount(train//5).tolist()==[4]*5
            mu = np.mean(features[train],axis=0)
            scale = np.linalg.norm(features[train]-mu)/np.sqrt(20)
            x = (features[train]-mu)/scale
            u,s,v = np.linalg.svd(x,full_matrices=False)
            w = (v.T*(s/(s*s+.8)))@u.T@(np.eye(5)[train//5]-.2)
            scores[held] = (features[held]-mu)/scale@w+.2
            count += 1
        scores -= scores.mean(1,keepdims=True)
        for c,logits in [('RAW_full',4*scores),('NORM_full',4*scores/np.maximum(np.linalg.norm(scores,axis=1,keepdims=True),1e-12))]:
            lp = logits-logits.max(1,keepdims=True)
            lp -= np.log(np.exp(lp).sum(1,keepdims=True))
            p = np.exp(lp)
            saved = values[tid+'__'+c]
            largest = max(largest,float(np.max(np.abs(p-saved))))
            np.testing.assert_allclose(p,saved,atol=3e-13,rtol=0)
            flat = np.full_like(p,0.)
            y = np.arange(25)//5
            flat[:] = ((1-saved[np.arange(25),y])/4)[:,None]
            flat[np.arange(25),y] = saved[np.arange(25),y]
            f = values[tid+'__'+c.replace('full','flat')]
            np.testing.assert_allclose(flat,f,atol=3e-16,rtol=0)
            np.testing.assert_array_equal(saved[np.arange(25),y],f[np.arange(25),y])
            for q in [saved,f]:
                assert q.shape==(25,5) and np.isfinite(q).all() and (q>0).all()
                np.testing.assert_allclose(q.sum(1),1,atol=1e-14,rtol=0)
                np.testing.assert_array_equal((.5*np.eye(5)[y]+.5*q).argmax(1),y)
        np.testing.assert_array_equal(values[tid+'__RAW_full'].argmax(1),values[tid+'__NORM_full'].argmax(1))
        for a,b in cfg['archived_conditions'].items():
            np.testing.assert_array_equal(values[tid+'__'+a],archived[tid+'__'+b])
    return dict(status='passed',tasks=72,independent_Qwen_SVD_folds=count,max_probability_error=largest,
                exact_historical_targets=True,teacher_argmax_preserved=True,flat_GT_and_mass_preserved=True,
                mixed_target_always_GT_mode=True,support_only_frozen_features=True)


def audit(run,only):
    started = time.monotonic()
    m = read(run/'metadata.json')
    cfg = m['config']
    timer(cfg['budget']['CPU_audit_max_seconds'])
    for p,h in m['source_hashes'].items():
        assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():
        assert sha(p)==h
    for p,h in m['artifact_hashes'].items():
        assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():
        assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256']
    teacher = audit_targets(run,m)
    assert teacher['independent_Qwen_SVD_folds']==360
    if only:
        assert m['status']=='registered'
        teacher.update(CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
        write(run/'teacher_audit.json',teacher)
        m['teacher_audit_sha256']=sha(run/'teacher_audit.json')
        write(run/'metadata.json',m)
        signal.setitimer(signal.ITIMER_REAL,0)
        print(json.dumps(teacher),flush=True)
        return
    assert m['status']=='completed_pending_audit'
    assert sha(run/'teacher_audit.json')==m['teacher_audit_sha256']
    assert [m['stages'][s]['completed_fits'] for s in ['smoke','replay','full']]==[4,2,144]
    assert all(m['stages'][s]['status']=='completed' for s in ['smoke','replay','full'])
    tasks = read(run/'tasks.json')
    ts = {t['task_id']:t for t in tasks}
    archive = read(run/'archived_conditions.json')
    probs = np.load(run/'teacher_targets.npz')
    output = {}
    maxhard=maxsoft=0.
    checkpoints=lossrows=0
    for stage in ['smoke','replay','full']:
        records=rows(run/(stage+'_conditions.jsonl'))
        assert len(records)==m['stages'][stage]['completed_fits']
        assert len({(r['task_id'],r['condition']) for r in records})==len(records)
        for row in records:
            tid,c=row['task_id'],row['condition']
            t=ts[tid]
            for name in ['output','adapters','trajectory']:
                assert sha(run/row[name])==row[name+'_sha256']
            assert row['initialization_seed']==t['initialization_seed'] and row['optimizer_seed']==t['optimizer_seed']
            assert row['training_support_indices']==list(range(25)) and row['frozen_parameters_exact']
            assert row['options']==t['cached']['options']
            for name in ['query_labels_passed_to_model','query_images_used_for_training','teacher_query_features_used','teacher_model_at_query_inference']:
                assert not row[name]
            states=torch.load(run/row['adapters'],map_location='cpu',weights_only=True)
            assert len(states['initial'])==len(states['trained'])==145
            assert sum(v.numel() for v in states['initial'].values())==1476608
            assert state_hash(states['initial'])==row['initial_adapters_sha256']==t['cached']['initial_adapters_sha256']
            assert state_hash(states['trained'])==row['trained_adapters_sha256']
            assert all(torch.isfinite(v).all() for v in states['trained'].values())
            checkpoints+=1
            steps=4 if stage=='smoke' else 100
            trace=read(run/row['trajectory'])
            assert row['steps']==trace['CoOp_update_steps']==len(trace['trajectory'])==steps
            assert len(trace['actual_lora_optimizer_steps'])==144 and set(trace['actual_lora_optimizer_steps'].values())=={steps}
            q=probs[tid+'__'+c]
            rng=np.random.RandomState(t['optimizer_seed'])
            for k,tr in enumerate(trace['trajectory']):
                order=rng.permutation(25)
                assert tr['step']==k and tr['support_permutation']==order.tolist()
                z=np.asarray(tr['training_logits'],float)
                lp=z-z.max(1,keepdims=True)
                lp-=np.log(np.exp(lp).sum(1,keepdims=True))
                hard=float(-lp[np.arange(25),order//5].mean())
                soft=float(-np.sum(q[order]*lp,axis=1).mean())
                maxhard=max(maxhard,abs(hard-tr['hardCE']))
                maxsoft=max(maxsoft,abs(soft-tr['softCE']))
                assert abs(hard-tr['hardCE'])<.005 and abs(soft-tr['softCE'])<1e-5
                assert abs(tr['loss']-.5*(tr['hardCE']+tr['softCE']))<1e-6
                lossrows+=25
            with np.load(run/row['output']) as z:
                assert z['logits'].shape==(25 if stage=='smoke' else 100,5)
                assert z['F'].shape==(25 if stage=='smoke' else 100,512)
                assert np.isfinite(z['logits']).all() and np.isfinite(z['F']).all()
                if stage=='full': output[tid,c]=z['logits'][25:].copy()
                if stage=='replay':
                    r=archive[tid+'__NORM_full']
                    old=torch.load(ROOT/cfg['source_run']/r['adapters'],map_location='cpu',weights_only=True)
                    for n in states['trained']:
                        torch.testing.assert_close(states['trained'][n],old['trained'][n],atol=0,rtol=0)
                    with np.load(ROOT/cfg['source_run']/r['output']) as oldz:
                        np.testing.assert_array_equal(z['logits'],oldz['logits'])
                        np.testing.assert_array_equal(z['F'],oldz['F'])
            assert row['peak_GPU_reserved_bytes']<=5*1024**3
    summary=read(run/'summary.json')
    assert [r['task_id'] for r in summary['episodes']]==[t['task_id'] for t in tasks]
    counts={}
    for rec,t in zip(summary['episodes'],tasks):
        tid=t['task_id']
        with np.load(t['cached']['output']) as z:
            zdict={'joint':z['native_logits'][25:].copy()}
        for c in cfg['archived_conditions']:
            with np.load(ROOT/cfg['source_run']/archive[tid+'__'+c]['output']) as z:
                zdict[c]=z['logits'][25:].copy()
        zdict.update({c:output[tid,c] for c in cfg['conditions']})
        correct={c:v.argmax(1)==np.repeat(np.arange(5),15) for c,v in zdict.items()}
        counts[tid]={c:int(v.sum()) for c,v in correct.items()}
        assert rec['correct']==counts[tid]
        assert rec['rescued_vs_joint']=={c:int(np.count_nonzero(~correct['joint']&v)) for c,v in correct.items()}
        assert rec['broken_vs_joint']=={c:int(np.count_nonzero(correct['joint']&~v)) for c,v in correct.items()}
    a={c:np.array([[counts[t['task_id']][c] for t in tasks if t['dataset']==d] for d in cfg['datasets']],float)*100/75 for c in summary['accuracy']}
    e=a['RAW_full']-a['NORM_full']
    f=a['RAW_flat']-a['NORM_flat']
    todo=[('accuracy',c,v,'macro',.95) for c,v in a.items()]
    todo.extend([('primary','medical_RAW_full_minus_NORM_full',e,'medical',.975),('primary','medical_effect_minus_natural_effect',e,'interaction',.975)])
    secondary={'RAW_full_minus_NORM_full':e,'RAW_flat_minus_NORM_flat':f,
               'RAW_full_minus_joint':a['RAW_full']-a['joint'],'RAW_flat_minus_joint':a['RAW_flat']-a['joint'],
               'RAW_full_minus_RAW_flat':a['RAW_full']-a['RAW_flat'],'NORM_full_minus_NORM_flat':a['NORM_full']-a['NORM_flat'],
               'full_flat_interaction_macro':e-f,'full_flat_interaction_medical':e-f}
    todo.extend(('secondary',c,v,'medical' if c.endswith('_medical') else 'macro',.95) for c,v in secondary.items())
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,size=(8000,4,18))
    for group,c,v,which,level in todo:
        resampled=np.array([np.take(v[j],draws[:,j]).mean(axis=1) for j in range(4)])
        point=v.mean(axis=1)
        if which=='medical': boot,mean=resampled[2:].mean(0),point[2:].mean()
        elif which=='interaction': boot,mean=resampled[2:].mean(0)-resampled[:2].mean(0),point[2:].mean()-point[:2].mean()
        else: boot,mean=resampled.mean(0),point.mean()
        stored=summary[group][c]
        np.testing.assert_allclose(stored['mean_pp'],mean,atol=1e-12,rtol=0)
        assert stored['interval_level']==level
        np.testing.assert_allclose(stored['CI_pp'],np.percentile(boot,[(1-level)*50,(1+level)*50]),atol=1e-12,rtol=0)
        for j,d in enumerate(cfg['datasets']):
            np.testing.assert_allclose(stored['by_dataset_pp'][d],point[j],atol=1e-12,rtol=0)
            np.testing.assert_allclose(stored['descriptive_by_dataset95'][d],np.percentile(resampled[j],[2.5,97.5]),atol=1e-12,rtol=0)
    gpu=sum(m['stages'][s]['elapsed_seconds'] for s in ['smoke','replay','full'])
    cpu=m['CPU_prepare_seconds']+read(run/'teacher_audit.json')['CPU_seconds']+m['CPU_summary_seconds']+time.monotonic()-started
    assert gpu<=cfg['budget']['GPU_total_seconds_including_smoke'] and cpu<=cfg['budget']['CPU_total_seconds']
    report=dict(status='passed',teacher=teacher,checkpoints=checkpoints,training_row_losses_replayed=lossrows,
                max_FP16_hardCE_error=maxhard,max_FP32_softCE_error=maxsoft,two_NORM100_replays_bitexact=True,
                statistics_and_counts_replayed=True,no_query_training=True,GPU_seconds=gpu,CPU_total_seconds=cpu,
                CPU_audit_seconds=time.monotonic()-started,
                peak_GPU_reserved_bytes=max(r['peak_GPU_reserved_bytes'] for s in ['smoke','replay','full'] for r in rows(run/(s+'_conditions.jsonl'))),
                command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),
                scope='Fixed development causal intervention; independent teacher/loss/checkpoint/replay/statistical audit, not full second neural rerun or independent confirmation.')
    write(run/'audit.json',report)
    m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'))
    write(run/'metadata.json',m)
    summary['status']='completed_audited'
    write(run/'summary.json',summary)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--teachers-only',action='store_true')
    args=p.parse_args()
    audit(args.run.resolve(),args.teachers_only)
