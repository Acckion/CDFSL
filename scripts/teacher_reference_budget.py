"""Fixed-query reference-budget intervention; all visual/model caches are reused."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import unit, unit_logit, probability, hwm

CONFIG = ROOT / 'experiments/configs/teacher_reference_budget.json'


def head(ref, labels, query, convention):
    mu = ref.mean(0)
    c = ref - mu
    scale2 = np.mean(np.sum(c*c, axis=1))
    shot = len(ref)//5
    penalty = .8 * scale2 * (shot/4 if convention == 'fixed_mean_penalty' else 1)
    w = np.linalg.solve(c@c.T + penalty*np.eye(len(ref)), np.eye(5)[labels]-.2)
    return 4*((query-mu)@c.T)@w+.8


def svd_head(ref, labels, query, convention):
    mu = ref.mean(0); c = ref-mu
    u,s,vh = np.linalg.svd(c, full_matrices=False)
    penalty = .8*np.mean(np.sum(c*c,axis=1))*(len(ref)/20 if convention == 'fixed_mean_penalty' else 1)
    weights = (vh.T*(s/(s*s+penalty)))@u.T@(np.eye(5)[labels]-.2)
    return 4*(query-mu)@weights+.8


def sampling(pool_size, source, task_index, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed,int(source),task_index]))
    a = np.tile(rng.permutation(5),(5,1))
    extra = np.array([rng.permutation(np.arange(5,pool_size)) for _ in range(5)])
    return np.array([np.concatenate([np.roll(a,-o,axis=1),np.roll(extra,-o,axis=1)],axis=1) for o in range(5)])


def build_data(cfg):
    """No outcome selection: immutable registrations define A, extra references and Q."""
    src = ROOT/cfg['source_native_run']; sf=ROOT/cfg['source_feature_run']
    cr=ROOT/cfg['source_cohort_run']; tf=ROOT/cfg['target_feature_run']
    tc=ROOT/cfg['target_context_run']; ti=ROOT/cfg['target_independent_run']; orig=ROOT/cfg['origin_run']
    for p in [src,sf,cr,tf,ti,orig]: assert read(p/'audit.json')['status']=='passed'
    assert read(tc/'independent_audit.json')['status']=='passed'
    cohorts=read(cr/'cohorts.json')['validation']; source_tasks=read(src/'tasks.json')
    with np.load(sf/'source_qwen_features.npz') as z: source_v=unit(z['validation_V'])
    with np.load(ti/'complete_features.npz') as z: extra_v=z['V'].copy()
    extra_keys=read(ti/'inventory.json')['wanted_keys']; extra_lookup=dict(zip(extra_keys,extra_v))
    with np.load(orig/'predictions.npz') as z: old={k:z[k] for k in z.files}
    records=[]; features={}; inputs=[]
    for i,t in enumerate(source_tasks):
        a=np.array(t['rows'][:25]).reshape(5,5); q=t['rows'][25:]; classes=(a[:,0]//16).tolist()
        rows=[]
        for c,aa in zip(classes,a):
            ex=sorted(set(cohorts['eligible'][c])-set(q)-set(aa.tolist()))
            assert len(ex)==2 and not(set(ex)&set(cohorts['anchors'][c]))
            rows += aa.tolist()+ex
        assert len(set(rows+q))==60 and len(rows)==35
        k='source__'+t['task_id']; features[k]=source_v[rows+q]
        records.append(dict(key=k,task_id=t['task_id'],dataset='miniImageNet validation',source=True,focal_class=t['focal_class'],mode=t['mode'],
            pool_size=7,reference_keys=[f'miniImageNet:validation:{r}' for r in rows],query_keys=[f'miniImageNet:validation:{r}' for r in q],
            source_rows=rows+q,counts=cfg['reference_counts_common'],orders=sampling(7,True,i,cfg['seed']).tolist()))
    target_tasks=read(tc/'tasks.json'); feature_tasks={t['task_id']:t for t in read(tf/'tasks.json')}
    for i,t in enumerate(target_tasks):
        k='target__'+t['task_id']; base=feature_tasks[t['task_id']]; allkeys=t['all_image_keys']
        assert allkeys[:25]==base['image_keys'][:25] and allkeys[75:]==base['image_keys'][25:]
        p=tf/'features'/(t['task_id']+'.npz'); inputs.append(p)
        with np.load(p) as z: lookup=dict(zip(base['image_keys'],z['V']))
        for key in allkeys[25:75]: lookup[key]=extra_lookup[key]
        rows=[allkeys[offset+c*5+j] for c in range(5) for offset in [0,25,50] for j in range(5)]
        assert len(set(rows+allkeys[75:]))==150
        features[k]=unit(np.stack([lookup[key] for key in rows+allkeys[75:]]))
        records.append(dict(key=k,task_id=t['task_id'],dataset=t['dataset'],source=False,focal_class=None,mode=None,pool_size=15,
            reference_keys=rows,query_keys=allkeys[75:],counts=cfg['reference_counts_common']+cfg['reference_counts_target_extension'],
            orders=sampling(15,False,i,cfg['seed']).tolist()))
    assert len(records)==40
    paths=[src/'tasks.json',src/'audit.json',sf/'source_qwen_features.npz',sf/'metadata.json',sf/'audit.json',cr/'cohorts.json',cr/'audit.json',
        tc/'tasks.json',tc/'independent_audit.json',tf/'tasks.json',tf/'feature_records.json',tf/'metadata.json',tf/'audit.json',ti/'complete_features.npz',ti/'inventory.json',ti/'images.json',ti/'audit.json',
        orig/'predictions.npz',orig/'summary.json',orig/'registration.json',orig/'audit.json',ROOT/'experiments/runs/20261019T172632_492944Z_source_teacher_mapping/source_images.json']+inputs
    return records,features,old,paths


def prepare():
    start=time.monotonic(); cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    tasks,features,old,inputs=build_data(cfg)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_reference_budget');run.mkdir();(run/'source').mkdir()
    sources=[Path(__file__),ROOT/'scripts/audit_teacher_reference_budget.py',CONFIG,ROOT/cfg['literature'],ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/teacher_reference_span.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources: shutil.copy2(p,run/'source'/p.name)
    prior_failure=ROOT/'experiments/runtime/teacher_reference_budget_prepare_failure_20261023.json'
    if prior_failure.exists(): shutil.copy2(prior_failure,run/prior_failure.name)
    write(run/'registration.json',dict(status='registered_before_new_reference_heads',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        source_hashes={str(p):sha(p) for p in sources},input_hashes={str(p):sha(p) for p in inputs},command=[sys.executable,*sys.argv],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        extra_target_reference_labels_diagnostic_only=True,old_development=True,query_labels_for_fitting=False,query_features_for_fitting=False))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    write(run/'tasks.json',tasks)
    rng=np.random.default_rng(cfg['seed']); x=unit(rng.normal(size=(40,17)));errors=[]
    for shot in [1,2,4,7]:
        for convention in cfg['ridge_controls']:
            labels=np.repeat(np.arange(5),shot); ref=x[:5*shot];query=x[35:]
            e=float(np.max(abs(head(ref,labels,query,convention)-svd_head(ref,labels,query,convention))));assert e<1e-10;errors.append(e)
    for t in [tasks[0],tasks[-1]]:
        x=features[t['key']];ids=(np.arange(5)[:,None]*t['pool_size']+np.array(t['orders'])[0,:,:4]).ravel()
        e=float(np.max(abs(head(x[ids],np.repeat(np.arange(5),4),x[5*t['pool_size']:],'fixed_sum_penalty')-svd_head(x[ids],np.repeat(np.arange(5),4),x[5*t['pool_size']:],'fixed_sum_penalty'))));assert e<1e-10;errors.append(e)
    write(run/'smoke.json',dict(status='passed',max_SVD_error=max(errors),synthetic_heads=8,real_heads=2,source_tasks=32,target_tasks=8,source_pool=7,target_pool=15,GPU_seconds=0))
    write(run/'prepare_execution.json',dict(command=[sys.executable,*sys.argv],CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm()))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)))


def fit(run):
    start=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];timer(cfg['budget']['CPU_fit_seconds'])
    assert reg['source_hashes']=={p:sha(p) for p in reg['source_hashes']}
    assert reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']}
    tasks,features,old,_=build_data(cfg); assert tasks==read(run/'tasks.json');bank={};replays=[];fits=0
    for t in tasks:
        k=t['key'];x=features[k];nref=5*t['pool_size'];q=x[nref:];orders=np.array(t['orders'])
        bank[k+'__joint']=old[k+'__scores_joint'];bank[k+'__prior']=old[k+'__ridge'];bank[k+'__old_teacher']=old[k+'__teacher_probability']
        for conv in cfg['ridge_controls']:
            for n in t['counts']:
                scores=[]
                for order in orders:
                    ids=(np.arange(5)[:,None]*t['pool_size']+order[:,:n]).ravel()
                    assert len(set(ids.tolist()))==5*n and np.all(ids<nref)
                    scores.append(head(x[ids],np.repeat(np.arange(5),n),q,conv));fits+=1
                bank[k+'__'+conv+'__n'+str(n)]=np.array(scores)
        p=probability(bank[k+'__fixed_sum_penalty__n4']).mean(0)
        error=float(np.max(abs(p-bank[k+'__old_teacher'])));assert error<1e-10
        a=bank[k+'__joint'].argmax(1);b=(unit_logit(bank[k+'__joint'])+unit_logit(np.log(p))).argmax(1)
        np.testing.assert_array_equal(b,old[k+'__joint_teacher']);np.testing.assert_array_equal(a,old[k+'__joint'])
        replays.append(dict(key=k,probability_max_error=error,legacy_actions_exact=True))
    np.savez_compressed(run/'scores.npz',**bank)
    assert reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']}
    assert hwm()<cfg['budget']['host_memory_MiB']*1024**2
    write(run/'predictions_frozen_before_outcome_accounting.json',dict(UTC=datetime.now(timezone.utc).isoformat(),scores_sha256=sha(run/'scores.npz'),tasks_sha256=sha(run/'tasks.json'),
        legacy_replays=replays,command=[sys.executable,*sys.argv],CPU_wall_seconds=time.monotonic()-start,new_ridge_heads=fits,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_visual_forwards=0,new_neural_fits=0))
    signal.setitimer(signal.ITIMER_REAL,0);print(dict(run=str(run.relative_to(ROOT)),heads=fits,replay_max_error=max(r['probability_max_error'] for r in replays)))


def count(a,b,y):
    return dict(n=len(y),base_correct=int((a==y).sum()),correct=int((b==y).sum()),rescues=int(((a!=y)&(b==y)).sum()),breaks=int(((a==y)&(b!=y)).sum()),changes=int((a!=b).sum()))


def task_result(t,bank,cfg):
    k=t['key'];nq=len(t['query_keys']);y=np.repeat(np.arange(5),nq//5);j=bank[k+'__joint'];a=j.argmax(1)
    old=bank[k+'__old_teacher'];old_f=(unit_logit(j)+unit_logit(np.log(old))).argmax(1)
    result=dict(key=k,dataset=t['dataset'],source=t['source'],focal_class=t['focal_class'],mode=t['mode'],nq=nq,
        joint_correct=int((a==y).sum()),old_teacher_correct=int((old.argmax(1)==y).sum()),old_fusion=count(a,old_f,y),conditions={})
    for conv in cfg['ridge_controls']:
        result['conditions'][conv]={}
        four=bank[k+'__'+conv+'__n4'].argmax(-1); unanimous=(four==four[0]).all(0);uw=unanimous&(four[0]!=y)
        fives=bank[k+'__'+conv+'__n5'];fivet=fives.argmax(-1);fivef=(unit_logit(j)[None]+unit_logit(fives)).argmax(-1)
        for n in t['counts']:
            logits=bank[k+'__'+conv+'__n'+str(n)];tp=logits.argmax(-1);fp=(unit_logit(j)[None]+unit_logit(logits)).argmax(-1)
            v=dict(teacher_correct_by_order=[int((p==y).sum()) for p in tp],fusion_by_order=[count(a,p,y) for p in fp],
                teacher_changes_vs_five=[count(fivet[o],tp[o],y) for o in range(5)],fusion_changes_vs_five=[count(fivef[o],fp[o],y) for o in range(5)],
                teacher_disagreement_queries=int((tp!=tp[0]).any(0).sum()),four_unanimous_wrong_n=int(uw.sum()),
                four_unanimous_wrong_repaired_by_order=[int((uw&(p==y)).sum()) for p in tp],four_unanimous_n=int(unanimous.sum()))
            result['conditions'][conv][str(n)]=v
    return result


def summarize(rows,cfg):
    groups={}
    for name in ['source',*cfg['datasets'],'target_all']:
        rr=[r for r in rows if (r['source'] if name=='source' else not r['source'] if name=='target_all' else r['dataset']==name)]
        nq=sum(r['nq'] for r in rr);out=dict(tasks=len(rr),query_assignments=nq,joint_accuracy_pct=100*sum(r['joint_correct'] for r in rr)/nq,
            old_teacher_accuracy_pct=100*sum(r['old_teacher_correct'] for r in rr)/nq,old_fusion_accuracy_pct=100*sum(r['old_fusion']['correct'] for r in rr)/nq,conditions={})
        for conv in cfg['ridge_controls']:
            out['conditions'][conv]={}
            for n in rr[0]['conditions'][conv]:
                vs=[r['conditions'][conv][n] for r in rr];v={}
                v['teacher_accuracy_pct']=100*sum(np.mean(x['teacher_correct_by_order']) for x in vs)/nq
                for field in ['correct','rescues','breaks','changes']:
                    v['fusion_'+field+'_mean']=float(sum(np.mean([o[field] for o in x['fusion_by_order']]) for x in vs))
                v['fusion_accuracy_pct']=100*v['fusion_correct_mean']/nq
                for family in ['teacher','fusion']:
                    for field in ['rescues','breaks','changes']:
                        v[family+'_vs_five_'+field+'_mean']=float(sum(np.mean([o[field] for o in x[family+'_changes_vs_five']]) for x in vs))
                den=sum(x['four_unanimous_wrong_n'] for x in vs);rep=sum(np.mean(x['four_unanimous_wrong_repaired_by_order']) for x in vs)
                v.update(four_unanimous_wrong_n=den,four_unanimous_wrong_repaired_mean=float(rep),teacher_disagreement_queries=sum(x['teacher_disagreement_queries'] for x in vs))
                out['conditions'][conv][n]=v
        groups[name]=out
    return groups


def analyze(run):
    start=time.monotonic();cfg=read(run/'registration.json')['config'];timer(cfg['budget']['CPU_analysis_seconds']);marker=read(run/'predictions_frozen_before_outcome_accounting.json')
    assert sha(run/'scores.npz')==marker['scores_sha256'] and sha(run/'tasks.json')==marker['tasks_sha256']
    with np.load(run/'scores.npz') as z:bank={k:z[k] for k in z.files}
    tasks=read(run/'tasks.json');rows=[task_result(t,bank,cfg) for t in tasks];groups=summarize(rows,cfg)
    contrasts={};rng=np.random.default_rng(cfg['seed']);draws=rng.integers(0,16,(4000,16))
    for name in groups:
        rr=[r for r in rows if (r['source'] if name=='source' else not r['source'] if name=='target_all' else r['dataset']==name)];contrasts[name]={}
        for conv in cfg['ridge_controls']:
            for high in ([7] if name=='source' else [7,15]):
                for family in ['teacher','fusion']:
                    vals=[]
                    for r in rr:
                        def metric(n):
                            v=r['conditions'][conv][str(n)]
                            return (np.mean(v['teacher_correct_by_order']) if family=='teacher' else np.mean([o['correct'] for o in v['fusion_by_order']]))/r['nq']*100
                        vals.append(metric(high)-metric(5))
                    v=dict(mean_pp=float(np.mean(vals)),per_task_pp=dict(zip([r['key'] for r in rr],map(float,vals))),task_range_pp=[float(min(vals)),float(max(vals))])
                    if name=='source':
                        c=np.array([np.mean([val for r,val in zip(rr,vals) if r['focal_class']==i]) for i in range(16)])
                        v['focal_cluster_descriptive_CI95_pp']=np.quantile(c[draws].mean(1),[.025,.975]).tolist()
                    contrasts[name][conv+'__'+family+'__'+str(high)+'_minus_5']=v
    summary=dict(status='completed_pending_independent_audit',aggregate=groups,contrasts=contrasts,episodes=rows,old_development=True,
        extra_labels_mechanism_only=True,reference_order_replicates_not_independent_queries=True,terminal_all_reference_variation_zero_by_design=True,
        GPU_seconds=0,new_neural_fits=0,new_visual_forwards=0,new_method_claim=False,goal_complete=False,
        command=[sys.executable,*sys.argv],CPU_analysis_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm())
    write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0)
    print({name:dict(joint=g['joint_accuracy_pct'],old_teacher=g['old_teacher_accuracy_pct'],old_fusion=g['old_fusion_accuracy_pct'],
        sum_penalty={n:(round(v['teacher_accuracy_pct'],3),round(v['fusion_accuracy_pct'],3)) for n,v in g['conditions']['fixed_sum_penalty'].items()}) for name,g in groups.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','fit','analyze']);p.add_argument('--run');args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if args.stage=='prepare':prepare()
    else:globals()[args.stage](ROOT/args.run)
