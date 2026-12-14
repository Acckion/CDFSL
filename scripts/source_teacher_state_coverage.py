"""Actual teacher coverage on existing paired source episodes; no curriculum fit."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from reference_conditional_value import ridge
from teacher_reference_span import unit, unit_logit, probability, hwm
from support_value_observability import outcomes

CONFIG = ROOT/'experiments/configs/source_teacher_state_coverage.json'
RUN_PATH = None


def count_sum(rows):
    keys = ['scored_records', 'base_correct', 'fusion_correct', 'changes', 'rescues', 'breaks', 'outside_pair']
    a = {k: sum(r[k] for r in rows) for k in keys}
    a['gain'] = (a['rescues']-a['breaks'])/a['scored_records']
    a['pair_coverage'] = (a['rescues']+a['breaks'])/a['changes'] if a['changes'] else None
    return a


def aggregate(rows, target_profiles, datasets):
    out = {}
    for split, nc in [('train',64), ('validation',16)]:
        rr = [r for r in rows if r['split']==split]
        modes = {}
        for mode in ['uniform','similar']:
            mm = [r for r in rr if r['mode']==mode]
            t = np.array([r['teacher_OOF_accuracy'] for r in mm])
            modes[mode] = dict(tasks=len(mm), teacher_OOF_mean=float(t.mean()), teacher_OOF_min=float(t.min()),
                teacher_OOF_max=float(t.max()), teacher_OOF_quantiles=np.quantile(t,[0,.1,.25,.5,.75,.9,1]).tolist(),
                query_teacher_accuracy=float(np.mean([r['teacher_query_accuracy'] for r in mm])),
                query_mean_teacher_head_accuracy=float(np.mean([r['teacher_mean_head_query_accuracy'] for r in mm])),
                focal_teacher_accuracy=float(np.mean([r['focal_teacher_accuracy'] for r in mm])),
                full_query=count_sum([r['full_query'] for r in mm]), focal_query=count_sum([r['focal_query'] for r in mm]),
                OOF_fusion=count_sum([r['OOF_fusion'] for r in mm]),
                target_support_profiles_below_source_min={d:int(sum(p['profiles']['teacher_accuracy'] < t.min()-1e-12
                    for p in target_profiles.values() if p['dataset']==d)) for d in datasets})
        paired = {}
        draws = np.random.default_rng(np.random.SeedSequence([20261023,nc])).integers(0,nc,(4000,nc))
        for name in ['teacher_OOF_accuracy','teacher_query_accuracy','focal_teacher_accuracy','focal_fusion_gain']:
            cl = []
            for c in range(nc):
                values = []
                ids = sorted(set(r['task_id'] for r in rr if r['focal_class']==c))
                assert len(ids)==(2 if split=='train' else 6)
                for tid in ids:
                    m = {r['mode']:r for r in rr if r['task_id']==tid}
                    values.append(m['similar'][name]-m['uniform'][name])
                cl.append(np.mean(values))
            z = np.asarray(cl);boot=z[draws].mean(1)*100
            paired[name] = dict(similar_minus_uniform_pp=float(z.mean()*100),
                descriptive_class_bootstrap_CI95_pp=np.quantile(boot,[.025,.975]).tolist(),focal_class_clusters=nc)
        out[split] = dict(modes=modes,paired_differences=paired)
    return out


def summarize_task(t, mode, q, base, full):
    held=np.arange(25); y=np.repeat(np.arange(5),5)
    hq=q[held%5,held];hb=base[held%5,held]
    tp=probability(q).mean(0)
    a=full.argmax(1);b=(unit_logit(full)+unit_logit(np.log(tp))).argmax(1)
    f=int(t[mode]['focal_local']);focal=np.arange(25+f*5,30+f*5)
    return dict(task_id=t['task_id'],split=t['split'],mode=mode,focal_class=t['focal_class'],
        teacher_OOF_accuracy=float((hq.argmax(1)==y).mean()),frozen_OOF_accuracy=float((hb.argmax(1)==y).mean()),
        teacher_query_accuracy=float((tp[25:].argmax(1)==y).mean()),
        teacher_mean_head_query_accuracy=float((q[:,25:].argmax(-1)==y[None]).mean()),
        focal_teacher_accuracy=float((tp[focal].argmax(1)==f).mean()),
        focal_fusion_gain=float(((b[focal]==f).sum()-(a[focal]==f).sum())/5),
        full_query=outcomes(a[25:],b[25:],y),focal_query=outcomes(a[focal],b[focal],np.full(5,f)),
        OOF_fusion=outcomes(hb.argmax(1),(unit_logit(hb)+unit_logit(hq)).argmax(1),y))


def main():
    global RUN_PATH
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sr=ROOT/cfg['source_features_run'];qr=ROOT/cfg['qwen_run'];pr=ROOT/cfg['paired_tasks_run']
    target=read(ROOT/cfg['target_profiles_result']);tr=ROOT/target['run']
    value=read(ROOT/cfg['source_value_result']);vr=ROOT/value['run']
    for r in [sr,qr,pr]:assert read(r/'audit.json')['status']=='passed'
    assert sha(tr/'summary.json')==target['summary_sha256']
    # Target support profiles only; do not open their query arrays/event accounting.
    target_profiles=read(tr/'support_profiles.json');assert len(target_profiles)==80
    tasks=read(pr/'tasks.json');qt={t['task_id']:t for t in read(qr/'tasks.json')}
    assert len(tasks)==224 and all(t['uniform']==qt[t['task_id']]['assignments'] for t in tasks)
    specs=read(sr/'source_images.json');cohorts=read(pr/'cohorts.json')
    assert not set(specs['train']['class_names'])&set(specs['validation']['class_names'])
    assert not set(specs['train']['image_sha256'])&set(specs['validation']['image_sha256'])
    for split,nclass,step in [('train',64,32),('validation',16,16)]:
        spec=specs[split];index=read(spec['index']);assert sha(spec['index'])==spec['index_sha256']
        assert len(spec['array_ids'])==nclass*step
        for c,name in enumerate(spec['class_names']):
            assert set(spec['array_ids'][c*step:(c+1)*step])<=set(index['class_indices'][name])
        anchors=set(sum(cohorts[split]['anchors'],[]))
        for t in [t for t in tasks if t['split']==split]:
            for mode in ['uniform','similar']:
                d=t[mode];rows=d['rows'];assert rows==sum(d['support'],[])+sum(d['query'],[])
                assert len(set(rows))==50 and not set(rows)&anchors
                for c,ss,qq in zip(d['classes'],d['support'],d['query']):assert all(i//step==c for i in ss+qq)
            f=t['uniform']['focal_local'];assert t['similar']['focal_local']==f
            for role in ['support','query']:assert t['uniform'][role][f]==t['similar'][role][f]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_teacher_state_coverage')
    run.mkdir();RUN_PATH=run;(run/'source').mkdir()
    sources=[Path(__file__),CONFIG,ROOT/cfg['literature'],ROOT/'scripts/reference_conditional_value.py',
        ROOT/'scripts/support_value_observability.py',ROOT/'scripts/teacher_reference_span.py',
        ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/audit_source_teacher_state_coverage.py',
        ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    inputs=[sr/'source_features.npz',sr/'source_images.json',sr/'metadata.json',sr/'audit.json',
        qr/'source_qwen_features.npz',qr/'metadata.json',qr/'audit.json',qr/'tasks.json',
        pr/'tasks.json',pr/'cohorts.json',pr/'metadata.json',pr/'audit.json',
        tr/'support_profiles.json',tr/'profiles_frozen_before_query_outcomes.json',vr/'summary.json',vr/'predictions.npz',
        *[Path(v['index']) for v in specs.values()]]
    pins={str(p):sha(p) for p in inputs}
    write(run/'registration.json',dict(status='registered_before_new_source_heads',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,input_hashes=pins,source_hashes={str(p):sha(p) for p in sources},
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,threads={k:os.environ.get(k) for k in
        ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        raw_data_rehash=False,raw_provenance='Parent audited source_images/index/metadata hashes retained; no raw images opened.',
        target_query_outcomes_read=False,previous_outcomes_development=True))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    rng=np.random.default_rng(20261023);x=unit(rng.normal(size=(30,9)));ids=np.flatnonzero(np.arange(25)%5!=0)
    c=x[ids]-x[ids].mean(0);u,s,vh=np.linalg.svd(c,full_matrices=False)
    w=4*(vh.T*(s/(s*s+.8*np.mean(np.sum(c*c,1)))))@u.T@(np.eye(5)[ids//5]-.2)
    err=float(np.max(np.abs(ridge(x,ids)-((x-x[ids].mean(0))@w+.8))));assert err<1e-10
    np.testing.assert_allclose(ridge(x[:26],ids)[25],ridge(x,ids)[25],atol=1e-10,rtol=0)
    write(run/'smoke.json',dict(status='passed',SVD_max_error=err,query_batch_independence=True))
    with np.load(qr/'source_qwen_features.npz',allow_pickle=False) as z:tv={k:unit(z[k]) for k in z.files}
    with np.load(sr/'source_features.npz',allow_pickle=False) as z:bv={k:unit(z[k]) for k in ['train_X','validation_X']}
    bank={}
    for t in tasks:
        split=t['split']
        for mode in ['uniform','similar']:
            rows=np.array(t[mode]['rows']);v=tv[split+'_V'][rows];x=bv[split+'_X'][rows]
            key=t['task_id']+'__'+mode
            bank[key+'__teacher']=np.array([ridge(v,np.flatnonzero(np.arange(25)%5!=f)) for f in range(5)])
            bank[key+'__frozen']=np.array([ridge(x,np.flatnonzero(np.arange(25)%5!=f)) for f in range(5)])
            bank[key+'__full']=ridge(x,np.arange(25))
    np.savez_compressed(run/'scores.npz',**bank)
    write(run/'scores_frozen_before_source_query_outcomes.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        scores_sha256=sha(run/'scores.npz'),source_queries_used_for_head_fitting=False,target_query_outcomes_read=False))
    rows=[]
    for t in tasks:
        for mode in ['uniform','similar']:
            key=t['task_id']+'__'+mode
            rows.append(summarize_task(t,mode,bank[key+'__teacher'],bank[key+'__frozen'],bank[key+'__full']))
    agg=aggregate(rows,target_profiles,cfg['datasets'])
    assert agg['train']['modes']['uniform']['full_query']['changes']==82
    assert agg['validation']['modes']['uniform']['full_query']['changes']==41
    for split,expected in [('train',[60,17,5]),('validation',[30,5,6])]:
        a=agg[split]['modes']['uniform']['full_query']
        assert [a[k] for k in ['rescues','breaks','outside_pair']]==expected
    assert pins=={p:sha(p) for p in pins};assert hwm()<cfg['budget']['host_memory_MiB']*1024**2
    result=dict(status='completed_checked',aggregate=agg,episodes=rows,registration_sha256=sha(run/'registration.json'),
        scores_sha256=sha(run/'scores.npz'),target_support_profile_source=str(tr/'support_profiles.json'),
        resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),real_teacher_heads=2240,
            real_frozen_heads=2688,GPU_seconds=0,new_visual_forwards=0,new_neural_fits=0,new_risk_fits=0),
        target_query_outcomes_read=False,confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',result);print(str(run.relative_to(ROOT)));print(agg)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        if RUN_PATH is not None:write(RUN_PATH/'technical_failure.json',dict(type=type(e).__name__,message=str(e)))
        raise
