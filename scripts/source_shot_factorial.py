"""Cross teacher/receiver reference sizes on identical source tasks and queries."""
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from reference_conditional_value import ridge
from teacher_reference_span import unit,unit_logit,probability,hwm
from support_value_observability import outcomes

CONFIG=ROOT/'experiments/configs/source_shot_factorial.json'
RUN_PATH=None
CELLS=['T1R1','T1R4','T4R1','T4R4']


def primal(x,idx):
    center=x[idx].mean(0);c=x[idx]-center;u,s,vh=np.linalg.svd(c,full_matrices=False)
    w=4*(vh.T*(s/(s*s+.8*np.mean(np.sum(c*c,1)))))@u.T@(np.eye(5)[idx//5]-.2)
    return (x-center)@w+.8


def collect(t,mode,bank):
    key=t['task_id']+'__'+mode;truth=np.repeat(np.arange(5),5);ids=np.arange(25)
    r=dict(task_id=t['task_id'],mode=mode,split=t['split'],episode_id=t['episode_id'],focal_class=t['focal_class'],
        query_records_per_cell=125,OOF={},teacher_correct={},receiver_correct={},full={},focal={},fixed_cohorts={})
    f=t[mode]['focal_local'];focal=np.arange(f*5,f*5+5)
    for family in ['T1','T4','R1','R4']:
        logits=bank[key+'__'+family];held=logits[ids%5,ids]
        r['OOF'][family]=int((held.argmax(1)==ids//5).sum())
        correct=int((logits[:,25:].argmax(-1)==truth[None]).sum())
        r['teacher_correct' if family.startswith('T') else 'receiver_correct'][family]=correct
        if family=='T4':r['focal_teacher_correct']=int((logits[:,25+focal].argmax(-1)==f).sum())
    for cell in CELLS:
        aa=bank[key+'__'+cell+'__A'];bb=bank[key+'__'+cell+'__B']
        r['full'][cell]=outcomes(aa,bb,truth)
        r['focal'][cell]=outcomes(aa[:,focal],bb[:,focal],np.full(5,f))
    for receiver in ['R1','R4']:
        a=bank[key+'__T1'+receiver+'__A'];b1=bank[key+'__T1'+receiver+'__B'];b4=bank[key+'__T4'+receiver+'__B']
        np.testing.assert_array_equal(a,bank[key+'__T4'+receiver+'__A'])
        wrong=a!=truth[None];common=(b1!=a)&(b4!=a);use=wrong&common
        r['fixed_cohorts'][receiver]=dict(base_wrong=int(wrong.sum()),common_changes=int(common.sum()),common_base_wrong=int(use.sum()),
            all_Awrong_rescue_T1=int((wrong&(b1==truth[None])).sum()),all_Awrong_rescue_T4=int((wrong&(b4==truth[None])).sum()),
            common_rescue_T1=int((use&(b1==truth[None])).sum()),common_rescue_T4=int((use&(b4==truth[None])).sum()),
            naive_changed_Awrong_T1=int((wrong&(b1!=a)).sum()),naive_changed_Awrong_T4=int((wrong&(b4!=a)).sum()))
    # Original deployment is an exact reference, not one of the crossed cells.
    full=bank[key+'__fullR'];mean=probability(bank[key+'__T4']).mean(0)
    a=full[25:].argmax(-1);b=(unit_logit(full)+unit_logit(np.log(mean)))[25:].argmax(-1)
    r['deployment_reference']=outcomes(a,b,truth)
    return r


def metric(r,name):
    g={k:v['gain'] for k,v in r['full'].items()}
    return {
        'teacher_query_T4_minus_T1':(r['teacher_correct']['T4']-r['teacher_correct']['T1'])/125,
        'teacher_OOF_T4_minus_T1':(r['OOF']['T4']-r['OOF']['T1'])/25,
        'receiver_query_R4_minus_R1':(r['receiver_correct']['R4']-r['receiver_correct']['R1'])/125,
        'teacher_effect_at_R1':g['T4R1']-g['T1R1'],
        'teacher_effect_at_R4':g['T4R4']-g['T1R4'],
        'receiver_effect_at_T1':g['T1R4']-g['T1R1'],
        'receiver_effect_at_T4':g['T4R4']-g['T4R1'],
        'interaction':(g['T4R4']-g['T1R4'])-(g['T4R1']-g['T1R1'])}[name]


def stats(rows):
    out={};names=['teacher_query_T4_minus_T1','teacher_OOF_T4_minus_T1','receiver_query_R4_minus_R1',
        'teacher_effect_at_R1','teacher_effect_at_R4','receiver_effect_at_T1','receiver_effect_at_T4','interaction']
    for split,nc in [('train',64),('validation',16)]:
        draws=np.random.default_rng(np.random.SeedSequence([20261023,nc])).integers(0,nc,(4000,nc))
        out[split]={}
        for mode in ['uniform','similar']:
            rr=[r for r in rows if r['split']==split and r['mode']==mode];result={}
            for name in names:
                z=np.array([np.mean([metric(r,name) for r in rr if r['focal_class']==c]) for c in range(nc)])
                result[name]=dict(mean_pp=float(z.mean()*100),descriptive_CI95_pp=np.quantile(z[draws].mean(1)*100,[.025,.975]).tolist())
            for receiver in ['R1','R4']:
                for cohort,den,f1,f4 in [('all_fixed_Awrong','base_wrong','all_Awrong_rescue_T1','all_Awrong_rescue_T4'),
                    ('common_changed_Awrong','common_base_wrong','common_rescue_T1','common_rescue_T4')]:
                    z=np.array([[sum(r['fixed_cohorts'][receiver][f] for r in rr if r['focal_class']==c) for f in [den,f1,f4]] for c in range(nc)])
                    sampled=z[draws].sum(1);valid=sampled[:,0]>0;total=z.sum(0);d,n1,n4=map(int,total)
                    boot=(sampled[valid,2]-sampled[valid,1])*100/sampled[valid,0]
                    result[receiver+'__'+cohort]=dict(denominator=d,rescue_T1=n1,rescue_T4=n4,
                        rate_T1=n1/d if d else None,rate_T4=n4/d if d else None,mean_difference_pp=(n4-n1)*100/d if d else None,
                        descriptive_CI95_pp=np.quantile(boot,[.025,.975]).tolist() if len(boot) else None,
                        undefined_bootstrap_draws=int((~valid).sum()))
            out[split][mode]=result
        rr=[r for r in rows if r['split']==split];focal={}
        for name in ['teacher_accuracy','receiver_accuracy','fusion_gain']:
            z=[]
            for c in range(nc):
                dif=[]
                for tid in sorted(set(r['task_id'] for r in rr if r['focal_class']==c)):
                    m={r['mode']:r for r in rr if r['task_id']==tid}
                    def value(r):
                        if name=='teacher_accuracy':return r['focal_teacher_correct']/25
                        if name=='receiver_accuracy':return r['focal']['T4R4']['base_correct']/25
                        return r['focal']['T4R4']['gain']
                    dif.append(value(m['similar'])-value(m['uniform']))
                z.append(np.mean(dif))
            z=np.array(z);focal[name]=dict(similar_minus_uniform_pp=float(z.mean()*100),
                descriptive_CI95_pp=np.quantile(z[draws].mean(1)*100,[.025,.975]).tolist())
        out[split]['same_focal_mode_contrast_T4R4']=focal
    return out


def aggregate(rows):
    out={}
    fields=['scored_records','base_correct','fusion_correct','changes','rescues','breaks','outside_pair']
    for split in ['train','validation']:
        out[split]={}
        for mode in ['uniform','similar']:
            rr=[r for r in rows if r['split']==split and r['mode']==mode]
            a=dict(tasks=len(rr),query_records_per_cell=125*len(rr),support_OOF_records=25*len(rr),
                teacher_OOF_accuracy={s:sum(r['OOF'][s] for r in rr)/(25*len(rr)) for s in ['T1','T4']},
                receiver_OOF_accuracy={s:sum(r['OOF'][s] for r in rr)/(25*len(rr)) for s in ['R1','R4']},
                teacher_query_accuracy={s:sum(r['teacher_correct'][s] for r in rr)/(125*len(rr)) for s in ['T1','T4']},
                receiver_query_accuracy={s:sum(r['receiver_correct'][s] for r in rr)/(125*len(rr)) for s in ['R1','R4']},cells={})
            for cell in CELLS:
                c={k:sum(r['full'][cell][k] for r in rr) for k in fields};c['gain']=(c['rescues']-c['breaks'])/c['scored_records'];a['cells'][cell]=c
            a['deployment_reference']={k:sum(r['deployment_reference'][k] for r in rr) for k in fields}
            out[split][mode]=a
    return out


def main():
    global RUN_PATH
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_wall_seconds']);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    parent=read(ROOT/cfg['parent_result']);pr=ROOT/parent['run'];assert read(pr/'audit.json')['status']=='passed' and sha(pr/'summary.json')==parent['summary_sha256']
    pc=read(pr/'registration.json')['config'];sr=ROOT/pc['source_features_run'];qr=ROOT/pc['qwen_run'];taskrun=ROOT/pc['paired_tasks_run'];tasks=read(taskrun/'tasks.json');assert len(tasks)==224
    for p in [sr,qr,taskrun]:assert read(p/'audit.json')['status']=='passed'
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_shot_factorial')
    run.mkdir();RUN_PATH=run;(run/'source').mkdir()
    sources=[Path(__file__),CONFIG,ROOT/cfg['literature'],ROOT/'scripts/reference_conditional_value.py',ROOT/'scripts/teacher_reference_span.py',
        ROOT/'scripts/support_value_observability.py',ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/audit_source_shot_factorial.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    paths=[pr/'scores.npz',pr/'audit.json',pr/'summary.json',pr/'registration.json',sr/'source_features.npz',sr/'source_images.json',sr/'metadata.json',
        qr/'source_qwen_features.npz',qr/'metadata.json',taskrun/'tasks.json',taskrun/'cohorts.json',ROOT/cfg['context_result']]
    pins={str(p):sha(p) for p in paths}
    write(run/'registration.json',dict(status='registered_before_source_subsample_heads',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        input_hashes=pins,source_hashes={str(p):sha(p) for p in sources},command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        parent_raw_provenance=str(sr/'source_images.json'),target_query_outcomes_read=False,source_query_labels_for_fitting=False,old_source_tasks_development=True))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    rng=np.random.default_rng(20261023);x=unit(rng.normal(size=(30,9)));idx=np.arange(0,25,5)
    err=float(np.max(abs(ridge(x,idx)-primal(x,idx))));assert err<1e-10
    with np.load(qr/'source_qwen_features.npz',allow_pickle=False) as z:tv={k:unit(z[k]) for k in z.files}
    with np.load(sr/'source_features.npz',allow_pickle=False) as z:rv={k:unit(z[k]) for k in ['train_X','validation_X']}
    with np.load(pr/'scores.npz',allow_pickle=False) as z:old={k:z[k] for k in z.files}
    bank={};real_smoke=[]
    for t in tasks:
        for mode in ['uniform','similar']:
            key=t['task_id']+'__'+mode;ids=np.array(t[mode]['rows']);assert len(set(ids))==50
            for name,mat,oldname in [('T',tv[t['split']+'_V'][ids],'teacher'),('R',rv[t['split']+'_X'][ids],'frozen')]:
                low=[]
                for fold in range(5):
                    fitids=np.arange(5)*5+(fold+1)%5;assert not np.any(fitids%5==fold)
                    assert set(fitids)<=set(np.flatnonzero(np.arange(25)%5!=fold))
                    logits=ridge(mat,fitids);low.append(logits)
                    if t==tasks[0] and mode=='uniform' and fold==0:
                        e=float(np.max(abs(logits-primal(mat,fitids))));assert e<1e-10;real_smoke.append(e)
                bank[key+'__'+name+'1']=np.array(low);bank[key+'__'+name+'4']=old[key+'__'+oldname]
            bank[key+'__fullR']=old[key+'__full']
            for cell in CELLS:
                tname,rname=cell[:2],cell[2:];tq=bank[key+'__'+tname][:,25:];rq=bank[key+'__'+rname][:,25:]
                bank[key+'__'+cell+'__A']=rq.argmax(-1);bank[key+'__'+cell+'__B']=(unit_logit(rq)+unit_logit(tq)).argmax(-1)
    write(run/'smoke.json',dict(status='passed',synthetic_SVD_max_error=err,real_low_head_SVD_max_errors=real_smoke,
        synthetic_ridge_heads=1,real_SVD_checks=2,new_real_teacher_heads=2240,new_real_receiver_heads=2240,nested_support_and_holdout_checks=True))
    np.savez_compressed(run/'scores_and_predictions.npz',**bank)
    write(run/'predictions_frozen_before_query_outcome_accounting.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        predictions_sha256=sha(run/'scores_and_predictions.npz'),target_query_outcomes_read=False,source_queries_used_for_fitting=False))
    records=[collect(t,mode,bank) for t in tasks for mode in ['uniform','similar']]
    agg=aggregate(records)
    for split,mode,expected in [('train','uniform',82),('train','similar',241),('validation','uniform',41),('validation','similar',78)]:
        assert agg[split][mode]['deployment_reference']['changes']==expected
    assert pins=={p:sha(p) for p in pins};assert hwm()<cfg['budget']['host_memory_MiB']*1024**2
    summary=dict(status='completed_checked',aggregate=agg,contrasts=stats(records),episodes=records,
        registration_sha256=sha(run/'registration.json'),predictions_sha256=sha(run/'scores_and_predictions.npz'),
        resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),new_teacher_heads=2240,new_receiver_heads=2240,
            main_real_SVD_checks=2,synthetic_ridge_heads=1,GPU_seconds=0,new_risk_fits=0,new_neural_fits=0,new_visual_forwards=0),
        new_method_claim=False,confirmation=False,target_query_outcomes_read=False,goal_complete=False)
    write(run/'summary.json',summary);print(str(run.relative_to(ROOT)));print(agg)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        if RUN_PATH is not None:write(RUN_PATH/'technical_failure.json',dict(type=type(e).__name__,message=str(e)))
        raise
