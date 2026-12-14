"""Source-only two-head context control, reusing honest native support folds."""
from datetime import datetime, timezone
from pathlib import Path
import os, shutil, subprocess, sys, time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from source_context_value import weighted_fit, sig
from teacher_reference_span import unit_logit, hwm
from support_value_observability import outcomes

CONFIG = ROOT / 'experiments/configs/native_receiver_context.json'
RUN_PATH = None
CELLS = ['T1R1', 'T1R4', 'T4R1', 'T4R4']


def score(x, mu, sd, b0, b1):
    z = np.column_stack([np.ones(len(x)), (x-mu)/sd])
    return np.column_stack([sig(z@b0), sig(z@b1)])


def metrics(a, b, y, predictions, n=None, base_correct=None):
    changed = a != b
    n = len(a) if n is None else n
    base_correct = int((a == y).sum()) if base_correct is None else base_correct
    helpful = changed & (b == y)
    harmful = changed & (a == y)
    types = np.where(a[changed] == y[changed], 0, np.where(b[changed] == y[changed], 1, 2))
    ans = dict(n=n, changes=int(changed.sum()), base_correct=base_correct, methods={})
    for name, rc in dict(native=None, point_fusion=None, **predictions).items():
        if name == 'native': selected = np.zeros(len(a), bool)
        elif name == 'point_fusion': selected = changed
        else: selected = changed & (rc[:, 0]*rc[:, 1]-(1-rc[:, 0]) > 0)
        h, w, k = int((selected & helpful).sum()), int((selected & harmful).sum()), int(selected.sum())
        m = dict(correct=base_correct+h-w, rescues=h, breaks=w, accepted=k,
                 selection_excess=h-w-(k/changed.sum()*int(helpful.sum()-harmful.sum()) if changed.any() else 0.))
        if rc is not None:
            r, c = rc[changed].T
            p = np.column_stack([1-r, r*c, r*(1-c)])
            m.update(Brier_sum=float(((p-np.eye(3)[types])**2).sum()),
                     NLL_sum=float(-np.log(np.clip(p[np.arange(len(p)), types], 1e-12, 1)).sum()),
                     predicted_gain_sum=float((r*c-(1-r)).sum()))
        ans['methods'][name] = m
    return ans


def aggregate(rows):
    out = {k: sum(r[k] for r in rows) for k in ['n', 'changes', 'base_correct']}
    out['methods'] = {}
    for name in rows[0]['methods']:
        m = {k: sum(r['methods'][name][k] for r in rows) for k in rows[0]['methods'][name]}
        m['accuracy'] = m['correct']/out['n']
        if 'Brier_sum' in m: m['mean_Brier'] = m['Brier_sum']/out['changes'] if out['changes'] else None
        out['methods'][name] = m
    return out


def contrasts(rows, cfg, source):
    out = {}
    groups = [(m,c) for m in ['uniform','similar'] for c in CELLS] if source else ['target_frozen','target_joint']
    pairs = [('X14_actual','X13')] if source else [('X14_actual','X13'),('X14_actual','X14_frozen')]
    for group in groups:
        rr = [r for r in rows if ((r['mode'],r['cell'])==group if source else r['cohort']==group)]
        if source:
            units = list(range(16)); draw = np.random.default_rng(20261023).integers(0,16,(4000,16))
            buckets = [[r for r in rr if r['focal_class']==c] for c in units]
        else:
            rr.sort(key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
            assert len(rr)==8
            d = np.random.default_rng(20261023).integers(0,2,(4000,4,2))
            draw = (d+np.arange(4)[None,:,None]*2).reshape(4000,8)
            buckets = [[r] for r in rr]
        g = out.setdefault('__'.join(group) if source else group,{})
        for arm, control in pairs:
            z = np.array([sum(r['methods'][arm]['correct']-r['methods'][control]['correct'] for r in b) for b in buckets])
            den = sum(r['n'] for r in rr)
            g[arm+' minus '+control] = dict(accuracy_delta_pp=float(z.sum()*100/den),
                descriptive_CI95_pp=np.quantile(z[draw].sum(1)*100/den,[.025,.975]).tolist())
    return out


def main():
    global RUN_PATH
    start=time.monotonic(); cfg=read(CONFIG); timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sr,fr,tr,tc,ob,nr = [ROOT/cfg[k] for k in ['source_run','factorial_run','target_transfer_run','target_cache_run','observability_run','native_fold_run']]
    for p in [sr,fr,tr,tc,ob]: assert read(p/'audit.json')['status']=='passed'
    assert read(tr/'posthoc_accounting_audit.json')['current_full_native_bitexact_tasks']==8
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_native_receiver_context');run.mkdir();RUN_PATH=run;(run/'source').mkdir()
    sources=[Path(__file__), CONFIG, ROOT/cfg['literature'], ROOT/'scripts/source_context_value.py', ROOT/'scripts/support_value_observability.py', ROOT/'scripts/teacher_reference_span.py', ROOT/'scripts/run_kd_readout_replication.py', ROOT/'scripts/audit_native_receiver_context.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources: shutil.copy2(p,run/'source'/p.name)
    inputs=[sr/f for f in ['training.npz','validation.npz','models.npz','predictions.npz','descriptors.json','summary.json','audit.json']]
    inputs += [fr/'scores_and_predictions.npz',tc/'predictions.npz',tc/'prediction_descriptors.json',ob/'profiles_and_scores.npz',nr/'tasks.json',nr/'full_conditions.jsonl',tr/'posthoc_accounting_audit.json']
    pins={str(p):sha(p) for p in inputs}
    write(run/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),config=cfg,input_hashes=pins,source_hashes={str(p):sha(p) for p in sources},
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},target_query_labels_for_fit=False))
    recovery=ROOT/sys.argv[1] if len(sys.argv)>1 else None
    if recovery is not None:
        assert read(recovery/'registration.json')['config']==cfg and (recovery/'technical_failure.json').exists()
        assert not (recovery/'summary.json').exists()
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    with np.load(sr/'training.npz') as z: train={k:z[k] for k in z.files}
    with np.load(sr/'validation.npz') as z: val={k:z[k] for k in z.files}
    with np.load(sr/'models.npz') as z: old={k:z[k] for k in z.files}
    desc=read(sr/'descriptors.json'); receiver={}
    with np.load(fr/'scores_and_predictions.npz') as z:
        for gi,d in enumerate(desc):
            for rs in [1,4]:
                v=z[d['task_id']+'__'+d['mode']+f'__R{rs}'];j=np.arange(25)
                receiver[(gi,rs)]=float((v[j%5,j].argmax(1)==j//5).mean())
    vp=np.array([receiver[(int(row[0]),int(CELLS[int(row[1])][3]))] for row in val['metadata']])
    x=np.column_stack([train['X'],train['metadata'][:,3]])
    xv=np.column_stack([val['X'],vp]); eligible=train['A']!=train['B']; cw=train['C_weight']*eligible
    mu=np.r_[old['mean'],np.average(x[:,-1],weights=cw)]
    sd=np.r_[old['std'],np.sqrt(np.average((x[:,-1]-mu[-1])**2,weights=cw))]
    assert sd[-1]>0 and x.shape==(128000,14)
    assert np.isfinite(x).all() and np.isfinite(xv).all() and ((x[:,-1]>=0)&(x[:,-1]<=1)).all()
    write(run/'smoke.json',dict(status='passed',source_training_shape=list(x.shape),source_validation_shape=list(xv.shape),
        old_feature_mean_bitexact=bool(np.array_equal(mu[:13],old['mean'])),old_feature_std_bitexact=bool(np.array_equal(sd[:13],old['std'])),
        new_profile_std=float(sd[-1]),forward_shape=list(score(xv[:5],mu,sd,np.zeros(15),np.zeros(15)).shape),GPU_seconds=0))
    use=(train['X_weight']>0)&eligible; wrong=train['A']!=train['Y']; bc=train['B']==train['Y']
    z=(x-mu)/sd
    if recovery is None:
        b0,fit0=weighted_fit(z[use],wrong[use],train['X_weight'][use]*82/train['X_weight'][use].sum())
        b1,fit1=weighted_fit(z[use&wrong],bc[use&wrong],train['X_weight'][use&wrong]*65/train['X_weight'][use&wrong].sum())
    else:
        with np.load(recovery/'models.npz') as recovered:
            np.testing.assert_array_equal(mu,recovered['mean']);np.testing.assert_array_equal(sd,recovered['std'])
            b0,b1=recovered['beta0'],recovered['beta1']
        fit0,fit1=read(recovery/'models_frozen_before_query_recount.json')['fit_records']
    np.savez_compressed(run/'models.npz',mean=mu,std=sd,beta0=b0,beta1=b1)
    write(run/'models_frozen_before_query_recount.json',dict(model_sha256=sha(run/'models.npz'),fit_records=[fit0,fit1],real_risk_heads=2,target_labels_used=False))
    predicted={}
    predicted['source__X13']=score(val['X'],old['mean'],old['std'],old['X_class__beta0'],old['X_class__beta1'])
    with np.load(sr/'predictions.npz') as z:
        np.testing.assert_allclose(predicted['source__X13'],z['X_class'],rtol=0,atol=1e-14)
        predicted['source__X13']=z['X_class']
    predicted['source__X14_actual']=score(xv,mu,sd,b0,b1)
    xn=xv.copy();xn[:,-1]=mu[-1];predicted['source__X14_neutral']=score(xn,mu,sd,b0,b1)
    native_tasks=read(nr/'tasks.json'); ids={t['task_id'] for t in native_tasks};assert len(ids)==8
    folds=[__import__('json').loads(s) for s in (nr/'full_conditions.jsonl').read_text().splitlines()];profiles={};support_bank={}
    with np.load(ob/'profiles_and_scores.npz') as z:
        for t in native_tasks:
            tid=t['task_id'];j=np.zeros((25,5));seen=[]
            for f in [f for f in folds if f['task_id']==tid]:
                fp=nr/f['output'];assert sha(fp)==f['output_sha256'];pins[str(fp)]=sha(fp)
                held=np.array(f['held_support_indices']);seen.extend(held.tolist())
                assert f['training_support_indices']==np.flatnonzero(~np.isin(np.arange(25),held)).tolist()
                assert np.array_equal(held,np.arange(5)*5+f['fold'])
                assert f['excluded_labels_passed_to_model'] is False and f['actual_training_per_class']==4
                with np.load(fp) as q: j[held]=q['J4_held_scores']
            assert sorted(seen)==list(range(25))
            with np.load(nr/t['cache']) as q: np.testing.assert_array_equal(q['J5'],z[tid+'__native_logits'])
            frozen=z[tid+'__held_frozen']; teacher=z[tid+'__held_teacher']; y=np.repeat(np.arange(5),5)
            profiles[tid]=dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],native=float((j.argmax(1)==y).mean()),frozen=float((frozen.argmax(1)==y).mean()),teacher=float((teacher.argmax(1)==y).mean()),support_fusion={})
            for name,v in [('native',j),('frozen',frozen)]:
                profiles[tid]['support_fusion'][name]=outcomes(v.argmax(1),(unit_logit(v)+unit_logit(teacher)).argmax(1),y)
            support_bank[tid+'__native']=j;support_bank[tid+'__frozen']=frozen;support_bank[tid+'__teacher']=teacher
    targetdesc=[d for d in read(tc/'prediction_descriptors.json') if d['task_id'] in ids and d['cohort'].startswith('target_')];assert len(targetdesc)==16
    target={}
    with np.load(tc/'predictions.npz') as z:
        for d in targetdesc:
            k=d['key']; xx=z[k+'__X'][:,:13]; target[k+'__A']=z[k+'__A'];target[k+'__B']=z[k+'__B'];target[k+'__X']=xx
            predicted[k+'__X13']=score(xx,old['mean'],old['std'],old['X_class__beta0'],old['X_class__beta1'])
            p=profiles[d['task_id']];actual=p['native'] if d['cohort']=='target_joint' else p['frozen']
            for name, value in [('X14_actual',actual),('X14_frozen',p['frozen']),('X14_neutral',float(mu[-1]))]:
                predicted[k+'__'+name]=score(np.column_stack([xx,np.full(75,value)]),mu,sd,b0,b1)
    with np.load(tr/'predictions.npz') as z:
        for d in targetdesc:
            np.testing.assert_allclose(predicted[d['key']+'__X13'],z[d['key']+'__X_class'],rtol=0,atol=1e-14)
            predicted[d['key']+'__X13']=z[d['key']+'__X_class']
    if recovery is not None:
        with np.load(recovery/'models.npz') as z:
            for name,arr in [('mean',mu),('std',sd),('beta0',b0),('beta1',b1)]:np.testing.assert_array_equal(z[name],arr)
        write(run/'technical_recovery.json',dict(parent_run=str(recovery.relative_to(ROOT)),parent_model_sha256=sha(recovery/'models.npz'),
            original_error=read(recovery/'technical_failure.json'),all_recovered_parameters_bitexact=True,new_risk_fits_in_recovery=0,
            change='Use archived X13 probabilities as the canonical control; independently recomputed BLAS paths agree within 1e-14. No scientific setting changed.',
            failed_attempt_CPU_wall_not_instrumented=True,total_real_risk_fits_across_attempts=2))
    np.savez_compressed(run/'predictions.npz',**predicted);np.savez_compressed(run/'support_scores.npz',**support_bank)
    np.savez_compressed(run/'source_receiver_profile.npz',train=train['metadata'][:,3],validation=vp)
    write(run/'support_profiles.json',profiles);write(run/'target_descriptors.json',targetdesc)
    write(run/'predictions_frozen_before_target_truth_join.json',dict(predictions_sha256=sha(run/'predictions.npz'),profiles_sha256=sha(run/'support_profiles.json'),query_labels_for_fit=False))
    parent={(r['task_id'],r['mode']):r for r in read(fr/'summary.json')['episodes']};source_rows=[]
    for gi,d in enumerate(desc):
        for ci,cell in enumerate(CELLS):
            m=(val['metadata'][:,0]==gi)&(val['metadata'][:,1]==ci);base=parent[(d['task_id'],d['mode'])]['full'][cell]
            p={name:predicted['source__'+name][m] for name in ['X13','X14_actual','X14_neutral']}
            out=metrics(val['A'][m],val['B'][m],val['Y'][m],p,n=125,base_correct=base['base_correct']);source_rows.append(dict(**d,cell=cell,**out))
    target_rows=[];y=np.repeat(np.arange(5),15)
    for d in targetdesc:
        k=d['key'];p={n:predicted[k+'__'+n] for n in ['X13','X14_actual','X14_frozen','X14_neutral']}
        out=metrics(target[k+'__A'],target[k+'__B'],y,p);target_rows.append(dict(task_id=d['task_id'],dataset=d['dataset'],episode_id=d['episode_id'],cohort=d['cohort'],**out))
    sourceagg={m:{c:aggregate([r for r in source_rows if r['mode']==m and r['cell']==c]) for c in CELLS} for m in ['uniform','similar']}
    targetagg={c:aggregate([r for r in target_rows if r['cohort']==c]) for c in ['target_frozen','target_joint']}
    assert pins=={p:sha(Path(p)) for p in pins}
    write(run/'final_input_hashes.json',pins)
    assert hwm()<cfg['budget']['host_memory_MiB']*1024**2
    write(run/'summary.json',dict(status='completed_checked',source=sourceagg,target=targetagg,source_episodes=source_rows,target_episodes=target_rows,
        source_contrasts=contrasts(source_rows,cfg,True),target_contrasts=contrasts(target_rows,cfg,False),profiles=profiles,
        receiver_coefficients=dict(r=float(b0[-1]),c=float(b1[-1])),receiver_standardization=dict(mean=float(mu[-1]),std=float(sd[-1])),
        fit_records=[fit0,fit1],predictions_sha256=sha(run/'predictions.npz'),
        resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_risk_heads=2 if recovery is None else 0,reused_risk_heads=0 if recovery is None else 2,new_neural_fits=0,new_visual_forwards=0),
        target_labels_for_fitting=False,confirmation=False,new_method_claim=False,goal_complete=False))
    print(str(run.relative_to(ROOT)));print({c:{n:v['correct'] for n,v in a['methods'].items()} for c,a in targetagg.items()})


if __name__=='__main__':
    try: main()
    except BaseException as e:
        if RUN_PATH is not None: write(RUN_PATH/'technical_failure.json',dict(type=type(e).__name__,message=str(e)))
        raise
