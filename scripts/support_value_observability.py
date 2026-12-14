"""Frozen-cache competence/value measurement; no gate or target-trained predictor."""
from datetime import datetime, timezone
from itertools import permutations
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

CONFIG = ROOT / 'experiments/configs/support_value_observability.json'
RUN_PATH = None
PATHS = ['matched_heads', 'fixedbase_heads', 'frozen_ensemble', 'joint_native']


def outcomes(a, b, y):
    yy = np.broadcast_to(y, a.shape)
    change = a != b
    rescue = (a != yy) & (b == yy)
    broken = (a == yy) & (b != yy)
    other = change & (a != yy) & (b != yy)
    n = a.size; d = int(change.sum()); h = int(rescue.sum()); w = int(broken.sum())
    assert d == h + w + int(other.sum())
    return dict(scored_records=n, base_correct=int((a == yy).sum()), fusion_correct=int((b == yy).sum()),
        changes=d, rescues=h, breaks=w, outside_pair=int(other.sum()), gain=(h - w) / n,
        change_rate=d / n, pair_coverage=(h + w) / d if d else None,
        B_given_pair=h / (h + w) if h + w else None,
        rescue_given_base_wrong=h / (d - w) if d - w else None)


def role_matrix(held_teacher):
    lr = np.zeros((5, 5))
    for a in range(5):
        for b in range(5):
            if a == b: continue
            favor = held_teacher[:, b] > held_teacher[:, a]
            nb = favor[5 * b:5 * (b + 1)].sum()
            na = favor[5 * a:5 * (a + 1)].sum()
            lr[a, b] = np.log((nb + .5) / (na + .5))
    return lr


def pearson(x, y):
    x = x - x.mean(-1, keepdims=True); y = y - y.mean(-1, keepdims=True)
    den = np.sqrt(np.sum(x*x, -1) * np.sum(y*y, -1))
    return np.divide(np.sum(x*y, -1), den, out=np.full(np.shape(den), np.nan), where=den > 1e-15)


def relations(rows, datasets):
    rows = sorted(rows, key=lambda r: (datasets.index(r['dataset']), r['episode_id']))
    assert len(rows) == 80
    fields = [
        ('teacher_accuracy', 'teacher_mean_head_accuracy', 'teacher_accuracy'),
        ('matched_value', 'matched_heads', 'frozen_support_gain'),
        ('frozen_ensemble_value', 'frozen_ensemble', 'frozen_support_gain'),
        ('joint_value_proxy', 'joint_native', 'frozen_support_gain')]
    rng = np.random.default_rng(20261023)
    draw = rng.integers(0, 20, size=(4000, 4, 20))
    result = {}
    for name, target, feature in fields:
        x = np.array([r['profiles'][feature] for r in rows]).reshape(4, 20)
        y = np.array([r[target] if target == 'teacher_mean_head_accuracy' else r['paths'][target]['gain']
                      for r in rows]).reshape(4, 20)
        xc = x - x.mean(1, keepdims=True); yc = y - y.mean(1, keepdims=True)
        bx = np.stack([x[i][draw[:, i]] for i in range(4)], 1)
        by = np.stack([y[i][draw[:, i]] for i in range(4)], 1)
        boot = pearson((bx - bx.mean(2, keepdims=True)).reshape(4000, -1),
                       (by - by.mean(2, keepdims=True)).reshape(4000, -1))
        valid = np.isfinite(boot)
        corr = float(pearson(xc.ravel(), yc.ravel()))
        pooled = float(pearson(x.ravel(), y.ravel()))
        result[name] = dict(n_tasks=80, pooled_Pearson=pooled if np.isfinite(pooled) else None,
            within_domain_centered_Pearson=corr if np.isfinite(corr) else None,
            descriptive_bootstrap_CI95=np.quantile(boot[valid], [.025, .975]).tolist() if valid.any() else None,
            undefined_bootstrap_draws=int((~valid).sum()),
            mean_target_minus_profile=float((y-x).mean()), mean_absolute_difference=float(np.abs(y-x).mean()),
            by_dataset={d: dict(profile_mean=float(x[i].mean()), target_mean=float(y[i].mean()),
                centered_cross_product=float(np.mean(xc[i] * yc[i]))) for i, d in enumerate(datasets)})
    return result


def sum_outcomes(rows, path):
    keys = ['scored_records', 'base_correct', 'fusion_correct', 'changes', 'rescues', 'breaks', 'outside_pair']
    ans = {k: sum(r['paths'][path][k] for r in rows) for k in keys}
    n, d, h, b = (ans[k] for k in ['scored_records', 'changes', 'rescues', 'breaks'])
    ans.update(gain=(h-b)/n, change_rate=d/n, pair_coverage=(h+b)/d if d else None,
               B_given_pair=h/(h+b) if h+b else None)
    return ans


def pair_ranking(event_groups):
    scores = ['support_logLR', 'teacher_margin']
    accum = {s: [0., 0] for s in scores}; null_wins = 0.; null_den = 0
    changed_scores = 0; score_positions = 0; allrows = []
    perms = list(permutations(range(5)))
    for group in event_groups:
        rows = group['events']; allrows.extend(rows)
        h = [r for r in rows if r['value'] == 1]; b = [r for r in rows if r['value'] == -1]
        if h and b:
            for score in scores:
                a = np.array([r[score] for r in h]); z = np.array([r[score] for r in b])
                accum[score][0] += float(((a[:, None] > z[None]) + .5 * (a[:, None] == z[None])).sum())
                accum[score][1] += len(h) * len(b)
        lr = np.asarray(group['role_logLR'])
        for perm in perms:
            mapped = np.array([lr[perm[r['A']], perm[r['B']]] for r in rows])
            original = np.array([r['support_logLR'] for r in rows])
            changed_scores += int((np.abs(mapped-original) > 1e-12).sum()); score_positions += len(rows)
            if h and b:
                nh = np.array([lr[perm[r['A']], perm[r['B']]] for r in h])
                nb = np.array([lr[perm[r['A']], perm[r['B']]] for r in b])
                null_wins += float(((nh[:, None] > nb[None]) + .5*(nh[:, None] == nb[None])).sum())
                null_den += len(h)*len(b)
    ans = dict(changed_events=len(allrows), helpful=sum(r['value']==1 for r in allrows),
        harmful=sum(r['value']==-1 for r in allrows), both_wrong=sum(r['value']==0 for r in allrows),
        within_task_AUROC={s: a/n if n else None for s, (a, n) in accum.items()},
        within_task_helpful_harmful_pairs=accum[scores[0]][1],
        exact_profile_permutation_expected_AUROC=null_wins/null_den if null_den else None,
        expected_fraction_role_scores_changed=changed_scores/score_positions if score_positions else None)
    for score in scores:
        a=np.array([r[score] for r in allrows if r['value']==1]); b=np.array([r[score] for r in allrows if r['value']==-1])
        ans['pooled_'+score+'_AUROC']=float(((a[:,None]>b[None])+.5*(a[:,None]==b[None])).mean()) if len(a) and len(b) else None
    return ans


def main():
    global RUN_PATH
    start=time.monotonic(); cfg=read(CONFIG); timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    fr=ROOT/cfg['feature_run']; tasks=read(fr/'tasks.json')
    assert len(tasks)==80 and read(fr/'audit.json')['status']=='passed'
    records={r['task_id']:r['sha256'] for r in read(fr/'feature_records.json')}
    pr=read(ROOT/cfg['predictive_result']); oldrun=ROOT/pr['run']; assert sha(oldrun/'summary.json')==pr['summary_sha256']
    oldconfig=read(oldrun/'registration.json')['config']; rr=read(ROOT/oldconfig['parent_result'])
    rc=read(ROOT/rr['run']/'registration.json')['config']; splits=read(ROOT/rc['source_run']/'splits.json')
    value=read(ROOT/cfg['value_result']); value_run=ROOT/value['run']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_value_observability')
    run.mkdir(); RUN_PATH=run; (run/'source').mkdir()
    sources=[Path(__file__),CONFIG,ROOT/cfg['literature'],ROOT/'scripts/reference_conditional_value.py',
             ROOT/'scripts/teacher_reference_span.py',ROOT/'scripts/run_kd_readout_replication.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    pins={str(p):sha(p) for p in [fr/'tasks.json',fr/'feature_records.json',fr/'audit.json',oldrun/'predictions.npz',value_run/'summary.json',value_run/'source_audit.json',ROOT/rc['source_run']/'splits.json']}
    write(run/'registration.json',dict(status='registered_before_support_profiles',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,config_sha256=sha(CONFIG),source_hashes={str(p):sha(p) for p in sources},input_hashes=pins,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        target_query_labels_for_profile=False,old_outcomes_exposed=True))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    rng=np.random.default_rng(20261023); sx=unit(rng.normal(size=(30,11))); ids=np.arange(25)
    v=ridge(sx,ids); c=sx[:25]-sx[:25].mean(0); u,s,vh=np.linalg.svd(c,full_matrices=False)
    beta=4*(vh.T*(s/(s*s+.8*np.mean(np.sum(c*c,1)))))@u.T@(np.eye(5)[ids//5]-.2)
    err=float(np.max(np.abs(v-((sx-sx[:25].mean(0))@beta+.8))));assert err<1e-10
    write(run/'smoke.json',dict(status='passed',ridge_SVD_max_error=err))
    bank={};profiles={}; endpoints=[]; labels=np.repeat(np.arange(5),5)
    with np.load(oldrun/'predictions.npz',allow_pickle=False) as z:
        old={k:z[k] for k in z.files if k.endswith('__old_probability') or k.endswith('__native_logits')}
    anchor_ids={k[:-len('__old_probability')] for k in old if k.endswith('__old_probability')}
    for task in tasks:
        tid=task['task_id'];vp=fr/'features'/(tid+'.npz');fp=Path(task['cached']['output'])
        assert sha(vp)==records[tid] and sha(fp)==task['cached']['output_sha256']
        assert not task['cached']['options']['use_sdr']
        pins[str(vp)]=sha(vp);pins[str(fp)]=sha(fp)
        with np.load(vp,allow_pickle=False) as z:x=unit(z['V'])
        with np.load(fp,allow_pickle=False) as z:f=unit(z['frozen_F']);native=np.asarray(z['native_logits'],float)
        q=np.array([ridge(x,np.flatnonzero(np.arange(25)%5!=fold)) for fold in range(5)])
        base=np.array([ridge(f,np.flatnonzero(np.arange(25)%5!=fold)) for fold in range(5)])
        full=ridge(f,np.arange(25));tp=probability(q);mean=tp.mean(0)
        rows=np.arange(25);fold=rows%5;held_q=q[fold,rows];held_base=base[fold,rows]
        a=held_base.argmax(1);b=(unit_logit(held_base)+unit_logit(held_q)).argmax(1)
        profile=outcomes(a,b,labels)
        profile.update(teacher_accuracy=float((held_q.argmax(1)==labels).mean()),frozen_accuracy=float((a==labels).mean()),
            frozen_support_gain=profile['gain'],teacher_class_accuracy=[float((held_q[5*i:5*i+5].argmax(1)==i).mean()) for i in range(5)])
        lr=role_matrix(held_q)
        profiles[tid]=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],profiles=profile)
        for name,z in [('teacher_logits',q),('frozen_fold_logits',base),('frozen_full_logits',full),('native_logits',native),('role_logLR',lr),('held_teacher',held_q),('held_frozen',held_base)]:bank[tid+'__'+name]=z
        if tid in anchor_ids:
            np.testing.assert_array_equal(native,old[tid+'__native_logits'])
            error=float(np.max(np.abs(mean-old[tid+'__old_probability'])));assert error<1e-10;endpoints.append(error)
    assert len(endpoints)==15
    np.savez_compressed(run/'profiles_and_scores.npz',**bank);write(run/'support_profiles.json',profiles)
    write(run/'final_input_hashes.json',pins)
    write(run/'profiles_frozen_before_query_outcomes.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        profiles_sha256=sha(run/'support_profiles.json'),scores_sha256=sha(run/'profiles_and_scores.npz'),
        teacher_anchor_max_error=max(endpoints),native_anchor_bitexact=True,target_query_labels_used=False))
    result_rows=[];event_groups={'expanded_development':[],'primary_anchor':[]}
    for task in tasks:
        tid=task['task_id'];q=bank[tid+'__teacher_logits'];base=bank[tid+'__frozen_fold_logits'];full=bank[tid+'__frozen_full_logits'];native=bank[tid+'__native_logits']
        mean=probability(q).mean(0);tn=unit_logit(np.log(mean));ln=unit_logit(q)
        pairs={
            'matched_heads':(base.argmax(-1),(unit_logit(base)+ln).argmax(-1)),
            'fixedbase_heads':(np.broadcast_to(full.argmax(-1),(5,100)),(unit_logit(full)[None]+ln).argmax(-1)),
            'frozen_ensemble':(full.argmax(-1),(unit_logit(full)+tn).argmax(-1)),
            'joint_native':(native.argmax(-1),(unit_logit(native)+tn).argmax(-1))}
        for cohort,inds in [('expanded_development',np.arange(25,100)),*([('primary_anchor',np.asarray(splits[tid]['E']))] if tid in anchor_ids else [])]:
            truth=np.repeat(np.arange(5),15)[inds-25];r=dict(**profiles[tid],cohort=cohort,query_assignments=len(inds),paths={})
            for name,(aa,bb) in pairs.items():r['paths'][name]=outcomes(aa[...,inds],bb[...,inds],truth)
            r['teacher_mean_head_accuracy']=float((q[:,inds].argmax(-1)==truth[None]).mean())
            r['teacher_ensemble_accuracy']=float((mean[inds].argmax(-1)==truth).mean());result_rows.append(r)
            aa,bb=[v[inds] for v in pairs['joint_native']];lr=bank[tid+'__role_logLR'];events=[]
            for k,i in enumerate(inds):
                a,b=int(aa[k]),int(bb[k])
                if a==b:continue
                events.append(dict(image_row=int(i),A=a,B=b,truth=int(truth[k]),value=int(b==truth[k])-int(a==truth[k]),
                    support_logLR=float(lr[a,b]),teacher_margin=float(np.log(mean[i,b]/mean[i,a]))))
            event_groups[cohort].append(dict(task_id=tid,dataset=task['dataset'],role_logLR=lr.tolist(),events=events))
    aggregate={c:{p:sum_outcomes([r for r in result_rows if r['cohort']==c],p) for p in PATHS} for c in event_groups}
    anchor=aggregate['primary_anchor']['joint_native'];assert anchor['base_correct']==333 and anchor['fusion_correct']==346 and anchor['changes']==80
    bydomain={c:{d:{p:sum_outcomes([r for r in result_rows if r['cohort']==c and r['dataset']==d],p) for p in PATHS} for d in cfg['datasets']} for c in event_groups}
    ranking={c:pair_ranking(v) for c,v in event_groups.items()}
    expanded=[r for r in result_rows if r['cohort']=='expanded_development']
    profile_coverage=dict(tasks=80,zero_frozen_support_changes=sum(r['profiles']['changes']==0 for r in expanded),
        zero_frozen_support_rescues=sum(r['profiles']['rescues']==0 for r in expanded),
        zero_frozen_support_base_wrong_changes=sum(r['profiles']['changes']==r['profiles']['breaks'] for r in expanded),
        support_changes=sum(r['profiles']['changes'] for r in expanded),
        by_dataset={d:dict(teacher_OOF_mean=float(np.mean([r['profiles']['teacher_accuracy'] for r in expanded if r['dataset']==d])),
            zero_changes=sum(r['profiles']['changes']==0 for r in expanded if r['dataset']==d),
            support_changes=sum(r['profiles']['changes'] for r in expanded if r['dataset']==d)) for d in cfg['datasets']})
    write(run/'query_event_accounting.json',event_groups)
    assert pins=={p:sha(p) for p in pins};assert hwm()<cfg['budget']['host_memory_MiB']*1024**2
    result=dict(status='completed_checked',UTC=datetime.now(timezone.utc).isoformat(),aggregate=aggregate,by_dataset=bydomain,
        profile_coverage=profile_coverage,relations=relations(expanded,cfg['datasets']),role_ranking=ranking,episodes=result_rows,
        registration_sha256=sha(run/'registration.json'),profiles_sha256=sha(run/'support_profiles.json'),scores_sha256=sha(run/'profiles_and_scores.npz'),
        resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),real_teacher_heads=400,real_frozen_heads=480,
            GPU_seconds=0,new_visual_forwards=0,new_neural_fits=0,new_risk_fits=0),confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',result)
    print(str(run.relative_to(ROOT)));print({c:{p:(z['base_correct'],z['fusion_correct']) for p,z in v.items()} for c,v in aggregate.items()})


if __name__=='__main__':
    try:main()
    except BaseException as e:
        if RUN_PATH is not None:write(RUN_PATH/'technical_failure.json',dict(type=type(e).__name__,message=str(e)))
        raise
