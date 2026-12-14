"""Cached, label-free pair construction followed by development outcome accounting."""
from datetime import datetime, timezone
import hashlib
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
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/decision_pair_retention.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unit(x):
    x = np.asarray(x, dtype=float)
    x = x - x.mean(-1, keepdims=True)
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    assert (length > 1e-12).all(), 'Undefined uniform-score direction'
    return x / length


def repair(gs, gt, a, b):
    out = gs.copy()
    for i in np.flatnonzero(a != b):
        n = np.zeros(gs.shape[1]); n[b[i]] = 1 / np.sqrt(2); n[a[i]] = -1 / np.sqrt(2)
        target = float(gt[i] @ n)
        v = gs[i] - (gs[i] @ n) * n
        length = np.linalg.norm(v)
        assert length > 1e-10, 'Degenerate orthogonal direction: report rather than substitute'
        out[i] = target * n + math.sqrt(max(0., 1-target*target)) * v / length
        assert abs((out[i]-gt[i]) @ n) < 1e-12
    np.testing.assert_allclose(out.mean(1), 0, atol=1e-13, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1, atol=1e-13, rtol=0)
    return out


def counts(pred, y, native):
    yes, base = pred == y, native == y
    r = dict(correct=int(yes.sum()), n=len(y), rescues=int((yes & ~base).sum()), breaks=int((~yes & base).sum()))
    assert r['correct'] - int(base.sum()) == r['rescues'] - r['breaks']
    return r


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic(); cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU wall budget')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_seconds'])
    parent = ROOT / cfg['parent']; pm = read(parent/'metadata.json')
    previous = read(ROOT/cfg['readout_parent_result'])
    previous_run = ROOT/previous['run']
    assert pm['status'] == 'completed_audited' and previous['audit']['status'] == 'passed'
    tasks, splits = read(parent/'tasks.json'), read(parent/'splits.json')
    assert len(tasks) == 4 and set(t['dataset'] for t in tasks) == set(cfg['datasets'])
    files = [parent/f for f in ['scores.npz','metadata.json','summary.json','tasks.json','splits.json','inputs.json','scope_accounting/result.json']]
    files += [ROOT/cfg['readout_parent_result'], previous_run/'predictions.npz', previous_run/'result.json']
    pins = {str(p.relative_to(ROOT)): sha(p) for p in files}
    assert pins[str((parent/'summary.json').relative_to(ROOT))] == pm['summary_sha256']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run = ROOT/'experiments/runs'/(stamp+'_decision_pair_retention'); run.mkdir()
    source_files = [CONFIG.relative_to(ROOT),Path('scripts/decision_pair_retention.py'),Path('docs/EXPERIMENT_RULES.md')]
    for f in source_files:
        dest = run/'source'/f; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/f,dest)
    registration = dict(status='registered_before_new_pair_metrics',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,input_sha256=pins,
        source_sha256={str(f):sha(ROOT/f) for f in source_files},
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        inherited_provenance={k:pm.get(k) for k in ['weights','weights_sha256','source_provenance']},
        task_reuse='Four old development tasks, not confirmation',formal_outcomes_opened=False)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    write(run/'registration.json',registration)
    with np.load(parent/'scores.npz',allow_pickle=False) as z:
        cached = {k:z[k] for k in z.files}
    with np.load(previous_run/'predictions.npz',allow_pickle=False) as z:
        old = {k:z[k] for k in z.files}
    arrays = {}; identities = 0; scalar_checks = 0; max_angle_error = 0.
    for ti, task in enumerate(tasks):
        tid=task['task_id']; pn,pt=cached[tid+'__native'],cached[tid+'__teacher']
        for p in [pn,pt]+[cached[tid+'__'+c] for c in cfg['conditions']]:
            assert p.shape==(100,5) and (p>0).all() and np.isfinite(p).all()
            np.testing.assert_allclose(p.sum(1),1,atol=1e-14,rtol=0)
        gn,gt=unit(np.log(pn)),unit(np.log(pt)); ht=.5*(gn+gt)
        a,b=pn.argmax(1),ht.argmax(1)
        arrays[tid+'__teacher_fused']=ht; arrays[tid+'__pair_a']=a; arrays[tid+'__pair_b']=b
        e=np.array(splits[tid]['E'])
        np.testing.assert_allclose(ht[e],old[tid+'__actual_teacher__logit_direction_half'],atol=1e-14,rtol=0); identities+=1
        for ci,c in enumerate(cfg['conditions']):
            ps=cached[tid+'__'+c];gs=unit(np.log(ps));hs=.5*(gn+gs)
            fixed=repair(gs,gt,a,b); hp=.5*(gn+fixed)
            cos=np.clip(np.sum(gs*fixed,1),-1,1);sine=np.sqrt(np.maximum(0,1-cos*cos));cos[a==b]=1;sine[a==b]=0
            random=[]
            for rep in range(cfg['random_controls']):
                rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],ti,ci,rep]))
                v=rng.normal(size=gs.shape);v-=v.mean(1,keepdims=True);v-=np.sum(v*gs,1,keepdims=True)*gs
                v/=np.linalg.norm(v,axis=1,keepdims=True)
                gr=cos[:,None]*gs+sine[:,None]*v
                np.testing.assert_allclose(gr.mean(1),0,atol=1e-13,rtol=0)
                np.testing.assert_allclose(np.linalg.norm(gr,axis=1),1,atol=1e-13,rtol=0)
                err=float(abs(np.sum(gr*gs,1)-cos).max());max_angle_error=max(max_angle_error,err);assert err<1e-13
                random.append(.5*(gn+gr))
            arrays[tid+'__'+c+'__student']=hs
            arrays[tid+'__'+c+'__repair']=hp
            arrays[tid+'__'+c+'__random']=np.stack(random)
            arrays[tid+'__'+c+'__kl']=(pt*(np.log(pt)-np.log(ps))).sum(1)
            arrays[tid+'__'+c+'__direction_mse']=((gs-gt)**2).sum(1)
            arrays[tid+'__'+c+'__pair_teacher']=gt[np.arange(100),b]-gt[np.arange(100),a]
            arrays[tid+'__'+c+'__pair_student']=gs[np.arange(100),b]-gs[np.arange(100),a]
            arrays[tid+'__'+c+'__native_gap']=gn[np.arange(100),a]-gn[np.arange(100),b]
            arrays[tid+'__'+c+'__angle']=np.arccos(cos)
            np.testing.assert_allclose(hs[e],old[tid+'__'+c+'__logit_direction_half'],atol=1e-14,rtol=0);identities+=1
            # Independent scalar recovery of the sphere repair, without invoking repair().
            for j in np.flatnonzero(a!=b):
                dim=len(gs[j]); n=[0.]*dim;n[int(b[j])]=1/math.sqrt(2);n[int(a[j])]=-1/math.sqrt(2)
                tt=math.fsum(float(gt[j,k])*n[k] for k in range(dim));ss=math.fsum(float(gs[j,k])*n[k] for k in range(dim))
                rest=[float(gs[j,k])-ss*n[k] for k in range(dim)];rr=math.sqrt(math.fsum(x*x for x in rest))
                ref=np.array([tt*n[k]+math.sqrt(max(0,1-tt*tt))*rest[k]/rr for k in range(dim)])
                np.testing.assert_allclose(ref,fixed[j],atol=1e-13,rtol=0);scalar_checks+=1
    np.savez_compressed(run/'predictions.npz',**arrays)
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'predictions.npz')))
    registration['formal_outcomes_opened']=True;write(run/'registration.json',registration)
    rows=[]; events=[]
    for task in tasks:
        tid=task['task_id'];a,b=arrays[tid+'__pair_a'],arrays[tid+'__pair_b']
        for split in cfg['splits']:
            ids=np.array(splits[tid][split]);truth=(ids-25)//15;aa,bb=a[ids],b[ids]
            assert len(ids)==(40 if split=='U40' else 35) and (ids>=25).all()
            for c in cfg['conditions']:
                stem=tid+'__'+c;hs=arrays[stem+'__student'][ids];hp=arrays[stem+'__repair'][ids]
                student=hs.argmax(1);patched=hp.argmax(1);random=arrays[stem+'__random'][:,ids].argmax(2)
                delta=arrays[stem+'__pair_student'][ids];gap=arrays[stem+'__native_gap'][ids]
                mismatch=student!=bb;challenger=aa!=bb;bad=mismatch&challenger
                partitions=dict(reversed_pair=int((bad&(delta<=0)).sum()),insufficient_margin=int((bad&(delta>0)&(delta<=gap)).sum()),third_class=int((bad&(delta>gap)).sum()))
                assert sum(partitions.values())==int(bad.sum())
                lost=(bb==truth)&(student!=truth);lost_rescue=lost&(aa!=truth)
                row=dict(task_id=tid,dataset=task['dataset'],condition=c,split=split,n=len(ids),
                    native=counts(aa,truth,aa),teacher=counts(bb,truth,aa),student=counts(student,truth,aa),repair=counts(patched,truth,aa),
                    random_controls=[counts(p,truth,aa) for p in random],
                    mean_KL=float(arrays[stem+'__kl'][ids].mean()),mean_direction_squared_error=float(arrays[stem+'__direction_mse'][ids].mean()),
                    native_context_teacher_agreement=int((~mismatch).sum()),teacher_native_changes=int(challenger.sum()),
                    changed_decision_mismatches=int(bad.sum()),unchanged_decision_mismatches=int((mismatch&~challenger).sum()),partitions=partitions,
                    lost_teacher_correct=int(lost.sum()),lost_teacher_rescues=int(lost_rescue.sum()),
                    recovered_lost_teacher_correct=int((lost&(patched==truth)).sum()),recovered_lost_teacher_rescues=int((lost_rescue&(patched==truth)).sum()),
                    repair_changed_student=int((patched!=student).sum()),repair_correct_to_wrong=int(((student==truth)&(patched!=truth)).sum()),
                    repair_wrong_to_correct=int(((student!=truth)&(patched==truth)).sum()))
                rows.append(row)
                for k,i in enumerate(ids):
                    events.append(dict(task_id=tid,dataset=task['dataset'],condition=c,split=split,row=int(i),truth=int(truth[k]),native=int(aa[k]),teacher_fused=int(bb[k]),student_fused=int(student[k]),repaired=int(patched[k]),
                        teacher_pair=float(arrays[stem+'__pair_teacher'][i]),student_pair=float(delta[k]),native_gap=float(gap[k]),KL=float(arrays[stem+'__kl'][i]),
                        direction_squared_error=float(arrays[stem+'__direction_mse'][i]),angle=float(arrays[stem+'__angle'][i])))
    aggregates={}
    for split in cfg['splits']:
        aggregates[split]={}
        for c in cfg['conditions']:
            rr=[r for r in rows if r['split']==split and r['condition']==c]
            out={k:{v:sum(r[k][v] for r in rr) for v in ['correct','n','rescues','breaks']} for k in ['native','teacher','student','repair']}
            out.update({k:sum(r[k] for r in rr) for k in ['native_context_teacher_agreement','teacher_native_changes','changed_decision_mismatches','unchanged_decision_mismatches','lost_teacher_correct','lost_teacher_rescues','recovered_lost_teacher_correct','recovered_lost_teacher_rescues','repair_changed_student','repair_correct_to_wrong','repair_wrong_to_correct']})
            out['partitions']={k:sum(r['partitions'][k] for r in rr) for k in ['reversed_pair','insufficient_margin','third_class']}
            out['mean_KL']=float(np.mean([r['mean_KL'] for r in rr]));out['mean_direction_squared_error']=float(np.mean([r['mean_direction_squared_error'] for r in rr]))
            rc=[sum(r['random_controls'][j]['correct'] for r in rr) for j in range(cfg['random_controls'])]
            out['random_control_correct_counts']=rc;out['random_control_mean_correct']=float(np.mean(rc));out['random_control_range']=[min(rc),max(rc)]
            aggregates[split][c]=out
    # Reproduce every prior primary4 E outcome, including both control arms.
    for c, key in [('teacher_reference','teacher_reference'),('native_rank_teacher_confidence','native_rank_teacher_confidence')]:
        assert aggregates['E'][c]['student']==previous['aggregates']['primary4'][key]['logit_direction_half']
        assert aggregates['E'][c]['teacher']==previous['aggregates']['primary4']['actual_teacher']['logit_direction_half']
    audit=dict(status='passed',historical_score_identities=identities,independent_scalar_repairs=scalar_checks,
        matched_rotation_max_dot_error=max_angle_error,prior_E_count_identities=4,per_image_event_rows=len(events),
        no_label_inputs_to_pair_selection_or_repair=True,no_fits_or_forwards=True)
    write(run/'events.json',events)
    result=dict(status='completed_audited_pending_interpretation',date=cfg['date'],run=str(run.relative_to(ROOT)),config=cfg,
        aggregates=aggregates,episodes=rows,audit=audit,
        resources=dict(CPU_seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=0,new_model_forwards=0),
        confirmation=False,new_method_claim=False,goal_complete=False)
    assert result['resources']['peak_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'result.json',result)
    print(json.dumps(dict(run=result['run'],aggregates=aggregates,audit=audit,resources=result['resources'])),flush=True)


if __name__=='__main__':
    main()
