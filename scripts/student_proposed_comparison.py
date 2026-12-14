"""Audit teacher and actual-student preferences on native-only proposals."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
from teacher_head_transport import ROOT, read, write, sha, data, unit_log, counts

CONFIG = ROOT/'experiments/configs/student_proposed_comparison.json'


def propose(native, teacher):
    pair = np.argsort(-native, axis=1, kind='stable')[:, :2]
    margin = teacher[np.arange(len(pair)), pair[:, 1]]-teacher[np.arange(len(pair)), pair[:, 0]]
    prediction = pair[np.arange(len(pair)), (margin > 1e-12).astype(int)]
    return pair, margin, prediction


def bootstrap(diff, seed=20261022):
    assert diff.shape == (4, 15)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 15, size=(8000, 4, 15))
    b = np.take_along_axis(np.broadcast_to(diff, (8000, 4, 15)), idx, 2).mean((1, 2))*100
    return {'mean_pp': float(diff.mean()*100), 'development_CI97_5_pp': np.quantile(b, [.0125, .9875]).tolist()}


def smoke():
    n = np.array([[4, 3, 2, 1, 0], [4, 3, 2, 1, 0], [4, 3, 2, 1, 0.]])
    t = np.array([[1, 3, 5, 0, 0], [5, 3, 7, 0, 0], [3, 3, 7, 0, 0.]])
    p, m, y = propose(n, t)
    np.testing.assert_array_equal(y, [1, 0, 0])
    np.testing.assert_array_equal(propose(n, t+7)[2], y)
    return dict(status='passed', teacher_outside_proposals_ignored=True, exact_ties_keep_native=True, no_labels_in_proposal_or_prediction=True)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic(); cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Fixed CPU budget')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_seconds'])
    parent = ROOT/cfg['parent']; teacher = ROOT/cfg['teacher_cache']; actual = ROOT/cfg['actual_student_parent']
    pr = read(parent/'result.json'); am = read(actual/'metadata.json')
    assert pr['audit']['status'] == 'passed' and pr['audit']['exact_teacher_all100_controls'] == 64
    assert am['status'] == 'completed_audited'
    assert sha(parent/'predictions.npz') == read(parent/'predictions_frozen_before_accuracy.json')['predictions_sha256']
    tasks = read(parent/'tasks.json'); tt = {t['task_id']: t for t in read(teacher/'tasks.json')}
    at = {t['task_id']: t for t in read(actual/'tasks.json')}; splits = read(actual/'splits.json')
    heads = {r['task_id']: r for r in read(teacher/'inputs.json')}
    pins = {}
    for folder, names in [(parent, ['registration.json','result.json','tasks.json','predictions.npz','predictions_frozen_before_accuracy.json']),
                          (teacher, ['inputs.json','tasks.json','metadata.json']),
                          (actual, ['metadata.json','tasks.json','splits.json','scores.npz','audit.json'])]:
        for f in names: pins[str(folder/f)] = sha(folder/f)
    for t in tasks:
        tid = t['task_id']; assert t['assignments'] == tt[tid]['assignments'] and t['image_keys'] == tt[tid]['image_keys']
        if tid in at: assert t['image_keys'] == at[tid]['image_keys'] and t['assignments'] == at[tid]['assignments']
        hp = teacher/heads[tid]['head_path']; assert sha(hp) == heads[tid]['head_sha256']; pins[str(hp)] = sha(hp)
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_student_proposed_comparison'); run.mkdir()
    sources = ['scripts/student_proposed_comparison.py','scripts/teacher_head_transport.py',str(CONFIG.relative_to(ROOT)),cfg['literature'],'docs/EXPERIMENT_RULES.md']
    for f in sources:
        out = run/'source'/f; out.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/f, out)
    reg = dict(status='registered_before_new_proposal_predictions', UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
               input_sha256=pins, source_sha256={f:sha(ROOT/f) for f in sources}, git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
               command=[sys.executable,*sys.argv], python=sys.version, numpy=np.__version__,
               environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
               formal_outcomes_opened=False, confirmation=False, new_method_claim=False, goal_complete=False)
    write(run/'registration.json', reg); write(run/'tasks.json', tasks)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    try:
        controls = smoke(); old = data(parent/'predictions.npz'); state = data(actual/'scores.npz'); arrays = {}; checks = []
        for task in tasks:
            tid = task['task_id']; n = old[tid+'__native']; f = old[tid+'__teacher']; td = 2*f-n
            np.testing.assert_allclose(np.linalg.norm(td, axis=1), 1, atol=2e-12, rtol=0)
            h = data(teacher/heads[tid]['head_path']); z = 4*h['z']; e = np.exp(z-z.max(2,keepdims=True)); q = (e/e.sum(2,keepdims=True)).mean(0)
            # Full probability-mean teacher, including query rows25:100. S25 rows are unused.
            err = float(abs(unit_log(np.log(q))[25:]-td[25:]).max()); assert err < 2e-12, (tid,err)
            pair, margin, pred = propose(n, td)
            arrays[tid+'__pair'] = pair; arrays[tid+'__teacher_margin'] = margin
            arrays[tid+'__predictions'] = np.stack([n.argmax(1),pred,td.argmax(1),f.argmax(1)],1)
            checks.append(dict(task_id=tid,query_teacher_direction_max_error=err))
            if tid in at:
                np.testing.assert_allclose(unit_log(np.log(state[tid+'__native'])), n, atol=2e-12, rtol=0)
                np.testing.assert_allclose(unit_log(np.log(state[tid+'__teacher']))[25:], td[25:], atol=2e-12, rtol=0)
                for condition in ['teacher_reference','native_rank_teacher_confidence']:
                    p = state[tid+'__'+condition]; pp, mm, yy = propose(n, np.log(p)); assert np.array_equal(pp,pair)
                    arrays[tid+'__'+condition+'__margin'] = mm; arrays[tid+'__'+condition+'__rerank'] = yy
                    arrays[tid+'__'+condition+'__original_fused'] = (.5*(n+unit_log(np.log(p)))).argmax(1)
        np.savez_compressed(run/'predictions.npz', **arrays); write(run/'positive_controls.json', dict(synthetic=controls, teacher_reconstruction=checks))
        write(run/'predictions_frozen_before_accuracy.json', dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'predictions.npz'),controls_sha256=sha(run/'positive_controls.json')))
        reg['formal_outcomes_opened'] = True; write(run/'registration.json', reg)
        methods = ['native','teacher_top_two_rerank','teacher_unrestricted_top1','historical_teacher_fusion']; rows = []; contexts = []
        for task in tasks:
            tid = task['task_id']; ids = np.arange(25,100); truth = (ids-25)//15
            pred = arrays[tid+'__predictions'][ids]; pair = arrays[tid+'__pair'][ids]; native = pred[:,0]
            row = dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],methods={m:counts(pred[:,j],truth,native) for j,m in enumerate(methods)},
                       truth_in_proposals=int((pair==truth[:,None]).any(1).sum()), changes=int((pred[:,1]!=native).sum()),
                       rescued_with_wrong_teacher_top1=int(((pred[:,1]==truth)&(native!=truth)&(pred[:,2]!=truth)).sum()))
            rows.append(row)
            if tid in at:
                for split in ['U40','E']:
                    ii = np.array(splits[tid][split]); yy = (ii-25)//15; base = arrays[tid+'__predictions'][ii,0]; target = arrays[tid+'__predictions'][ii,1]
                    full = arrays[tid+'__predictions'][ii,3]; changed = target!=base
                    teacher_help = (target==yy)&(base!=yy); teacher_harm = (target!=yy)&(base==yy)
                    lost = (full==yy)&(base!=yy)&(arrays[tid+'__teacher_reference__original_fused'][ii]!=yy)
                    cs = dict(task_id=tid,dataset=task['dataset'],split=split,n=len(ii),native_correct=int((base==yy).sum()),
                              truth_in_proposals=int((arrays[tid+'__pair'][ii]==yy[:,None]).any(1).sum()),teacher=counts(target,yy,base),
                              teacher_changes=int(changed.sum()),teacher_helpful_changes=int(teacher_help.sum()),teacher_harmful_changes=int(teacher_harm.sum()),
                              original_missing_full_teacher_rescues=int(lost.sum()),original_missing_rescues_in_proposals=int((lost&(arrays[tid+'__pair'][ii]==yy[:,None]).any(1)).sum()),states={})
                    for c in ['teacher_reference','native_rank_teacher_confidence']:
                        sy = arrays[tid+'__'+c+'__rerank'][ii]; match = sy==target
                        cs['states'][c] = dict(restricted=counts(sy,yy,base),teacher_changes_retained=int((changed&match).sum()),
                                              helpful_changes_retained=int((teacher_help&match).sum()),harmful_changes_retained=int((teacher_harm&match).sum()),
                                              recovered_original_missing_full_teacher_rescues=int((lost&(sy==yy)).sum()))
                    contexts.append(cs)
        primary = [r for r in rows if r['episode_id'] in cfg['primary_episode_ids']]; assert len(primary)==60
        aggregate = {m:{k:sum(r['methods'][m][k] for r in primary) for k in ['correct','n','rescues','breaks']} for m in methods}
        for v in aggregate.values(): v['accuracy_percent'] = 100*v['correct']/v['n']
        contrasts = {}
        for ref in ['native','teacher_unrestricted_top1']:
            diff = np.array([[(r['methods']['teacher_top_two_rerank']['correct']-r['methods'][ref]['correct'])/75 for r in primary if r['dataset']==domain] for domain in cfg['datasets']])
            contrasts[ref] = bootstrap(diff)
        assert aggregate['native']['correct']==2953 and aggregate['historical_teacher_fusion']['correct']==3053
        result = dict(status='completed_pending_independent_audit',run=str(run.relative_to(ROOT)),date=cfg['date'],config=cfg,primary=aggregate,contrasts=contrasts,
                      proposal_coverage=dict(truth_in_proposals=sum(r['truth_in_proposals'] for r in primary),n=4500,
                                             rescued_with_wrong_teacher_top1=sum(r['rescued_with_wrong_teacher_top1'] for r in primary)),episodes=rows,actual_student_context=contexts,
                      resources=dict(CPU_seconds=time.monotonic()-start,CPU_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,GPU_seconds=0,new_encoder_forwards=0,new_neural_training=0),
                      confirmation=False,new_method_claim=False,goal_complete=False)
        assert result['resources']['CPU_RSS_GiB']<=cfg['budget']['host_memory_GiB']; write(run/'result.json',result)
        reg.update(status=result['status'],result_sha256=sha(run/'result.json')); write(run/'registration.json',reg)
        print(json.dumps({k:result[k] for k in ['run','primary','contrasts','proposal_coverage','resources']}),flush=True)
    except BaseException as exc:
        reg.update(status='technical_failure',failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),CPU_seconds=time.monotonic()-start));write(run/'registration.json',reg);raise


if __name__ == '__main__':
    main()
