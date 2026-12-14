"""Locate reference effects in fixed teacher statistics, without choosing a method."""
from datetime import datetime, timezone
import itertools
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import unit, unit_logit, probability, hwm


CONFIG = ROOT / 'experiments/configs/teacher_reference_moments.json'
RUN_PATH = None
TOL = 1e-10
FACTOR = {'origin': 1, 'class_contrasts': 2, 'within_residuals': 4}


def statistics(reference, ids):
    x = reference[ids]
    y = ids // 5
    means = np.stack([x[y == c].mean(0) for c in range(5)])
    origin = means.mean(0)
    contrast = means - origin
    residual = x - means[y]
    assert np.max(np.abs(contrast.sum(0))) < 2e-14
    assert max(np.max(np.abs(residual[y == c].sum(0))) for c in range(5)) < 2e-14
    return origin, contrast, residual, x - origin


def all_logits(original, replacement, evaluation):
    outputs = np.zeros((8, 5, len(evaluation), 5), np.float64)
    errors = dict(endpoint_scatter=0., dual_vs_moments=0., scatter_identity=0.,
                  origin_constant=0., endpoint=0.)
    for f in range(5):
        ids = np.array([i for i in range(25) if i % 5 != f])
        labels = ids // 5
        yc = np.eye(5)[labels] - .2
        stats = [statistics(r, ids) for r in [original, replacement]]
        _, singular, vh = np.linalg.svd(np.vstack([s[3] for s in stats]), full_matrices=False)
        rank = int((singular > max(40, original.shape[1]) * np.finfo(float).eps * singular[0]).sum())
        basis = vh[:rank].T
        for c, w in itertools.product(range(2), repeat=2):
            d = stats[c][1]
            r = stats[w][2]
            h = r + d[labels]
            s2 = float(np.mean(np.sum(h*h, axis=1)))
            beta = 4 * h.T @ np.linalg.solve(h @ h.T + .8*s2*np.eye(20), yc)
            rq, dq = r @ basis, d @ basis
            scatter = rq.T @ rq + 4*dq.T @ dq
            hq = h @ basis
            errors['scatter_identity'] = max(errors['scatter_identity'],
                float(np.max(np.abs(scatter - hq.T @ hq))))
            beta_check = basis @ np.linalg.solve(scatter + .8*s2*np.eye(rank), 16*dq.T)
            errors['dual_vs_moments'] = max(errors['dual_vs_moments'],
                float(np.max(np.abs(beta-beta_check))))
            if c == w:
                errors['endpoint_scatter'] = max(errors['endpoint_scatter'],
                    float(np.max(np.abs(h-stats[c][3]))))
            for g in range(2):
                mask = g + 2*c + 4*w
                outputs[mask, f] = (evaluation-stats[g][0]) @ beta + .8
            delta = outputs[1+2*c+4*w, f] - outputs[2*c+4*w, f]
            expected = (stats[0][0]-stats[1][0]) @ beta
            errors['origin_constant'] = max(errors['origin_constant'],
                float(np.max(np.abs(delta - expected[None]))))
        assert max(errors.values()) < 3e-11, errors
    return outputs, errors


def allocation(values):
    """Exact three-factor Shapley allocation; interactions remain in the table."""
    ans = {}
    for name, bit in FACTOR.items():
        total = 0.
        for mask in range(8):
            if mask & bit:
                continue
            count = mask.bit_count()
            weight = math.factorial(count)*math.factorial(2-count)/math.factorial(3)
            total += weight*(values[mask | bit]-values[mask])
        ans[name] = float(total)
    assert abs(sum(ans.values()) - (values[7]-values[0])) < 3e-11
    return ans


def pair_entry(tid, i, a, b, logits, probs, preds, fused):
    values = np.log(probs[:, i, a])-np.log(probs[:, i, b])
    votes = (logits[:, :, i, a]-logits[:, :, i, b] > TOL).sum(1)
    return dict(task_id=tid, image_row=int(i), native_class=a, other_class=b,
        mean_probability_logodds=values.tolist(), positive_head_votes=votes.tolist(),
        shapley=allocation(values), teacher_class=preds[:, i].tolist(),
        fused_class=fused[:, i].tolist(),
        single_swap_prefers_native={name: bool(values[bit] > TOL) for name, bit in FACTOR.items()},
        leave_block_old_prefers_native={name: bool(values[7 ^ bit] > TOL) for name, bit in FACTOR.items()})


def main():
    global RUN_PATH
    begin = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    curated_path = ROOT / cfg['parent_result']
    curated = read(curated_path)
    parent = ROOT / curated['run']
    assert sha(parent/'summary.json') == curated['summary_sha256']
    assert sha(ROOT/curated['source']) == curated['source_sha256']
    pm = read(parent/'summary.json')
    previous_config = read(parent/'registration.json')['config']
    source_run = ROOT / previous_config['source_run']
    feature_run = ROOT / previous_config['feature_run']
    tasks = {r['task_id']: r for r in read(source_run/'tasks.json')}
    inputs = {r['task_id']: r for r in read(source_run/'inputs.json')}
    splits = read(source_run/'splits.json')
    references = read(parent/'references_frozen_before_fitting.json')['references']
    pins = read(parent/'final_input_hashes.json')
    assert pins == {p: sha(p) for p in pins}
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_reference_moments')
    run.mkdir(); RUN_PATH = run
    (run/'source').mkdir()
    for p in [Path(__file__).resolve(), CONFIG, ROOT/cfg['literature'], ROOT/'docs/EXPERIMENT_RULES.md', ROOT/'AGENTS.md']:
        shutil.copy2(p, run/'source'/p.name)
    git_diff = subprocess.check_output(['git','diff','--binary'],cwd=ROOT)
    (run/'tracked_dirty.diff').write_bytes(git_diff)
    registration = dict(status='registered_before_factor_outputs',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg, config_sha256=sha(CONFIG),source_sha256=sha(Path(__file__)),
        source_helpers={str(p):sha(p) for p in [ROOT/'scripts/teacher_reference_span.py',ROOT/'scripts/run_kd_readout_replication.py']},
        literature_sha256=sha(ROOT/cfg['literature']),parent_summary_sha256=sha(parent/'summary.json'),
        parent_predictions_sha256=sha(parent/'predictions.npz'),parent_curated_sha256=sha(curated_path),
        span_curated_sha256=sha(ROOT/cfg['span_result']),
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        tracked_dirty_sha256=sha(run/'tracked_dirty.diff'),python=sys.version,numpy=np.__version__,platform=platform.platform(),
        thread_environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        outcome_exposure='All tasks and references inherited, previously inspected development data.',
        normalization='Actual vectors unit normalized before moments; virtual hybrid statistics are not renormalized.')
    write(run/'registration.json',registration)
    with np.load(parent/'predictions.npz',allow_pickle=False) as z:previous={k:z[k] for k in z.files}
    cache = {}
    def data(path):
        key=str(path)
        if key not in cache:
            assert sha(path)==pins[key]
            with np.load(path,allow_pickle=False) as z:cache[key]=unit(z['V'])
        return cache[key]
    bank, checks = {}, []
    for tid, ref in references.items():
        x = data(feature_run/'features'/(tid+'.npz'))
        rr = np.stack([data(Path(r['feature_path']))[r['row']] for r in ref['source_rows']])
        assert all(0 <= r['row'] < 25 for r in ref['source_rows'])
        z, errors = all_logits(x[:25],rr,x)
        for mask,name in [(0,'old'),(7,'replacement')]:
            errors['endpoint']=max(errors['endpoint'],float(np.max(np.abs(z[mask]-previous[tid+'__'+name+'_logits']))))
        assert max(errors.values()) < 3e-11, (tid,errors)
        probs = probability(z).mean(1)
        teacher = probs.argmax(-1)
        native_path=Path(inputs[tid]['native']['path'])
        assert sha(native_path)==pins[str(native_path)]
        with np.load(native_path,allow_pickle=False) as zz:native_logits=np.asarray(zz['original'],np.float64)
        fused = (unit_logit(np.log(probs))+unit_logit(native_logits)[None]).argmax(-1)
        for mask,name in [(0,'old'),(7,'replacement')]:
            np.testing.assert_array_equal(teacher[mask],previous[tid+'__'+name+'_teacher'])
            np.testing.assert_array_equal(fused[mask],previous[tid+'__'+name+'_fused'])
        for name,value in [('logits',z),('probability',probs),('teacher',teacher),('fused',fused),('native',native_logits.argmax(-1))]:
            bank[tid+'__'+name]=value
        checks.append(dict(task_id=tid,errors=errors,checked_heads=20))
    np.savez_compressed(run/'factor_predictions.npz',**bank)
    write(run/'factors_frozen_before_truth_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        outputs_sha256=sha(run/'factor_predictions.npz'),checks=checks,old_outcomes_exposed=True,
        factor_selection_by_query_labels=False))
    inherited={(c['task_id'],c['image_row']):c for c in pm['previous_extra_native_break_cases']}
    episodes,pairs,cases=[],[],[]
    for tid in references:
        task=tasks[tid]; ids=np.array(splits[tid]['E'])
        truth=np.array([c for c,imgs in enumerate(task['assignments']['query']) for _ in imgs])[ids-25]
        logits,probs,pred,fused,native=[bank[tid+'__'+k] for k in ['logits','probability','teacher','fused','native']]
        correct={str(mask):dict(teacher=int((pred[mask,ids]==truth).sum()),fused=int((fused[mask,ids]==truth).sum())) for mask in range(8)}
        episodes.append(dict(task_id=tid,dataset=task['dataset'],n=len(ids),native=int((native[ids]==truth).sum()),correct=correct))
        for j,i in enumerate(ids):
            a,b=int(native[i]),int(fused[0,i])
            if a != b and np.all(logits[0,:,i,b]-logits[0,:,i,a] > TOL):
                entry=pair_entry(tid,i,a,b,logits,probs,pred,fused)
                entry['truth']=int(truth[j])
                entry['group']='helpful' if b==truth[j] else ('harmful' if a==truth[j] else 'wrong_to_wrong')
                pairs.append(entry)
            if (tid,int(i)) in inherited:
                k=int(inherited[tid,int(i)]['teacher'])
                entry=pair_entry(tid,i,a,k,logits,probs,pred,fused)
                entry['truth']=int(truth[j]);entry['inherited_case']=inherited[tid,int(i)]
                cases.append(entry)
    assert len(cases)==4 and len(pairs)==66
    groups={}
    for group in ['helpful','harmful','wrong_to_wrong']:
        rows=[p for p in pairs if p['group']==group]
        corrected=[p for p in rows if p['mean_probability_logodds'][7] > TOL]
        groups[group]=dict(n=len(rows),prefers_native={str(m):sum(p['mean_probability_logodds'][m]>TOL for p in rows) for m in range(8)},
            full_reversal_n=len(corrected),full_reversal_single_swap={k:sum(p['single_swap_prefers_native'][k] for p in corrected) for k in FACTOR},
            full_reversal_leave_block_old={k:sum(p['leave_block_old_prefers_native'][k] for p in corrected) for k in FACTOR},
            full_reversal_shapley_mean={k:float(np.mean([p['shapley'][k] for p in corrected])) if corrected else None for k in FACTOR})
    aggregate={str(m):{k:sum(r['correct'][str(m)][k] for r in episodes) for k in ['teacher','fused']} for m in range(8)}
    assert pins=={p:sha(p) for p in pins}
    resources=dict(CPU_wall_seconds=time.monotonic()-begin,peak_host_RSS_bytes=hwm(),
        raw_ru_maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        GPU_seconds=0,new_visual_forwards=0,new_neural_fits=0,new_reference_families=0,
        teacher_head_solutions=300,independent_moment_checks=300,logit_arrays=600)
    assert resources['CPU_wall_seconds'] < cfg['budget']['CPU_wall_seconds']
    assert resources['peak_host_RSS_bytes'] < cfg['budget']['host_memory_MiB']*2**20
    summary=dict(status='completed_checked',UTC=datetime.now(timezone.utc).isoformat(),
        config_sha256=sha(CONFIG),registration_sha256=sha(run/'registration.json'),
        predictions_sha256=sha(run/'factor_predictions.npz'),checks=checks,episodes=episodes,
        aggregate_correct=aggregate,n=525,native_correct=sum(r['native'] for r in episodes),
        groups=groups,pairs=pairs,focused_cases=cases,resources=resources,
        limitations=cfg['interpretation'],new_method_claim=False,goal_complete=False)
    write(run/'summary.json',summary);timer(0)
    print(__import__('json').dumps(dict(run=str(run.relative_to(ROOT)),aggregate=aggregate,groups=groups,
        focused=[{k:c[k] for k in ['task_id','image_row','mean_probability_logodds','shapley','fused_class','single_swap_prefers_native','leave_block_old_prefers_native']} for c in cases],resources=resources),ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        if RUN_PATH is not None:
            write(RUN_PATH/'failure.json',dict(status='technical_failure',type=type(error).__name__,message=str(error),peak_host_RSS_bytes=hwm()))
        timer(0)
        raise
