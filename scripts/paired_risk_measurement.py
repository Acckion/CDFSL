"""Fixed-head dependence and exact conditional finite audit-sample accounting."""
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/paired_risk_measurement.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(-1, keepdims=True)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.isfinite(x).all() and (n > 1e-12).all()
    return x / n


def count(a, b, t, y):
    aa, bb, tt = a == y, b == y, t == y
    return dict(n=int(aa.size), native_correct=int(aa.sum()), teacher_correct=int(tt.sum()),
        fusion_correct=int(bb.sum()), rescues=int((~aa & bb).sum()), breaks=int((aa & ~bb).sum()),
        native_wrong_teacher_right=int((~aa & tt).sum()), native_right_teacher_wrong=int((aa & ~tt).sum()),
        both_wrong=int((~aa & ~tt).sum()), both_wrong_fusion_correct=int((~aa & ~tt & bb).sum()),
        both_correct_fusion_wrong=int((aa & tt & ~bb).sum()))


def convolve(a, b):
    out = np.zeros((a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1))
    for i, j in np.argwhere(b):
        out[i:i+a.shape[0], j:j+a.shape[1]] += b[i, j] * a
    return out


def finite_moments(w):
    folds, classes, n = w.shape
    mean, variance = 0., 0.
    for c in range(classes):
        v = np.asarray(w[:, c], float)
        centered = v - v.mean(1, keepdims=True)
        cov = centered @ centered.T / n
        mean += v.mean(1).sum()
        variance += np.trace(cov) - (cov.sum() - np.trace(cov)) / (n - 1)
    return float(mean), float(variance)


def finite_distribution(a, d, assignments):
    folds, classes, n = a.shape
    assert a.shape == d.shape and assignments.shape[1] == folds
    joint = np.ones((1, 1)); histograms = []
    for c in range(classes):
        ac = a[np.arange(folds)[None, :], c, assignments].sum(1)
        dc = d[np.arange(folds)[None, :], c, assignments].sum(1)
        hist = np.bincount(ac * (2*folds+1) + dc + folds,
                          minlength=(folds+1)*(2*folds+1)).reshape(folds+1, 2*folds+1)
        histograms.append(hist)
        joint = convolve(joint, hist / len(assignments))
    total = folds * classes
    av = np.arange(total+1)[:, None]; dv = np.arange(-total, total+1)[None, :]
    assert abs(joint.sum() - 1) < 1e-12
    moments = {}
    for name, vv, ww in [('native', av, a), ('gain', dv, d), ('fusion', av+dv, a+d)]:
        mean, var = finite_moments(ww)
        np.testing.assert_allclose((joint*vv).sum(), mean, atol=1e-11, rtol=0)
        np.testing.assert_allclose((joint*(vv-mean)**2).sum(), var, atol=1e-10, rtol=0)
        # All three outcomes are integer-valued; central ranges are reference quantiles, not CIs.
        grid = np.arange(-total, total+1) if name == 'gain' else np.arange(total+1)
        dist = np.array([joint[np.broadcast_to(vv, joint.shape) == k].sum() for k in grid])
        cdf = np.cumsum(dist)
        bounds = [int(grid[min(np.searchsorted(cdf, q), len(grid)-1)]) for q in [.025, .975]]
        moments[name] = dict(expected_count=mean, variance_count=var,
            expected_percent=100*mean/total, SD_pp=100*np.sqrt(max(var, 0))/total,
            central95_reference_count=bounds, central95_reference_pp=[100*x/total for x in bounds])
    return joint, np.array(histograms), moments


def smoke():
    p = np.fromiter(itertools.chain.from_iterable(itertools.permutations(range(5), 2)), dtype=np.uint8).reshape(-1, 2)
    a = np.array([[[0, 1, 1, 0, 1], [1, 0, 0, 1, 0]], [[1, 0, 1, 0, 0], [0, 1, 1, 0, 1]]], dtype=np.int8)
    d = 1 - 2*a
    joint, _, _ = finite_distribution(a, d, p)
    brute = np.zeros_like(joint)
    for first, second in itertools.product(p, repeat=2):
        chosen = np.array([first, second]).T
        ac = int(a[np.arange(2)[:, None], np.arange(2)[None, :], chosen].sum())
        dc = int(d[np.arange(2)[:, None], np.arange(2)[None, :], chosen].sum())
        brute[ac, dc+4] += 1
    np.testing.assert_allclose(joint, brute/len(p)**2, atol=1e-14, rtol=0)
    return dict(status='passed', exact_small_bruteforce=True, analytic_moments=True)


def main():
    start = time.monotonic(); cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU cap')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_main_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    preflight = smoke()
    nr, tr, fs = [ROOT/cfg[k] for k in ['native_run', 'teacher_run', 'fold_source']]
    assert read(nr/'audit.json')['status'] == 'passed'
    tasks = read(fs/'tasks.json'); records = read(nr/'records.json')
    assert len(tasks) == 8 and len(records) == 40
    files = [CONFIG, ROOT/cfg['literature'], fs/'tasks.json', fs/'images.json', fs/'full_conditions.jsonl',
             nr/'registration.json', nr/'records.json', nr/'audit.json', nr/'summary.json',
             nr/'native_score_bank.npz', nr/'analysis_predictions.npz', tr/'registration.json',
             tr/'profiles_and_scores.npz']
    files.extend(nr/r['output'] for r in records)
    for dirname in cfg['older_query_runs']:
        r = ROOT/dirname
        files.extend([r/'metadata.json', r/'tasks.json', r/'images.json'])
        files.extend(sorted((r/'full_outputs').glob('*.npz')))
        if (r/'full_models.jsonl').exists(): files.append(r/'full_models.jsonl')
    pins = {str(p.relative_to(ROOT)): sha(p) for p in files}
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_paired_risk_measurement')
    run.mkdir(); (run/'source').mkdir()
    for p in [Path(__file__).resolve(), ROOT/'scripts/audit_paired_risk_measurement.py', CONFIG, ROOT/cfg['literature']]:
        shutil.copy2(p, run/'source'/p.name)
    registration = dict(status='registered_before_pairing_and_audit_distribution_outcomes', UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg, config_sha256=sha(CONFIG), input_hashes=pins,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(), ROOT/'scripts/audit_paired_risk_measurement.py']},
        command=[sys.executable, *sys.argv], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version, numpy=np.__version__, environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        inherited_model_and_data_provenance=str((nr/'registration.json').relative_to(ROOT)),
        old_data_exposed=True, target_query_label_fitting=False, GPU_seconds=0, random_seed=None)
    write(run/'registration.json', registration); write(run/'smoke.json', preflight)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=ROOT))
    (run/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','--disable-pip-version-check','freeze']))
    permutations = np.array(list(itertools.permutations(range(5))), dtype=np.uint8)
    assignments = np.fromiter(itertools.chain.from_iterable(itertools.permutations(range(15),5)),dtype=np.uint8).reshape(-1,5)
    assert assignments.shape == (360360, 5)
    output, rows, inventory = {}, [], []
    with np.load(nr/'native_score_bank.npz') as ns, np.load(tr/'profiles_and_scores.npz') as ts, np.load(nr/'analysis_predictions.npz') as prev:
        for task in tasks:
            tid = task['task_id']; native = ns[tid+'__native4_query'].astype(float)
            teacher = ts[tid+'__teacher_logits'][:, 25:].astype(float)
            ex = np.exp(teacher-teacher.max(-1,keepdims=True)); teacher_unit = norm(np.log(ex/ex.sum(-1,keepdims=True)))
            aa = native.argmax(-1); tt = teacher.argmax(-1)
            bb = (norm(native)[:,None,:,:] + teacher_unit[None,:,:,:]).argmax(-1)
            diagonal = bb[np.arange(5),np.arange(5)]
            np.testing.assert_array_equal(aa.ravel(), prev[tid+'__query_N4_Tsingle__A'])
            np.testing.assert_array_equal(diagonal.ravel(), prev[tid+'__query_N4_Tsingle__B'])
            output[tid+'__pair_predictions'] = bb
            output[tid+'__native_predictions'] = aa
            output[tid+'__teacher_predictions'] = tt
            # Predictions are frozen before any new outcome accounting.
    np.savez_compressed(run/'predictions.npz', **output)
    write(run/'predictions_frozen_before_truth_join.json', dict(predictions_sha256=sha(run/'predictions.npz'), old_data_exposed=True, target_query_label_fitting=False))
    y = np.arange(75)//15
    with np.load(nr/'native_score_bank.npz') as ns, np.load(nr/'analysis_predictions.npz') as prev:
        for task in tasks:
            tid = task['task_id']; aa=output[tid+'__native_predictions'];tt=output[tid+'__teacher_predictions']; bb=output[tid+'__pair_predictions']
            cells = [[count(aa[h],bb[h,f],tt[f],y) for f in range(5)] for h in range(5)]
            fc = np.array([[x['fusion_correct'] for x in row] for row in cells]); ac=(aa==y).sum(1)
            permutation_correct = fc[np.arange(5)[None,:], permutations].sum(1)
            identity = int(fc.trace()); native_correct=int(ac.sum()); full_mean=float(fc.mean()*5)
            off_mean=float(fc[~np.eye(5,dtype=bool)].mean()*5)
            diagonal=bb[np.arange(5),np.arange(5)]
            wa=(aa==y).astype(np.int8).reshape(5,5,15)
            wd=(diagonal==y).astype(np.int8).reshape(5,5,15)-wa
            joint,hist,moments=finite_distribution(wa,wd,assignments)
            support_a=prev[tid+'__support_N4_Tsingle__A']; support_b=prev[tid+'__support_N4_Tsingle__B'];sy=np.arange(25)//5
            sa=int((support_a==sy).sum()); sd=int((support_b==sy).sum())-sa
            dgrid=np.arange(-25,26); marginal=joint.sum(0)
            mean_d=moments['gain']['expected_count']
            reference=dict(support_native_correct=sa,support_fusion_gain_count=sd,
                support_fusion_gain_pp=sd*4,
                reference_mass_gain_at_or_below_observed=float(marginal[dgrid<=sd].sum()),
                reference_mass_gain_at_or_above_observed=float(marginal[dgrid>=sd].sum()),
                reference_mass_native_at_or_above_observed=float(joint[sa:,:].sum()),
                reference_mass_gain_opposite_sign=float(marginal[dgrid*mean_d<0].sum()),
                reference_mass_zero_gain=float(marginal[dgrid==0].sum()),
                observation_is_not_a_calibrated_p_value=True)
            output[tid+'__audit_joint']=joint; output[tid+'__audit_class_histograms']=hist
            output[tid+'__permutation_correct']=permutation_correct
            row=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],query_assignments=75,
                cell_counts=cells,
                coupling=dict(native_correct=native_correct,teacher_correct=int((tt==y).sum()),diagonal_fusion_correct=identity,
                    all_pairing_expected_fusion_correct=full_mean,offdiagonal_expected_fusion_correct=off_mean,
                    diagonal_gain_pp=100*(identity-native_correct)/375,
                    uniform_permutation_minus_diagonal_pp=100*(full_mean-identity)/375,
                    offdiagonal_minus_diagonal_pp=100*(off_mean-identity)/375,
                    permutation_correct_range=[int(permutation_correct.min()),int(permutation_correct.max())],
                    permutation_gain_central95_reference_pp=(100*(np.quantile(permutation_correct,[.025,.975])-native_correct)/375).tolist(),
                    direct_teacher_replacement_gain_invariant_pp=100*((tt==y).sum()-native_correct)/375),
                audit_moments=moments,audit_reference=reference)
            assert all(x['both_correct_fusion_wrong']==0 for rr in cells for x in rr)
            assert abs(permutation_correct.mean()-full_mean)<1e-10
            assert abs(moments['gain']['expected_percent']-row['coupling']['diagonal_gain_pp'])<1e-10
            rows.append(row)
            for dirname in cfg['older_query_runs']:
                old=ROOT/dirname; oldkey='query_logits' if 'support_subbagging' in dirname else 'query_native'
                oldtasks={t['task_id']:t for t in read(old/'tasks.json')}
                assert oldtasks[tid]['image_keys']==task['image_keys']
                for fold in range(5):
                    p=old/'full_outputs'/f'{tid}_fold{fold}.npz'
                    if not p.exists():continue
                    with np.load(p) as z: oldscores=z[oldkey].astype(float)
                    latest=ns[tid+'__native4_query'][fold].astype(float)
                    teacher=output[tid+'__teacher_predictions'][fold]
                    # Use exact pinned teacher logits for old-cache endpoint sensitivity.
                    with np.load(tr/'profiles_and_scores.npz') as z:
                        tz=z[tid+'__teacher_logits'][fold,25:].astype(float)
                    ob=(norm(oldscores)+norm(tz)).argmax(-1)
                    inventory.append(dict(old_run=dirname,task_id=tid,fold=fold,query_assignments=75,
                        score_max_absolute_error=float(np.max(np.abs(oldscores-latest))),scores_bitexact=bool(np.array_equal(oldscores,latest)),
                        native_prediction_changes=int((oldscores.argmax(-1)!=aa[fold]).sum()),fusion_prediction_changes=int((ob!=diagonal[fold]).sum()),
                        old_native_correct=int((oldscores.argmax(-1)==y).sum()),new_native_correct=int((aa[fold]==y).sum()),
                        old_fusion_correct=int((ob==y).sum()),new_fusion_correct=int((diagonal[fold]==y).sum())))
    np.savez_compressed(run/'outputs.npz', **output)
    assert pins=={p:sha(ROOT/p) for p in pins}
    hwm=int(next(s.split()[1] for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('VmHWM:')))*1024
    assert hwm <= cfg['budget']['host_memory_MiB']*1024**2
    summary=dict(status='completed_pending_independent_audit',episodes=rows,cache_inventory=inventory,
        aggregate=dict(query_assignments=600,query_head_assignments_diagonal=3000,query_head_assignments_all_pairs=15000,
            diagonal_fusion_correct=sum(r['coupling']['diagonal_fusion_correct'] for r in rows),
            uniform_permutation_expected_fusion_correct=sum(r['coupling']['all_pairing_expected_fusion_correct'] for r in rows),
            uniform_permutation_minus_diagonal_pp=float(np.mean([r['coupling']['uniform_permutation_minus_diagonal_pp'] for r in rows])),
            mean_gain_audit_SD_pp=float(np.mean([r['audit_moments']['gain']['SD_pp'] for r in rows]))),
        resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm,GPU_seconds=0,new_neural_fits=0,new_risk_fits=0,new_images=0),
        target_query_label_fitting=False,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',summary)
    print(str(run.relative_to(ROOT)),flush=True)
    for r in rows:print(r['task_id'],json.dumps(dict(coupling=r['coupling'],gain=r['audit_moments']['gain'],reference=r['audit_reference']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
