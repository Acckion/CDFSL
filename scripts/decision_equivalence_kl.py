"""Label-free separation of scale and direction in archived teacher KL mismatch."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
from teacher_head_transport import ROOT, read, write, sha


CONFIG = ROOT / 'experiments/configs/decision_equivalence_kl.json'


def softmax(z):
    z = np.asarray(z, float); e = np.exp(z-z.max(-1, keepdims=True)); return e/e.sum(-1, keepdims=True)


def unit(z):
    z = np.asarray(z, float); z = z-z.mean(-1, keepdims=True)
    n = np.linalg.norm(z, axis=-1, keepdims=True); assert (n > 1e-12).all()
    return z/n


def project(q, p):
    q = np.asarray(q, float); p = np.asarray(p, float)
    assert q.shape == p.shape == (5,) and (q > 0).all() and (p > 0).all()
    q = q/q.sum(); p = p/p.sum()
    z = np.log(p); centered = z-z.mean(); n = np.linalg.norm(centered); assert n > 1e-12
    u = centered/n; target_mean = float(q@u)
    def derivative(t): return float(softmax(t*u)@u-target_mean)
    if target_mean <= 0:
        tau = 0.; boundary = True
    else:
        lo = 0.; hi = 1.; expansions = 0
        while derivative(hi) < 0:
            hi *= 2; expansions += 1; assert expansions < 60, 'Failed to bracket finite ray optimum'
        for _ in range(80):
            mid = (lo+hi)/2
            if derivative(mid) < 0: lo = mid
            else: hi = mid
        tau = (lo+hi)/2; boundary = False
    lp = tau*u; maximum = lp.max(); lp = lp-maximum-np.log(np.exp(lp-maximum).sum())
    raw = float(np.sum(q*(np.log(q)-np.log(p)))); invariant = float(np.sum(q*(np.log(q)-lp)))
    removable = raw-invariant; derivative_error = abs(derivative(tau)) if not boundary else max(0., -derivative(0.))
    assert min(raw, invariant, removable) >= -2e-13 and derivative_error < 2e-12
    return dict(raw_KL=raw, ray_invariant_KL=invariant, removable_scale_KL=removable,
                optimal_tau=tau, source_centered_logit_norm=float(n), boundary_infimum=boundary,
                optimality_error=derivative_error)


def smoke():
    z = np.array([-2., -1., .2, 1., 1.8]); z = unit(z)
    q = softmax(2.3*z); p = softmax(7*z); r = project(q, p)
    assert abs(r['optimal_tau']-2.3) < 1e-10 and abs(r['ray_invariant_KL']) < 1e-13
    reverse = project(softmax(-z), p); assert reverse['boundary_infimum']
    return dict(status='passed', known_tau_recovered=True, zero_KL_same_ray=True,
                opposite_direction_boundary_infimum_verified=True)


def rank_target(teacher, native):
    order = np.argsort(-native, axis=1, kind='stable'); values = np.sort(teacher, axis=1)[:, ::-1]
    target = np.zeros_like(teacher); np.put_along_axis(target, order, values, axis=1)
    np.testing.assert_array_equal(np.sort(target, axis=1), np.sort(teacher, axis=1))
    return target


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic(); cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU decision-equivalence budget')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_seconds'])
    parent = ROOT/cfg['parent']; raw_parent = ROOT/cfg['raw_training_parent']
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_decision_equivalence_kl'); run.mkdir()
    sources = ['scripts/decision_equivalence_kl.py', 'scripts/teacher_head_transport.py', str(CONFIG.relative_to(ROOT)), 'docs/literature/decision_equivalence_kl_20261022.json', 'docs/EXPERIMENT_RULES.md']
    for f in sources:
        dst = run/'source'/f; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/f, dst)
    pins = {}
    for folder, files in [(parent, ['metadata.json', 'scores.npz', 'tasks.json', 'splits.json', 'independent_execution_audit.json', 'independent_classification_audit.json', 'objective_contract/target_accounting.json']),
                          (raw_parent, ['metadata.json', 'targets.npz'])]:
        for f in files: pins[str((folder/f).relative_to(ROOT))] = sha(folder/f)
    reg = dict(status='registered_before_ray_fidelity_profiles', UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
               source_sha256={f:sha(ROOT/f) for f in sources}, input_sha256=pins,
               git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), command=[sys.executable, *sys.argv],
               python=sys.version, numpy=np.__version__, environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
               no_query_labels=True, no_new_classification_accuracy=True, teacher_E_access_diagnostic_only=True,
               parent_outcomes_previously_exposed=True, fidelity_profiles_summarized=False, confirmation=False, new_method_claim=False)
    write(run/'registration.json', reg)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    try:
        assert read(parent/'metadata.json')['status'] == 'completed_audited'
        for f in ['independent_execution_audit.json', 'independent_classification_audit.json']: assert read(parent/f)['status'] == 'passed'
        tasks = read(parent/'tasks.json'); splits = read(parent/'splits.json'); write(run/'tasks.json', tasks); write(run/'splits.json', splits)
        scores = dict(np.load(parent/'scores.npz', allow_pickle=False)); actual_targets = dict(np.load(raw_parent/'targets.npz', allow_pickle=False))
        positive = dict(synthetic=smoke(), self_teacher_ray_checks=0, equivalent_scale_checks=0,
                        maximum_direction_change=0., maximum_invariant_KL_change=0., standalone_numerical_tie_changes=0, fused_numerical_tie_changes=0)
        arrays = {}; target_bank = {}
        profile_fields = ['raw_KL', 'ray_invariant_KL', 'removable_scale_KL', 'optimal_tau', 'source_centered_logit_norm', 'boundary_infimum', 'optimality_error']
        ids = np.arange(25, 100)
        for task in tasks:
            tid = task['task_id']; teacher = scores[tid+'__teacher']; native = scores[tid+'__native']; rank = rank_target(teacher, native)
            np.testing.assert_array_equal(rank[splits[tid]['U40']], actual_targets[tid+'__native_rank_teacher_confidence'][splits[tid]['U40']])
            target_bank[tid+'__teacher'] = teacher; target_bank[tid+'__rank'] = rank
            gn = unit(np.log(native[ids]))
            for i in ids:
                self_ray = project(teacher[i], teacher[i]); assert abs(self_ray['ray_invariant_KL']) < 2e-13
                positive['self_teacher_ray_checks'] += 1
            for state in cfg['states']:
                p = scores[tid+'__'+state][ids]; q = rank[ids] if state == 'native_rank_teacher_confidence' else teacher[ids]
                values = [project(a, b) for a, b in zip(q, p)]
                raw_direction = unit(np.log(p)); original_fused = gn+raw_direction
                for scale in [.5, 2.]:
                    changed_p = softmax(scale*np.log(p)); changed_direction = unit(np.log(changed_p))
                    error = float(abs(changed_direction-raw_direction).max()); positive['maximum_direction_change'] = max(positive['maximum_direction_change'], error); assert error < 1e-12
                    oldsingle = p.argmax(1); newsingle = changed_p.argmax(1); oldfused = original_fused.argmax(1); newfused = (gn+changed_direction).argmax(1)
                    for j in np.flatnonzero(oldsingle != newsingle):
                        assert np.sort(p[j])[-1]-np.sort(p[j])[-2] < 1e-12; positive['standalone_numerical_tie_changes'] += 1
                    for j in np.flatnonzero(oldfused != newfused):
                        assert np.sort(original_fused[j])[-1]-np.sort(original_fused[j])[-2] < 1e-12; positive['fused_numerical_tie_changes'] += 1
                    for a, b, original in zip(q, changed_p, values):
                        check = project(a, b); err = abs(check['ray_invariant_KL']-original['ray_invariant_KL'])
                        positive['maximum_invariant_KL_change'] = max(positive['maximum_invariant_KL_change'], err); assert err < 1e-12
                        positive['equivalent_scale_checks'] += 1
                arrays[tid+'__'+state] = np.array([[v[f] for f in profile_fields] for v in values])
            arrays[tid+'__query_rows'] = ids
        np.savez_compressed(run/'fidelity_profiles.npz', **arrays); np.savez_compressed(run/'targets.npz', **target_bank)
        write(run/'positive_controls.json', positive)
        write(run/'profiles_frozen_before_summary.json', dict(UTC=datetime.now(timezone.utc).isoformat(), profiles_sha256=sha(run/'fidelity_profiles.npz'), targets_sha256=sha(run/'targets.npz'), fields=profile_fields, no_query_labels=True, no_new_accuracy=True))
        reg['fidelity_profiles_summarized'] = True; write(run/'registration.json', reg)
        rows = []
        for task in tasks:
            tid = task['task_id']
            for state in cfg['states']:
                matrix = arrays[tid+'__'+state]
                for split in ['U40', 'E']:
                    ix = np.array(splits[tid][split])-25; v = matrix[ix]
                    row = dict(task_id=tid, dataset=task['dataset'], state=state, split=split, n=len(ix),
                               target='own_native_ranked_teacher_multiset' if state == 'native_rank_teacher_confidence' else 'actual_teacher',
                               **{f:float(v[:,j].mean()) for j,f in enumerate(profile_fields) if f != 'boundary_infimum'},
                               boundary_infimum_count=int(v[:,5].sum()))
                    row['ratio_of_mean_removable_to_mean_raw_KL'] = row['removable_scale_KL']/row['raw_KL']
                    rows.append(row)
        aggregate = {}
        for state in cfg['states']:
            aggregate[state] = {}
            for split in ['U40', 'E']:
                rr = [r for r in rows if r['state'] == state and r['split'] == split]
                value = {k:float(np.mean([r[k] for r in rr])) for k in ['raw_KL', 'ray_invariant_KL', 'removable_scale_KL', 'optimal_tau', 'source_centered_logit_norm']}
                value['n'] = sum(r['n'] for r in rr); value['boundary_infimum_count'] = sum(r['boundary_infimum_count'] for r in rr)
                value['ratio_of_mean_removable_to_mean_raw_KL'] = value['removable_scale_KL']/value['raw_KL']; aggregate[state][split] = value
            aggregate[state]['E_minus_U'] = {k:aggregate[state]['E'][k]-aggregate[state]['U40'][k] for k in ['raw_KL', 'ray_invariant_KL', 'removable_scale_KL']}
            gap = aggregate[state]['E_minus_U']; assert abs(gap['raw_KL']-gap['ray_invariant_KL']-gap['removable_scale_KL']) < 2e-13
        prior = read(parent/'objective_contract/target_accounting.json')['aggregates']
        for split in ['U40', 'E']: assert abs(aggregate['TT'][split]['raw_KL']-prior[split]['TT']['actual_to_own_target_KL']) < 2e-13
        result = dict(status='completed_pending_independent_audit', run=str(run.relative_to(ROOT)), date=cfg['date'], config=cfg, aggregates=aggregate, episodes=rows, positive_controls=positive,
                      resources=dict(CPU_seconds=time.monotonic()-start, peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, GPU_seconds=0, new_forwards=0, new_fits=0),
                      no_query_labels=True, no_new_accuracy=True, diagnostic_E_teacher_access=True, confirmation=False, new_method_claim=False, goal_complete=False)
        assert result['resources']['peak_host_RSS_bytes'] < cfg['budget']['host_memory_GiB']*2**30
        write(run/'result.json', result); reg.update(status=result['status'], result_sha256=sha(run/'result.json')); write(run/'registration.json', reg)
        print(json.dumps({k:result[k] for k in ['run', 'aggregates', 'positive_controls', 'resources']}), flush=True)
    except BaseException as exc:
        reg.update(status='technical_failure', failure=dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(), CPU_seconds=time.monotonic()-start)); write(run/'registration.json', reg); raise


if __name__ == '__main__': main()
