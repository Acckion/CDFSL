"""Common-reference novel-image acquisition versus fixed-competitor decisions."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

START = time.monotonic()
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/source_novel_decision_fidelity.json'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, d):
    with p.open('x') as f:
        json.dump(d, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def logsum(z):
    top = z.max(1, keepdims=True)
    return (top + np.log(np.exp(z - top).sum(1, keepdims=True)))[:, 0]


def logprob(z):
    return z - logsum(z)[:, None]


def kl(lq, lp):
    return (np.exp(lq) * (lq - lp)).sum(1)


def measures(z, t, y, rival):
    ix = np.arange(len(y))
    pmask = np.eye(5, dtype=bool)[y] | np.eye(5, dtype=bool)[rival]
    nmask = ~np.eye(5, dtype=bool)[y]
    lp, lq = logprob(z), logprob(t)
    zp = np.column_stack([z[ix, y], z[ix, rival]])
    tp = np.column_stack([t[ix, y], t[ix, rival]])
    zr, tr = z[~pmask].reshape(-1, 3), t[~pmask].reshape(-1, 3)
    zgroup = np.column_stack([logsum(zp), logsum(zr)])
    tgroup = np.column_stack([logsum(tp), logsum(tr)])
    gq = np.exp(logprob(tgroup))
    pair_kl = kl(logprob(tp), logprob(zp))
    remainder_kl = kl(logprob(tr), logprob(zr))
    group_kl = kl(logprob(tgroup), logprob(zgroup))
    ckl = kl(logprob(t[nmask].reshape(-1, 4)), logprob(z[nmask].reshape(-1, 4)))
    zb = np.column_stack([z[ix, y], logsum(z[nmask].reshape(-1, 4))])
    tb = np.column_stack([t[ix, y], logsum(t[nmask].reshape(-1, 4))])
    binary = kl(logprob(tb), logprob(zb))
    rest_weight = np.exp(logprob(tb)[:, 1])
    wrong_z = np.where(nmask, z, -np.inf)
    margin = z[ix, y] - z[ix, rival]
    worst = z[ix, y] - wrong_z.max(1)
    correct = z.argmax(1) == y
    assert np.array_equal(correct, worst > 0), 'Unexpected classification ties'
    out = dict(full_KL=kl(lq, lp), non_target_KL=ckl, binary_KL=binary,
               within_pair_KL=pair_kl, weighted_pair_KL=gq[:, 0] * pair_kl,
               weighted_rest_KL=gq[:, 1] * remainder_kl, group_mass_KL=group_kl,
               pair_logodds_sqerr=(margin - tp[:, 0] + tp[:, 1]) ** 2,
               pair_margin=margin, worst_margin=worst, correct=correct.astype(float),
               fixed_rival_excluded_still_wrong=((margin > 0) & ~correct).astype(float),
               same_wrong_teacher=((z.argmax(1) == t.argmax(1)) & ~correct).astype(float))
    a = np.max(np.abs(out['full_KL'] - group_kl - out['weighted_pair_KL'] - out['weighted_rest_KL']))
    b = np.max(np.abs(out['full_KL'] - binary - rest_weight * ckl))
    assert max(a, b) < 2e-12
    assert min(float(v.min()) for k, v in out.items() if 'KL' in k) > -1e-12
    return out, float(max(a, b))


def masks_from(scores, teacher, y, names):
    ix = {n: i for i, n in enumerate(names)}
    bc = scores[ix['baseline']].argmax(1) == y
    lc = scores[ix['raw_ce_labels']].argmax(1) == y
    tc = teacher.argmax(1) == y
    masks = dict(all_queries=np.ones(len(y), dtype=bool), teacher_correct=tc, teacher_wrong=~tc)
    for b in [0, 1]:
        for l in [0, 1]:
            for t in [0, 1]:
                masks[f'B{b}_L{l}_T{t}'] = (bc == b) & (lc == l) & (tc == t)
    assert sum(masks[k].astype(int) for k in masks if k.startswith('B')).min() == 1
    return masks


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('registered CPU main cap')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_main_seconds'] - (time.monotonic() - START))
    parent, ev = ROOT / cfg['parent_run'], ROOT / cfg['evaluation_run']
    names = cfg['protocol']['methods']
    assert read(parent / 'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    for r in [parent, ev]:
        assert sha(r / 'scores.npz') == read(r / 'scores_frozen_before_correctness_join.json')['sha256']
    candidate, source = read(ev / 'candidate_images.json'), read(parent / 'source_images.json')
    assert len(candidate['class_names']) == 16
    assert not set(source['train']['class_names']) & set(candidate['class_names'])
    files = [CONFIG, Path(__file__).resolve(), ROOT / cfg['literature'], ROOT / 'docs/EXPERIMENT_RULES.md',
             parent / 'registration.json', parent / 'environment.json', parent / 'analysis.json',
             parent / 'completed_research_unit_receipt.json', parent / 'scores.npz', parent / 'source_images.json',
             parent / 'scores_frozen_before_correctness_join.json', ev / 'tasks.json', ev / 'candidate_images.json',
             ev / 'source_images.json', ev / 'features_frozen_before_correctness.json', ev / 'scores.npz',
             ev / 'image_bootstrap_draws.npz', ev / 'scores_frozen_before_correctness_join.json']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_novel_decision_fidelity')
    run.mkdir()
    for f in [CONFIG, Path(__file__).resolve(), ROOT / cfg['literature']]:
        shutil.copy2(f, run / f.name)
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    save(run / 'registration.json', dict(status='registered_before_new_derived_fidelity_summaries',
         UTC=datetime.now(timezone.utc).isoformat(), config=cfg, pid=os.getpid(),
         input_and_code_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
         git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
         environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
         inherited_environment=str(parent.relative_to(ROOT) / 'environment.json'),
         source_train_and_evaluation_classes_disjoint=True, already_exposed_development=True,
         source_test_used=False, new_fits=0, GPU_seconds=0))
    print(json.dumps(dict(stage='registered', run=str(run.relative_to(ROOT)), pid=os.getpid())), flush=True)
    rng = np.random.default_rng(20261116)
    synthetic = rng.normal(size=(19, 5)); sy = rng.integers(0, 5, 19); sr = (sy + 1) % 5
    st = rng.normal(size=(19, 5))
    sm, err = measures(synthetic, st, sy, sr)
    shifted, _ = measures(synthetic + 9.7, st - 7.3, sy, sr)
    assert max(np.max(np.abs(sm[k] - shifted[k])) for k in sm) < 1e-11
    save(run / 'mathematical_smoke.json', dict(status='passed', chain_rule_error=err, independent_logit_shift_invariance=True))
    tasks = [t for t in read(ev / 'tasks.json') if t['mode'] == 'uniform']
    assert len(tasks) == 192
    banks = {n: [] for n in names}; teacher = []; ids = []; truth = []; task_order = []
    with np.load(parent / 'scores.npz') as raw, np.load(ev / 'scores.npz') as orig:
        for task in tasks:
            f = task['focal_local']; query = np.asarray(task['query'][f]); sl = slice(224 * f, 224 * (f + 1))
            assert len(query) == 224
            assert not set(np.array(task['support']).reshape(-1)) & set(np.array(task['query']).reshape(-1))
            assert np.all(query // 256 == task['focal_class']) and task['classes'][f] == task['focal_class']
            for n in names:
                archive = orig if n == 'baseline' else raw
                z = archive[task['task_id'] + '__uniform__' + n]
                assert z.shape == (1120, 5) and np.isfinite(z).all()
                banks[n].append(z[sl].copy())
            teacher.append(orig[task['task_id'] + '__uniform__Qwen'][sl].copy())
            ids.extend(query.tolist()); truth.extend([f] * 224); task_order.append(task['task_id'])
    scores = np.stack([np.concatenate(banks[n]) for n in names]); teacher = np.concatenate(teacher)
    ids, truth = np.asarray(ids), np.asarray(truth)
    assert scores.shape == (8, 43008, 5) and teacher.shape == (43008, 5)
    assert len(np.unique(ids)) == 3584 and np.all(np.bincount(ids, minlength=4096).reshape(16, 256)[:, 32:] == 12)
    np.savez_compressed(run / 'focal_scores.npz', methods=np.array(names), scores=scores, teacher=teacher, ids=ids, truth=truth)
    save(run / 'focal_scores_frozen_before_new_summaries.json', dict(sha256=sha(run / 'focal_scores.npz'),
         task_order=task_order, raw_score_copies_only=True, new_fits=0))
    teacher_z = teacher - teacher.mean(1, keepdims=True)
    teacher_z *= 4 / np.linalg.norm(teacher_z, axis=1, keepdims=True)
    ce = scores[names.index('raw_ce_labels')]
    rival = np.where(np.eye(5, dtype=bool)[truth], -np.inf, ce).argmax(1)
    masks = masks_from(scores, teacher, truth, names)
    archive_summary = read(parent / 'analysis.json')['summary']['uniform']
    assert int(masks['B0_L0_T1'].sum()) == archive_summary['matched_raw_CE_focal']['cells']['B0_L0_T1']['n'] == 262
    assert len(np.unique(ids[masks['B0_L0_T1']])) == 140
    metrics = {}; chain_error = 0.; arrays = dict(rival=rival, teacher_z=teacher_z)
    for name, score in zip(names, scores):
        metrics[name], error = measures(8 * score, teacher_z, truth, rival)
        chain_error = max(chain_error, error)
        assert int(metrics[name]['correct'].sum()) == archive_summary['focal']['correct'][name]
        for k, v in metrics[name].items():
            arrays[name + '__' + k] = v
    for label, mask in masks.items():
        arrays['mask__' + label] = mask
    np.savez_compressed(run / 'derived_arrays.npz', **arrays)
    save(run / 'derived_arrays_frozen_before_aggregation.json', dict(sha256=sha(run / 'derived_arrays.npz')))
    summary = {}
    for label, mask in masks.items():
        summary[label] = dict(allocations=int(mask.sum()), unique_images=int(len(np.unique(ids[mask]))), methods={})
        for name in names:
            summary[label]['methods'][name] = {k: float(v[mask].mean()) if mask.any() else None for k, v in metrics[name].items()}
            summary[label]['methods'][name]['correct_count'] = int(metrics[name]['correct'][mask].sum())
    with np.load(ev / 'image_bootstrap_draws.npz') as z:
        draws = z['draws'].copy()
    assert draws.shape == (16, 4000, 224)
    intervals = {}; metric_keys = ['full_KL', 'non_target_KL', 'within_pair_KL', 'correct']
    for label in cfg['protocol']['paired_intervals']['strata']:
        mask = masks[label]; den = np.bincount(ids, weights=mask, minlength=4096).reshape(16, 256)[:, 32:]
        bd = np.zeros(4000)
        for c in range(16):
            bd += den[c][draws[c]].sum(1)
        intervals[label] = {}
        for a, b in cfg['protocol']['paired_intervals']['pairs']:
            # Positive always denotes gain: lower KL, higher accuracy.
            diffs = np.column_stack([(metrics[b][k] - metrics[a][k]) if k != 'correct'
                                     else 100 * (metrics[a][k] - metrics[b][k]) for k in metric_keys])
            image_values = np.stack([np.bincount(ids, weights=diffs[:, j] * mask, minlength=4096)
                                     for j in range(4)], axis=1).reshape(16, 256, 4)[:, 32:, :]
            boot = np.zeros((4000, 4))
            for c in range(16):
                boot += image_values[c][draws[c]].sum(1)
            good = bd > 0; boot[good] /= bd[good, None]
            names_out = ['full_KL_gain', 'non_target_KL_gain', 'within_pair_KL_gain', 'accuracy_pp']
            values = {}
            for j, k in enumerate(names_out):
                values[k] = dict(mean=float(diffs[mask, j].mean()),
                    conditional_image_CI95=np.quantile(boot[good, j], [.025, .975]).tolist() if np.all(good) else None,
                    zero_denominator_draws=int((~good).sum()))
            ca, cb = metrics[a]['correct'].astype(bool), metrics[b]['correct'].astype(bool)
            values['exact_transitions'] = dict(wins=int((mask & ca & ~cb).sum()), losses=int((mask & ~ca & cb).sum()))
            intervals[label][a + '__vs__' + b] = values
    per_episode = []
    for i, task in enumerate(tasks):
        sl = slice(224 * i, 224 * (i + 1))
        per_episode.append(dict(task_id=task['task_id'], focal_class=task['focal_class'],
             methods={n: {k: float(v[sl].mean()) for k, v in metrics[n].items()} for n in names}))
    save(run / 'per_episode.json', per_episode)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert rss < cfg['budget']['host_RSS_GiB'] * 1024 ** 3
    elapsed = time.monotonic() - START
    assert elapsed < cfg['budget']['CPU_main_seconds']
    result = dict(status='completed_common_reference_novel_image_decision_fidelity', UTC=datetime.now(timezone.utc).isoformat(),
         run=str(run.relative_to(ROOT)), summary=summary, paired=intervals,
         verification=dict(all_8_archived_accuracy_counts_replayed=True, matched_cohort_exact=True,
                           max_KL_chain_identity_error=chain_error, focal_allocations=43008,
                           unique_query_images=3584, fixed_contexts_per_image=12),
         resources=dict(CPU_wall_seconds=elapsed, peak_host_RSS_bytes=rss, GPU_seconds=0, new_fits=0,
                        new_target_fits=0, new_visual_forwards=0),
         limits=['Exposed source validation classes/images, one source-training seed; no independent confirmation.',
                 'Bootstrap conditions on fixed models, classes and contexts; 43008allocations are not independent images.',
                 'Fixed rival uses source validation truth only for diagnosis, never a deployable query-label rule.',
                 'Lower fidelity error and subgroup cancellation do not identify the causal training mechanism.',
                 'No target images, target adaptation, new teacher loss or CDFSL improvement established.'],
         new_method_claim=False, independent_confirmation=False, major_progress_claim=False, goal_complete=False)
    save(run / 'result.json', result)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=result['status'], run=result['run'], resources=result['resources'],
                         all_pair_intervals=intervals['all_queries'])), flush=True)


if __name__ == '__main__':
    main()
