"""Query-disjoint reference-pool intervention at two frozen feature encoders."""
from datetime import datetime, timezone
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
from source_novel_decision_fidelity import read, save, sha

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/source_teacher_reference_error.json'
ENCODERS = ['CLIP', 'Qwen']
PROGRAMS = ['original5', 'rich_fixed_sum', 'rich_fixed_mean']


def normalized(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.isfinite(x).all() and np.all(norm > 1e-12)
    return x / norm


def kernel_system(kernel, support, query, ridge):
    g = kernel[np.ix_(support, support)]
    gc = g - g.mean(0)[None, :] - g.mean(1)[:, None] + g.mean()
    sigma2 = float(np.trace(gc) / len(support))
    assert sigma2 > 1e-12
    cross = kernel[np.ix_(query, support)]
    cross = cross - cross.mean(1, keepdims=True) - g.mean(0)[None, :] + g.mean()
    return gc / sigma2 + ridge * np.eye(len(support)), cross / sigma2


def predict(kernel, support, query, ridge):
    h = len(support) // 5
    target = np.eye(5)[np.arange(5).repeat(h)] - .2
    a, cross = kernel_system(kernel, support, query, ridge)
    alpha = np.linalg.solve(a, target)
    return cross @ alpha + .2, alpha


def direct_svd(feature, support, query, ridge):
    s, q = feature[support].copy(), feature[query].copy()
    mean = s.mean(0); s -= mean; q -= mean
    scale = np.sqrt(np.mean((s * s).sum(1))); s /= scale; q /= scale
    u, v, vt = np.linalg.svd(s, full_matrices=False)
    target = np.eye(5)[np.arange(5).repeat(len(support) // 5)] - .2
    beta = vt.T @ ((v / (v * v + ridge))[:, None] * (u.T @ target))
    return q @ beta + .2


def assignments(parent, ev):
    with np.load(parent / 'source_schedule.npz') as z:
        rows, classes = z['indices'].copy(), z['classes'].copy()
    assert rows.shape == (512, 50)
    richer = []
    for a, cc in zip(rows, classes):
        assert len(set(a.tolist())) == 50
        assert np.array_equal(a[:25] // 32, np.repeat(cc, 5))
        assert np.array_equal(a[25:] // 32, np.repeat(cc, 5))
        rich = np.array([c * 32 + j for c in cc for j in range(32) if c * 32 + j not in a[25:]])
        assert len(rich) == 135 and set(a[:25]).issubset(set(rich)) and not set(rich) & set(a[25:])
        richer.append(rich)
    out = dict(source=dict(original=rows[:, :25], rich=np.array(richer), query=rows[:, 25:],
                         classes=classes, truth=np.tile(np.arange(5).repeat(5), (512, 1)),
                         task_ids=[f'source_step{i:03d}' for i in range(512)]))
    tasks = [t for t in read(ev / 'tasks.json') if t['mode'] == 'uniform']
    assert len(tasks) == 192
    original, rich, query, truth, cc = [], [], [], [], []
    for t in tasks:
        s = np.asarray(t['support']).reshape(-1); q = np.array(t['query'][t['focal_local']])
        rr = np.array([c * 256 + j for c in t['classes'] for j in range(4, 32)])
        assert np.all(s % 256 >= 4) and np.all(s % 256 < 32)
        assert len(rr) == 140 and set(s).issubset(set(rr)) and not set(rr) & set(q)
        assert np.all(q % 256 >= 32) and len(q) == 224
        original.append(s); rich.append(rr); query.append(q); truth.append([t['focal_local']] * 224); cc.append(t['classes'])
    out['validation'] = dict(original=np.array(original), rich=np.array(rich), query=np.array(query),
          truth=np.array(truth), classes=np.array(cc), task_ids=[t['task_id'] for t in tasks])
    return out


def statistics(scores, ids, truth, split, draws):
    n = len(truth); correct = scores.argmax(3) == truth[None, None, :]
    qwrong = ~correct[1, 0]; masks = [np.ones(n, bool), qwrong, ~qwrong]
    dims, offset = (64, 0) if split == 'source' else (16, 32)
    width = 32 if split == 'source' else 256
    columns, numerators, denominators = [], [], []
    summary = dict(original_Qwen_errors=int(qwrong.sum()), allocations=n, methods={})
    for e, encoder in enumerate(ENCODERS):
        base = correct[e, 0]
        summary['methods'][encoder] = dict(original_correct=int(base.sum()), programs={})
        for p, program in enumerate(PROGRAMS[1:], 1):
            good = correct[e, p]
            v = [100 * (good.astype(int) - base.astype(int)), good.astype(float), (~good).astype(float)]
            entry = dict(correct=int(good.sum()), accuracy_percent=float(100 * good.mean()),
                         own_old_errors=int((~base).sum()), own_old_successes=int(base.sum()),
                         own_corrected=int((good & ~base).sum()), own_broken=int((~good & base).sum()),
                         old_Qwen_errors_corrected=int((good & qwrong).sum()),
                         old_Qwen_successes_wrong=int((~good & ~qwrong).sum()), metrics={})
            for j, key in enumerate(['accuracy_gain_pp', 'accuracy_on_old_Qwen_errors', 'error_on_old_Qwen_successes']):
                mask = masks[j]
                num = np.bincount(ids, weights=v[j] * mask, minlength=dims * width).reshape(dims, width)[:, offset:]
                den = np.bincount(ids, weights=mask, minlength=dims * width).reshape(dims, width)[:, offset:]
                numerators.append(num); denominators.append(den)
                columns.append((encoder, program, key))
                entry['metrics'][key] = dict(mean=float(v[j][mask].mean()))
            summary['methods'][encoder]['programs'][program] = entry
    for p, program in enumerate(PROGRAMS[1:], 1):
        delta = 100 * ((correct[1, p].astype(int) - correct[1, 0].astype(int)) -
                       (correct[0, p].astype(int) - correct[0, 0].astype(int)))
        numerators.append(np.bincount(ids, weights=delta, minlength=dims * width).reshape(dims, width)[:, offset:])
        denominators.append(np.bincount(ids, minlength=dims * width).reshape(dims, width)[:, offset:])
        columns.append(('Qwen_minus_CLIP', program, 'accuracy_gain_interaction_pp'))
        summary.setdefault('Qwen_minus_CLIP', {})[program] = dict(mean=float(delta.mean()))
    nums, dens = np.stack(numerators, axis=2), np.stack(denominators, axis=2)
    bn, bd = np.zeros((4000, len(columns))), np.zeros((4000, len(columns)))
    for c in range(dims):
        bn += nums[c][draws[c]].sum(1); bd += dens[c][draws[c]].sum(1)
    for j, (encoder, program, key) in enumerate(columns):
        target = summary['Qwen_minus_CLIP'][program] if encoder == 'Qwen_minus_CLIP' else summary['methods'][encoder]['programs'][program]['metrics'][key]
        valid = bd[:, j] > 0
        target['zero_denominator_draws'] = int((~valid).sum())
        target['conditional_image_CI95'] = np.quantile(bn[valid, j] / bd[valid, j], [.025, .975]).tolist() if valid.all() else None
    return summary, correct


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    cfg = read(CONFIG); parent, ev = ROOT / cfg['parent_run'], ROOT / cfg['evaluation_run']
    fidelity = ROOT / cfg['fidelity_run']
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('registered CPU main cap')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_main_seconds'] - (time.monotonic() - START))
    assert read(fidelity / 'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    paths = dict(source_CLIP=ROOT / cfg['source_CLIP_features'], source_Qwen=ROOT / cfg['source_Qwen_features'],
                 validation_CLIP=ev / 'features_baseline.npy', validation_Qwen=ev / 'features_Qwen.npy')
    for k, path in paths.items():
        assert sha(path) == cfg['feature_sha256'][k], k
    assert read(paths['source_CLIP'].parent / 'source_images.json') == read(paths['source_Qwen'].parent / 'source_images.json') == read(parent / 'source_images.json')
    files = [CONFIG, Path(__file__).resolve(), ROOT / 'scripts/source_novel_decision_fidelity.py', ROOT / cfg['literature'],
       ROOT / 'docs/EXPERIMENT_RULES.md', parent / 'registration.json', parent / 'environment.json', parent / 'source_images.json',
       parent / 'source_schedule.npz', parent / 'seen_comparison_scores.npz', fidelity / 'focal_scores.npz', fidelity / 'result.json',
       fidelity / 'completed_research_unit_receipt.json', ev / 'tasks.json', ev / 'candidate_images.json', ev / 'image_bootstrap_draws.npz',
       *paths.values()]
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_teacher_reference_error')
    run.mkdir()
    for path in [CONFIG, Path(__file__).resolve(), ROOT / cfg['literature']]:
        shutil.copy2(path, run / path.name)
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    save(run / 'registration.json', dict(status='registered_before_rich_reference_scores', UTC=datetime.now(timezone.utc).isoformat(),
         config=cfg, pid=os.getpid(), input_and_code_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
         git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
         environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']},
         inherited_environment=str(parent.relative_to(ROOT) / 'environment.json'),
         query_labels_not_used_to_construct_reference_pools=True, target_inputs_opened=False, GPU_seconds=0))
    print(dict(stage='registered', run=str(run.relative_to(ROOT)), pid=os.getpid()), flush=True)
    ass = assignments(parent, ev)
    np.savez_compressed(run / 'assignments.npz', **{split + '__' + k: v for split, d in ass.items() for k, v in d.items() if k != 'task_ids'})
    save(run / 'assignments_frozen_before_forward.json', dict(sha256=sha(run / 'assignments.npz'),
         task_ids={s: d['task_ids'] for s, d in ass.items()}, source_test_used=False, validation_anchors_used=False))
    rng = np.random.default_rng(20261118); feature = normalized(rng.normal(size=(37, 17)))
    support, query = np.arange(25), np.arange(25, 37); gram = feature @ feature.T
    synthetic, _ = predict(gram, support, query, 1)
    np.testing.assert_allclose(synthetic, direct_svd(feature, support, query, 1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(synthetic[:1], predict(gram, support, query[:1], 1)[0], atol=1e-12, rtol=0)
    save(run / 'smoke.json', dict(status='passed', direct_feature_SVD_and_kernel_solve=True, query_batch_independence=True))
    with np.load(paths['source_CLIP']) as z:
        xclip = normalized(z['train_X'])
    with np.load(paths['source_Qwen']) as z:
        xqwen = normalized(z['train_V'])
    archives = {}
    with np.load(parent / 'seen_comparison_scores.npz') as z:
        archives['source'] = np.stack([z['baseline'].reshape(-1, 5), z['Qwen'].reshape(-1, 5)])
        student_names = read(fidelity / 'registration.json')['config']['protocol']['methods']
        source_students = np.stack([z['baseline' if n == 'baseline' else n].reshape(-1, 5) for n in student_names])
    with np.load(fidelity / 'focal_scores.npz') as z:
        archives['validation'] = np.stack([z['scores'][student_names.index('baseline')], z['teacher']])
        val_students = z['scores'].copy()
    scores_by_split = {}; coefficients = {}; max_replay = 0.; solutions = 0
    for split in ['source', 'validation']:
        d = ass[split]; n, nq = d['query'].shape
        scores = np.zeros((2, 3, n, nq, 5))
        for e, encoder in enumerate(ENCODERS):
            feature = (xclip if encoder == 'CLIP' else xqwen) if split == 'source' else normalized(np.load(paths['validation_' + encoder]))
            expected_d = 512 if encoder == 'CLIP' else 2048
            assert feature.shape == ((2048 if split == 'source' else 4096), expected_d)
            kernel = feature @ feature.T
            for p, program in enumerate(PROGRAMS):
                refs = d['original'] if p == 0 else d['rich']; shot = refs.shape[1] // 5
                ridge = shot / 5 if p == 2 else 1.
                alpha = np.zeros((n, refs.shape[1], 5))
                for j in range(n):
                    scores[e, p, j], alpha[j] = predict(kernel, refs[j], d['query'][j], ridge)
                    solutions += 1
                coefficients[split + '__' + encoder + '__' + program] = alpha
                if p == 0:
                    error = float(np.abs(scores[e, p].reshape(-1, 5) - archives[split][e]).max())
                    assert error < 1e-12, (split, encoder, error)
                    np.testing.assert_array_equal(scores[e, p].reshape(-1, 5).argmax(1), archives[split][e].argmax(1))
                    max_replay = max(max_replay, error)
            del kernel
            print(dict(stage='readouts_complete', split=split, encoder=encoder, solutions=solutions, elapsed=time.monotonic() - START), flush=True)
        scores_by_split[split] = scores.reshape(2, 3, -1, 5)
    assert solutions == 4224
    np.savez_compressed(run / 'scores.npz', **scores_by_split)
    np.savez_compressed(run / 'coefficients.npz', **coefficients)
    save(run / 'scores_frozen_before_new_correctness.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
        scores_sha256=sha(run / 'scores.npz'), coefficients_sha256=sha(run / 'coefficients.npz'),
        original5_replays=1408, larger_reference_solutions=2816, new_neural_fits=0, original_score_max_error=max_replay))
    source_draws = np.random.default_rng(20261117).integers(0, 32, (64, 4000, 32), dtype=np.int16)
    with np.load(ev / 'image_bootstrap_draws.npz') as z:
        validation_draws = z['draws'].copy()
    np.savez_compressed(run / 'bootstrap_draws.npz', source=source_draws, validation=validation_draws)
    summaries = {}; cost = {}; episodes = {}
    R, S = student_names.index('raw_ce_kd_real'), student_names.index('raw_ce_kd_shuffle')
    for split, sd in ass.items():
        ids, truth = sd['query'].reshape(-1), sd['truth'].reshape(-1)
        summary, correct = statistics(scores_by_split[split], ids, truth, split,
                     source_draws if split == 'source' else validation_draws)
        assert summary['original_Qwen_errors'] == (382 if split == 'source' else 1289)
        summaries[split] = summary
        students = source_students if split == 'source' else val_students
        student_correct = students.argmax(2) == truth[None, :]
        qw = ~correct[1, 0]; cost[split] = {}
        for j, program in enumerate(PROGRAMS[1:], 1):
            groups = dict(old_Qwen_error_rich_correct=qw & correct[1, j],
                          old_Qwen_error_rich_wrong=qw & ~correct[1, j],
                          old_Qwen_correct_rich_wrong=~qw & ~correct[1, j],
                          old_Qwen_correct_rich_correct=~qw & correct[1, j])
            cost[split][program] = {}
            for label, mask in groups.items():
                cost[split][program][label] = dict(allocations=int(mask.sum()), unique_images=int(len(np.unique(ids[mask]))),
                    correct={n: int(student_correct[k, mask].sum()) for k, n in enumerate(student_names)},
                    R_vs_shuffle=dict(wins=int((mask & student_correct[R] & ~student_correct[S]).sum()),
                                      losses=int((mask & ~student_correct[R] & student_correct[S]).sum())))
        nq = sd['query'].shape[1]
        episodes[split] = [dict(task_id=tid, classes=sd['classes'][j].tolist(),
            correct={encoder + '__' + program: int(correct[e, p, j*nq:(j+1)*nq].sum())
                     for e, encoder in enumerate(ENCODERS) for p, program in enumerate(PROGRAMS)})
                     for j, tid in enumerate(sd['task_ids'])]
    save(run / 'per_episode.json', episodes)
    elapsed = time.monotonic() - START; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert elapsed < cfg['budget']['CPU_main_seconds'] and rss < cfg['budget']['host_RSS_GiB'] * 1024 ** 3
    result = dict(status='completed_fixed_encoder_richer_reference_diagnostic', UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)), summary=summaries, fixed_student_cost_partition=cost,
        verification=dict(all1408original5_arrays_replayed=True, original_score_max_error=max_replay,
                          larger_reference_solutions=2816, all_query_reference_disjoint=True, validation_anchors_excluded=True),
        resources=dict(CPU_wall_seconds=elapsed, peak_host_RSS_bytes=rss, GPU_seconds=0,
                       new_neural_fits=0, new_visual_forwards=0, new_target_fits=0, all_readout_solutions=solutions),
        limits=['Source development data,already exposed models/tasks/images;one source-model seed.',
                '27/28labeledreferences are an explicit diagnostic privilege,not fair5shot target evaluation.',
                'Reference correction at a fixed encoder does not identify which reference statistic caused it or prove original representation insufficiency for remaining errors.',
                'Student predictions are unchanged:cost partition is not a causal mediation or a new student gain.',
                'Bootstrap conditions on fixed models,classes and contexts;no four-target joint adaptation evaluated.'],
        new_method_claim=False, independent_confirmation=False, major_progress_claim=False, goal_complete=False)
    save(run / 'result.json', result)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(dict(status=result['status'], run=result['run'], summary=summaries, resources=result['resources']), flush=True)


if __name__ == '__main__':
    main()
