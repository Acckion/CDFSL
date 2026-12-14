"""Fixed positive-control and invertible-coordinate probes on cached16tasks."""
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from response_target_qualification import (ROOT, fit, npdata, probability, read,
                                           score, sha, synthetic_smoke, unit, write)

CONFIG = ROOT / 'experiments/configs/response_readout_competence.json'
SOURCES = ['scripts/response_readout_competence.py',
           'scripts/response_target_qualification.py', str(CONFIG.relative_to(ROOT)),
           'docs/literature/response_readout_competence_20261022.json',
           'docs/EXPERIMENT_RULES.md']


def logratio(p):
    p = np.asarray(p, dtype=float)
    assert np.isfinite(p).all() and (p > 0).all()
    np.testing.assert_allclose(p.sum(-1), 1., atol=2e-14, rtol=0)
    z = np.log(p)
    return z - z.mean(-1, keepdims=True)


def scalar_scores(x, h):
    if h['radius'] <= 1e-12:
        return np.zeros(5)
    return np.array([sum((float(a) - float(b)) * float(w) / h['radius']
                         for a, b, w in zip(x, h['mu'], h['w'][:, c]))
                     for c in range(5)])


def register(cfg):
    parent = ROOT / cfg['parent_run']
    pm = read(parent / 'metadata.json')
    assert pm['status'] == 'completed_audited'
    assert sha(parent / 'summary.json') == pm['summary_sha256']
    assert sha(parent / 'features.npz') == pm['features_sha256']
    assert sha(parent / 'heads.npz') == pm['heads_sha256']
    for f, digest in pm['source_hashes'].items():
        assert sha(parent / 'source' / f) == digest
    original = Path(pm['parent'])
    tasks, inputs, splits = [read(original / f) for f in ['tasks.json', 'inputs.json', 'splits.json']]
    assert len(tasks) == 16
    assert {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == cfg['episode_ids']
               for d in cfg['datasets'])
    pins = {str(parent / f): sha(parent / f) for f in ['metadata.json', 'summary.json', 'features.npz', 'heads.npz']}
    for f in ['metadata.json', 'tasks.json', 'inputs.json', 'splits.json', 'images.json']:
        pins[str(original / f)] = sha(original / f)
    for i in inputs:
        path = original / i['teacher_path']
        assert sha(path) == i['teacher_sha256']
        pins[str(path)] = i['teacher_sha256']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_response_readout_competence')
    run.mkdir()
    for f in SOURCES:
        dst = run / 'source' / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']),
                      ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    meta = dict(status='registered_before_new_support_fits', config=cfg,
                registered_UTC=datetime.now(timezone.utc).isoformat(),
                git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
                source_hashes={f: sha(ROOT / f) for f in SOURCES}, input_hashes=pins,
                source_provenance=pm['source_provenance'], weights_sha256=pm['weights_sha256'],
                parent=str(parent), original_parent=str(original),
                environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
                exposure='All16areolddevelopmenttasks;image overlap as recorded by parent. No confirmation.',
                baseline='ImportedCoOp+bothencoderLoRA,SDRoff;U40protocol inherited. No newneuralfit.',
                inherited_not_freshly_revalidated=['raw images', 'model checkpoints'], goal_complete=False)
    write(run / 'registered_metadata.json', meta)
    write(run / 'metadata.json', meta)
    return run, meta, tasks, {i['task_id']: i for i in inputs}, splits


def prepare(run, meta, tasks, inputs, splits):
    parent, original = Path(meta['parent']), Path(meta['original_parent'])
    old = npdata(parent / 'features.npz')
    old_heads = npdata(parent / 'heads.npz')
    features, heads, audit = {}, {}, dict(old_head_checks=0, SVD_reconstructions=0,
        max_SVD_error=0., max_roundtrip_error=0., minimum_probability=1.)
    S = np.arange(25)
    for t in tasks:
        tid = t['task_id']
        E, U = [np.asarray(splits[tid][k]) for k in ['E', 'U40']]
        assert len(E) == 35 and len(U) == 40
        assert sorted(E.tolist() + U.tolist()) == list(range(25, 100))
        assert len(set(t['image_keys'])) == 100
        tp = npdata(original / inputs[tid]['teacher_path'])
        assert tp['original'].shape == (5, 100, 5)
        op, rp = probability(tp['original']), probability(tp['changed'] - tp['original'][:, :, None])
        opmean = op.mean(0)
        opmean[S] = op[S % 5, S]
        # Preserve the exact historical operation order: center each function
        # before averaging. Averaging first differs at floating-point roundoff.
        centered_r = rp - .2
        exact_r = centered_r.mean(0)
        exact_r[S] = centered_r[S % 5, S]
        sr, er = [old[tid + '__teacher_response__' + k] for k in ['S', 'E']]
        np.testing.assert_array_equal(sr, exact_r[S].reshape(25, 10))
        np.testing.assert_array_equal(er, exact_r[E].reshape(35, 10))
        all_r = np.r_[sr, er].reshape(60, 2, 5)
        transformed_r = logratio(all_r + .2).reshape(60, 10)
        transformed_o = logratio(opmean[np.r_[S, E]])
        for p in [all_r + .2, opmean[np.r_[S, E]]]:
            audit['minimum_probability'] = min(audit['minimum_probability'], float(p.min()))
            error = float(abs(probability(logratio(p)) - p).max())
            audit['max_roundtrip_error'] = max(audit['max_roundtrip_error'], error)
            assert error < 2e-14
        families = dict(response_probability=np.r_[sr, er], response_logratio=transformed_r,
                        original_probability=opmean[np.r_[S, E]], original_logratio=transformed_o)
        features[tid + '__native_E'] = old[tid + '__native__original_E']
        features[tid + '__original_functions_E'] = op[:, E]
        features[tid + '__response_functions_E'] = rp[:, E]
        features[tid + '__original_logits_E'] = tp['original'][:, E]
        features[tid + '__E_rows'] = E
        for name, x in families.items():
            a, b = x[:25], x[25:]
            assert a.shape[0] == 25 and b.shape[0] == 35
            h = fit(a, np.repeat(np.arange(5), 5))
            phi = (a - h['mu']) / h['radius'] if h['radius'] > 1e-12 else np.zeros_like(a)
            u, s, vt = np.linalg.svd(phi, full_matrices=False)
            w = (vt.T * (s / (s*s + .8))) @ u.T @ (np.eye(5)[np.repeat(np.arange(5), 5)] - .2)
            np.testing.assert_allclose(w, h['w'], atol=2e-12, rtol=1e-12)
            audit['SVD_reconstructions'] += 1
            audit['max_SVD_error'] = max(audit['max_SVD_error'], float(abs(w - h['w']).max()))
            for k, v in h.items():
                heads[tid + '__' + name + '__' + k] = np.asarray(v)
            for k, v in [('S', a), ('E', b)]:
                features[tid + '__' + name + '__' + k] = v
            if name == 'response_probability':
                for k, v in h.items():
                    np.testing.assert_array_equal(v, old_heads[tid + '__teacher_response__' + k])
                audit['old_head_checks'] += 1
    np.savez_compressed(run / 'features.npz', **features)
    np.savez_compressed(run / 'heads.npz', **heads)
    meta.update(status='all64support_heads_saved_before_E_metrics',
                features_sha256=sha(run / 'features.npz'), heads_sha256=sha(run / 'heads.npz'))
    write(run / 'metadata.json', meta)
    return features, heads, audit


def evaluate(run, meta, tasks, features, heads, audit):
    prior = {e['task_id']: e for e in read(Path(meta['parent']) / 'summary.json')['episodes']}
    episodes, arrays = [], {}
    audit.update(scalar_scores_checked=0, max_scalar_score_error=0., old_response_outcomes=0,
                 native_outcomes=0, full_teacher_references=0)
    for t in tasks:
        tid = t['task_id']
        truth = (features[tid + '__E_rows'] - 25) // 15
        native = features[tid + '__native_E']
        nc = native.argmax(1) == truth
        e = dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'],
                 truth=truth.tolist(), E_rows=features[tid + '__E_rows'].tolist(),
                 native_correct=int(nc.sum()), conditions={}, direct={})
        assert e['native_correct'] == prior[tid]['native_correct']
        audit['native_outcomes'] += 1
        for name in meta['config']['feature_families']:
            h = {k: heads[tid + '__' + name + '__' + k] for k in ['mu', 'radius', 'w']}
            x = features[tid + '__' + name + '__E']
            hs = score(x, h)
            fusion = .5*unit(native) + .5*unit(hs)
            pc = fusion.argmax(1) == truth
            rec = dict(head_correct=int((hs.argmax(1) == truth).sum()), fusion_correct=int(pc.sum()),
                       rescues=int((~nc & pc).sum()), breaks=int((nc & ~pc).sum()),
                       predictions=fusion.argmax(1).tolist())
            assert rec['fusion_correct'] - e['native_correct'] == rec['rescues'] - rec['breaks']
            for i in range(35):
                sc = scalar_scores(x[i], h)
                audit['max_scalar_score_error'] = max(audit['max_scalar_score_error'], float(abs(sc - hs[i]).max()))
                np.testing.assert_allclose(sc, hs[i], atol=1e-11, rtol=1e-12)
                ref = .5*unit(native[i]) + .5*unit(sc)
                assert int(ref.argmax()) == int(fusion[i].argmax())
                audit['scalar_scores_checked'] += 1
            pfunc = features[tid + ('__response_functions_E' if name.startswith('response') else '__original_functions_E')]
            if name.endswith('logratio'):
                xf = logratio(pfunc)
            elif name.startswith('response'):
                xf = pfunc - .2
            else:
                xf = pfunc
            if name.startswith('response'):
                xf = xf.reshape(5, 35, 10)
            fs = score(xf, h)
            ff = .5*unit(native)[None] + .5*unit(fs)
            rec['per_function_fusion_correct'] = (ff.argmax(2) == truth).sum(1).tolist()
            rec['per_function_fusion_mean_accuracy_pp'] = float((ff.argmax(2) == truth).mean()*100)
            e['conditions'][name] = rec
            arrays[tid + '__' + name + '__head'] = hs
            arrays[tid + '__' + name + '__fusion'] = fusion
            if name == 'response_probability':
                assert rec['fusion_correct'] == prior[tid]['conditions']['teacher_response']['fixed_rule_correct']
                assert rec['predictions'] == prior[tid]['conditions']['teacher_response']['fixed_rule_predictions']
                audit['old_response_outcomes'] += 1
            if name.startswith('original'):
                direct = .5*unit(native) + .5*unit(x)
                df = .5*unit(native)[None] + .5*unit(xf)
                e['direct'][name] = dict(fusion_correct=int((direct.argmax(1) == truth).sum()),
                    predictions=direct.argmax(1).tolist(),
                    per_function_fusion_mean_accuracy_pp=float((df.argmax(2) == truth).mean()*100))
                if name.endswith('logratio'):
                    raw = .5*unit(native)[None] + .5*unit(features[tid + '__original_logits_E'])
                    np.testing.assert_allclose(df, raw, atol=2e-14, rtol=0)
                    assert np.array_equal(df.argmax(2), raw.argmax(2))
                    assert abs(e['direct'][name]['per_function_fusion_mean_accuracy_pp'] - prior[tid]['full_teacher_fusion_mean_accuracy_pp']) < 1e-12
                    audit['full_teacher_references'] += 1
        def acc(k): return e['conditions'][k]['fusion_correct']*100/35
        e['contrasts'] = dict(response_log_minus_probability=acc('response_logratio')-acc('response_probability'),
            original_log_probe_minus_direct=acc('original_logratio')-e['direct']['original_logratio']['fusion_correct']*100/35,
            original_probability_probe_minus_direct=acc('original_probability')-e['direct']['original_probability']['fusion_correct']*100/35,
            original_log_probe_minus_response_log=acc('original_logratio')-acc('response_logratio'))
        episodes.append(e)
    np.savez_compressed(run / 'scores.npz', **arrays)
    assert audit['SVD_reconstructions'] == 64 and audit['old_head_checks'] == 16
    assert audit['scalar_scores_checked'] == 2240
    assert audit['native_outcomes'] == audit['old_response_outcomes'] == audit['full_teacher_references'] == 16
    audit['status'] = 'passed'
    write(run / 'audit.json', audit)
    return episodes


def summarize(episodes, cfg):
    groups = [[e for e in episodes if e['dataset'] == d] for d in cfg['datasets']]
    rng = np.random.default_rng(20261022)
    draws = [rng.integers(0, 4, size=(8000, 4)) for _ in groups]
    comparisons = {}
    for key in cfg['statistics']['primary_contrasts']:
        data = [np.array([e['contrasts'][key] for e in g]) for g in groups]
        boot = np.mean([a[b].mean(1) for a, b in zip(data, draws)], axis=0)
        comparisons[key] = dict(mean_pp=float(np.mean(data)), descriptive_bootstrap95_pp=np.quantile(boot, [.025, .975]).tolist(),
            by_dataset_mean_pp={d: float(a.mean()) for d, a in zip(cfg['datasets'], data)})
    values = {}
    for name, subset in [('all', episodes), *zip(cfg['datasets'], groups)]:
        n = 35*len(subset)
        values[name] = dict(episodes=len(subset), E_slots=n, native_correct=sum(e['native_correct'] for e in subset),
            conditions={c: {k: sum(e['conditions'][c][k] for e in subset) for k in ['fusion_correct', 'head_correct', 'rescues', 'breaks']}
                        for c in cfg['feature_families']},
            direct={c: dict(fusion_correct=sum(e['direct'][c]['fusion_correct'] for e in subset),
                per_function_fusion_mean_accuracy_pp=float(np.mean([e['direct'][c]['per_function_fusion_mean_accuracy_pp'] for e in subset])))
                for c in ['original_probability', 'original_logratio']})
    return dict(counts=values, contrasts=comparisons)


def main():
    begin, cpu = time.monotonic(), time.process_time()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(_signum, _frame):
        raise TimeoutError('Registered180second CPU stage exhausted;no automatic extension.')
    signal.signal(signal.SIGALRM, timeout)
    prior_seconds = sum(a['CPU_stage_seconds'] for a in cfg.get('prior_failed_attempts', []))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_stage_wall_seconds'] - prior_seconds)
    run = None
    try:
        smoke = synthetic_smoke()
        pp = probability(np.arange(30, dtype=float).reshape(3, 2, 5)/4)
        np.testing.assert_allclose(probability(logratio(pp)), pp, atol=2e-14, rtol=0)
        run, meta, tasks, inputs, splits = register(cfg)
        write(run / 'smoke.json', dict(**smoke, logratio_inverse='passed'))
        features, heads, audit = prepare(run, meta, tasks, inputs, splits)
        episodes = evaluate(run, meta, tasks, features, heads, audit)
        metrics = summarize(episodes, cfg)
        resources = dict(CPU_stage_wall_seconds=time.monotonic()-begin, CPU_process_seconds=time.process_time()-cpu,
                         peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         GPU_seconds=0, new_model_forwards=0, new_neural_fits=0,
                         primary_ridge_fits=64, SVD_reconstructions=64, synthetic_ridge_fits=2)
        resources['CPU_cumulative_stage_wall_seconds'] = resources['CPU_stage_wall_seconds'] + prior_seconds
        resources['synthetic_ridge_fits_including_prior_failures'] = 2 + sum(a['synthetic_ridge_fits'] for a in cfg.get('prior_failed_attempts', []))
        assert resources['peak_host_RSS_bytes'] < cfg['budget']['host_memory_GiB']*1024**3
        summary = dict(status='completed_audited_pending_interpretation', episodes=episodes,
                       metrics=metrics, audit=audit, resources=resources, goal_complete=False,
                       confirmation=False, new_method_claim=False)
        write(run / 'summary.json', summary)
        meta.update(status='completed_audited', summary_sha256=sha(run / 'summary.json'), resources=resources)
        write(run / 'metadata.json', meta)
        print(json_text(dict(run=str(run), status=meta['status'], metrics=metrics, resources=resources)), flush=True)
    except BaseException as exc:
        if run is not None:
            write(run / 'failure.json', dict(error=repr(exc), CPU_stage_seconds=time.monotonic()-begin))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def json_text(value):
    import json
    return json.dumps(value, ensure_ascii=False)


if __name__ == '__main__':
    main()
