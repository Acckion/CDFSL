"""Cached three-view endpoint decomposition;no neural orreadout training."""
from datetime import datetime, timezone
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

from response_target_qualification import ROOT, npdata, probability, read, sha, unit, write

CONFIG = ROOT / 'experiments/configs/response_common_component.json'
SOURCES = ['scripts/response_common_component.py', 'scripts/response_target_qualification.py',
           str(CONFIG.relative_to(ROOT)), 'docs/literature/response_common_component_20261022.json',
           'docs/EXPERIMENT_RULES.md']
FAMILIES = ['original', 'common', 'residual', 'support_reference']


def center(x):
    return x - x.mean(-1, keepdims=True)


def scalar_unit(x):
    mu = math.fsum(float(v) for v in x)/5
    z = [float(v)-mu for v in x]
    norm = math.sqrt(math.fsum(v*v for v in z))
    return np.array([v/norm for v in z]) if norm > 1e-12 else np.zeros(5)


def smoke():
    rng = np.random.default_rng(20261022)
    z = center(rng.normal(size=(2, 7, 3, 5)))
    c = z.mean(2)
    d = z - c[:, :, None]
    alternative = d + np.roll(c, 1, axis=1)[:, :, None]
    np.testing.assert_allclose(z, d+c[:, :, None], atol=2e-15, rtol=0)
    a = probability(z[:, :, 1:] - z[:, :, :1])
    b = probability(alternative[:, :, 1:] - alternative[:, :, :1])
    np.testing.assert_allclose(a, b, atol=2e-15, rtol=0)
    first = np.array([[3., 0, 0, 0, 0], [2.8, .2, 0, 0, 0], [3.1, -.1, 0, 0, 0]])
    second = first + np.array([-3., 3., 0, 0, 0])
    assert first[0].argmax() == 0 and second[0].argmax() == 1
    np.testing.assert_allclose(first[1:]-first[0], second[1:]-second[0], atol=1e-15, rtol=0)
    return dict(status='passed', reconstruction=True, response_invariance=True,
                changed_decision_with_same_responses=True, new_readout_fits=0)


def register(cfg):
    parent = ROOT / cfg['parent_run']
    pm = read(parent / 'metadata.json')
    assert pm['status'] == 'completed_audited'
    assert sha(parent / 'summary.json') == pm['summary_sha256']
    assert sha(parent / 'features.npz') == pm['features_sha256']
    for f, h in pm['source_hashes'].items():
        assert sha(parent / 'source' / f) == h
    original = Path(pm['original_parent'])
    tasks, inputs, splits = [read(original / f) for f in ['tasks.json', 'inputs.json', 'splits.json']]
    assert len(tasks) == 16 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == cfg['episode_ids'] for d in cfg['datasets'])
    pins = {str(parent / f): sha(parent / f) for f in ['metadata.json', 'summary.json', 'features.npz']}
    for f in ['metadata.json', 'tasks.json', 'inputs.json', 'splits.json', 'images.json']:
        pins[str(original / f)] = sha(original / f)
    for i in inputs:
        path = original / i['teacher_path']
        assert sha(path) == i['teacher_sha256']
        pins[str(path)] = i['teacher_sha256']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_response_common_component')
    run.mkdir()
    for f in SOURCES:
        dst = run / 'source' / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']),
                      ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    m = dict(status='registered_before_component_arrays', config=cfg,
             registered_UTC=datetime.now(timezone.utc).isoformat(),
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             source_hashes={f: sha(ROOT / f) for f in SOURCES}, input_hashes=pins,
             command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
             environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
             parent=str(parent), original_parent=str(original), source_provenance=pm['source_provenance'],
             weights_sha256=pm['weights_sha256'],
             exposure='Same16olddevelopmenttasks;knownimageoverlap inherited. No confirmation.',
             inherited_not_freshly_revalidated=['raw images', 'neural checkpoints'],
             baseline='ImportedCoOp+bothencoderLoRA,SDRoff;nativeS25,U40protocol remainsseparate.', goal_complete=False)
    write(run / 'registered_metadata.json', m)
    write(run / 'metadata.json', m)
    return run, m, tasks, {i['task_id']: i for i in inputs}, splits


def prepare(run, m, tasks, inputs, splits):
    old = npdata(Path(m['parent']) / 'features.npz')
    features, scores = {}, {}
    audit = dict(status='pending', tasks_prepared=0, max_reconstruction_error=0.,
                 max_energy_relative_error=0., max_response_probability_error=0.,
                 max_mean_response_error=0., max_original_score_error=0.)
    S = np.arange(25)
    for t in tasks:
        tid = t['task_id']
        E, U = np.array(splits[tid]['E']), np.array(splits[tid]['U40'])
        assert len(E) == 35 and len(U) == 40 and len(set(t['image_keys'])) == 100
        assert sorted(E.tolist()+U.tolist()) == list(range(25, 100))
        tp = npdata(Path(m['original_parent']) / inputs[tid]['teacher_path'])
        raw = np.concatenate([tp['original'][:, :, None], tp['changed']], axis=2)
        assert raw.shape == (5, 100, 3, 5) and np.isfinite(raw).all()
        z = center(raw)
        c = z.mean(2)
        d = z - c[:, :, None]
        err = float(abs(z - (c[:, :, None]+d)).max())
        audit['max_reconstruction_error'] = max(audit['max_reconstruction_error'], err)
        assert err < 2e-14
        energy = float(np.sum(z*z))
        eref = float(3*np.sum(c*c) + np.sum(d*d))
        erel = abs(energy-eref)/max(energy, 1e-300)
        audit['max_energy_relative_error'] = max(audit['max_energy_relative_error'], erel)
        assert erel < 2e-14
        static = c[S % 5, S].mean(0)
        static_views = static + d[:, E]
        exchanged_views = d[:, E, None] + c[:, None, E, None]
        rp = probability(raw[:, E, 1:] - raw[:, E, :1])
        rs = probability(static_views[:, :, 1:] - static_views[:, :, :1])
        rx = probability(exchanged_views[:, :, :, 1:] - exchanged_views[:, :, :, :1])
        for value, target in [(rs, rp), (rx, rp[:, :, None])]:
            delta = float(abs(value-target).max())
            audit['max_response_probability_error'] = max(audit['max_response_probability_error'], delta)
            assert delta < 2e-14
        me = float(abs(rx.mean(0)-rp.mean(0)[:, None]).max())
        audit['max_mean_response_error'] = max(audit['max_mean_response_error'], me)
        assert me < 2e-14
        native = old[tid + '__native_E']
        components = dict(original=z[:, E, 0], common=c[:, E], residual=d[:, E, 0],
                          support_reference=static+d[:, E, 0])
        for name, value in components.items():
            features[tid + '__' + name] = value
            scores[tid + '__' + name] = .5*unit(native)[None] + .5*unit(value)
        features[tid + '__native_E'] = native
        features[tid + '__E_rows'] = E
        features[tid + '__support_reference'] = components['support_reference']
        features[tid + '__static_vector'] = static
        features[tid + '__common_energy_fraction'] = np.asarray(3*np.sum(c[:, E]**2)/np.sum(z[:, E]**2))
        raw_original = .5*unit(native)[None] + .5*unit(tp['original'][:, E])
        error = float(abs(scores[tid+'__original']-raw_original).max())
        audit['max_original_score_error'] = max(audit['max_original_score_error'], error)
        np.testing.assert_allclose(scores[tid+'__original'], raw_original, atol=2e-14, rtol=0)
        assert np.array_equal(scores[tid+'__original'].argmax(-1), raw_original.argmax(-1))
        cross_component = exchanged_views[:, :, :, 0]
        scores[tid + '__exchange'] = .5*unit(native)[None, :, None] + .5*unit(cross_component)
        diag = scores[tid+'__exchange'][:, np.arange(35), np.arange(35)]
        np.testing.assert_allclose(diag, scores[tid+'__original'], atol=2e-14, rtol=0)
        assert np.array_equal(diag.argmax(-1), scores[tid+'__original'].argmax(-1))
        audit['tasks_prepared'] += 1
    np.savez_compressed(run / 'features.npz', **features)
    np.savez_compressed(run / 'scores.npz', **scores)
    m.update(status='all_component_scores_saved_before_E_metrics', features_sha256=sha(run/'features.npz'),
             scores_sha256=sha(run/'scores.npz'))
    write(run/'metadata.json', m)
    return features, scores, audit


def evaluate(run, m, tasks, features, scores, audit):
    old = {e['task_id']: e for e in read(Path(m['parent'])/'summary.json')['episodes']}
    episodes = []
    audit.update(primary_scalar_scores=0, exchange_scalar_scores=0, max_scalar_error=0.,
                 native_outcomes_reproduced=0, teacher_outcomes_reproduced=0)
    for t in tasks:
        tid = t['task_id']
        truth = (features[tid+'__E_rows']-25)//15
        native = features[tid+'__native_E']
        nc = native.argmax(-1) == truth
        e = dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'], E_rows=features[tid+'__E_rows'].tolist(),
                 truth=truth.tolist(), native_correct=int(nc.sum()), conditions={},
                 common_energy_fraction=float(features[tid+'__common_energy_fraction']))
        assert e['native_correct'] == old[tid]['native_correct']
        audit['native_outcomes_reproduced'] += 1
        for name in FAMILIES:
            value, fusion = features[tid+'__'+name], scores[tid+'__'+name]
            pred = fusion.argmax(-1)
            ok = pred == truth
            rec = dict(correct_events=int(ok.sum()), per_function_correct=ok.sum(1).tolist(),
                       mean_accuracy_pp=float(ok.mean()*100),
                       head_correct_events=int((value.argmax(-1) == truth).sum()),
                       rescue_events=int((ok & ~nc).sum()), break_events=int((~ok & nc).sum()))
            assert rec['correct_events'] - 5*e['native_correct'] == rec['rescue_events'] - rec['break_events']
            for f in range(5):
                for i in range(35):
                    ref = .5*scalar_unit(native[i]) + .5*scalar_unit(value[f, i])
                    error = float(abs(ref-fusion[f, i]).max())
                    audit['max_scalar_error'] = max(audit['max_scalar_error'], error)
                    assert error < 1e-11 and ref.argmax() == pred[f, i]
                    audit['primary_scalar_scores'] += 1
            e['conditions'][name] = rec
        assert abs(e['conditions']['original']['mean_accuracy_pp'] - old[tid]['direct']['original_logratio']['per_function_fusion_mean_accuracy_pp']) < 1e-12
        audit['teacher_outcomes_reproduced'] += 1
        cf = scores[tid+'__exchange']
        cp = cf.argmax(-1)
        off = ~np.eye(35, dtype=bool)
        for f in range(5):
            for i in range(35):
                for j in range(35):
                    x = features[tid+'__residual'][f, i] + features[tid+'__common'][f, j]
                    ref = .5*scalar_unit(native[i]) + .5*scalar_unit(x)
                    error = float(abs(ref-cf[f, i, j]).max())
                    audit['max_scalar_error'] = max(audit['max_scalar_error'], error)
                    assert error < 1e-11 and ref.argmax() == cp[f, i, j]
                    audit['exchange_scalar_scores'] += 1
        ok = cp == truth[None, :, None]
        count = int(ok[:, off].sum())
        shift_counts = [int(ok[:, np.arange(35), (np.arange(35)+k)%35].sum()) for k in range(1, 35)]
        assert sum(shift_counts) == count
        e['common_exchange'] = dict(correct_events=count, total_events=5*35*34,
                                    mean_accuracy_pp=count*100/(5*35*34), all_nonzero_shift_correct_events=shift_counts)
        a = e['conditions']['original']['mean_accuracy_pp']
        e['contrasts'] = {k+'_minus_original': e['conditions'][k]['mean_accuracy_pp']-a
                          for k in ['common', 'residual', 'support_reference']}
        e['contrasts']['original_minus_common_exchange'] = a-e['common_exchange']['mean_accuracy_pp']
        episodes.append(e)
    assert audit['primary_scalar_scores'] == 11200 and audit['exchange_scalar_scores'] == 98000
    assert audit['native_outcomes_reproduced'] == audit['teacher_outcomes_reproduced'] == 16
    audit['status'] = 'passed'
    write(run/'audit.json', audit)
    return episodes


def summarize(episodes, cfg):
    values = {}
    groups = [[e for e in episodes if e['dataset'] == d] for d in cfg['datasets']]
    for name, es in [('all', episodes), *zip(cfg['datasets'], groups)]:
        values[name] = dict(task_count=len(es), E_slots=len(es)*35,
            native_accuracy_pp=float(np.mean([e['native_correct']*100/35 for e in es])),
            conditions={k: {key: float(np.mean([e['conditions'][k][key] for e in es]))
                            for key in ['mean_accuracy_pp', 'rescue_events', 'break_events']}
                        for k in FAMILIES},
            common_exchange_accuracy_pp=float(np.mean([e['common_exchange']['mean_accuracy_pp'] for e in es])),
            common_energy_fraction_mean=float(np.mean([e['common_energy_fraction'] for e in es])))
    rng = np.random.default_rng(20261022)
    draws = [rng.integers(0, 4, size=(8000, 4)) for _ in groups]
    contrasts = {}
    for key in episodes[0]['contrasts']:
        data = [np.array([e['contrasts'][key] for e in g]) for g in groups]
        boot = np.mean([a[b].mean(1) for a, b in zip(data, draws)], axis=0)
        contrasts[key] = dict(mean_pp=float(np.mean(data)), descriptive_bootstrap95_pp=np.quantile(boot, [.025, .975]).tolist(),
                              by_dataset_mean_pp={d: float(a.mean()) for d, a in zip(cfg['datasets'], data)})
    return dict(values=values, contrasts=contrasts)


def main():
    begin, cpu = time.monotonic(), time.process_time()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(_signum, _frame):
        raise TimeoutError('Registered120second CPU stage exhausted;no automatic extension.')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_stage_wall_seconds'])
    run = None
    try:
        check = smoke()
        run, m, tasks, inputs, splits = register(cfg)
        write(run/'smoke.json', check)
        features, scores, audit = prepare(run, m, tasks, inputs, splits)
        episodes = evaluate(run, m, tasks, features, scores, audit)
        metrics = summarize(episodes, cfg)
        resources = dict(CPU_stage_wall_seconds=time.monotonic()-begin, CPU_process_seconds=time.process_time()-cpu,
                         peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         GPU_seconds=0, new_model_forwards=0, new_readout_fits=0, new_neural_fits=0)
        assert resources['peak_host_RSS_bytes'] < cfg['budget']['host_memory_GiB']*1024**3
        summary = dict(status='completed_audited_pending_interpretation', episodes=episodes, metrics=metrics,
                       audit=audit, resources=resources, new_method_claim=False, confirmation_claim=False, goal_complete=False)
        write(run/'summary.json', summary)
        m.update(status='completed_audited', summary_sha256=sha(run/'summary.json'), resources=resources)
        write(run/'metadata.json', m)
        import json
        print(json.dumps(dict(run=str(run), status=m['status'], metrics=metrics, resources=resources), ensure_ascii=False), flush=True)
    except BaseException as exc:
        if run is not None:
            write(run/'failure.json', dict(error=repr(exc), CPU_stage_seconds=time.monotonic()-begin))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
