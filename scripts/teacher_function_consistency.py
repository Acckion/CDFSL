"""Cached teacher-definition diagnostic. Never adapts features or calls an encoder."""
import argparse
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
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/teacher_function_consistency.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for data in iter(lambda: stream.read(1024**2), b''):
            h.update(data)
    return h.hexdigest()


def cap(seconds):
    def stop(*_):
        raise TimeoutError('Declared CPU stage wall-time cap')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def predict(features, train, primal=False):
    n = len(train)
    if not primal:
        x = np.asarray(features, float)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        assert np.isfinite(x).all() and np.min(norms) > 1e-12
        x = x/norms
        a = x[train]
        mu = a.mean(0)
        scale = np.sqrt(np.mean(np.sum((a-mu)**2, axis=1)))
        assert scale > 1e-12
        a, b = (a-mu)/scale, (x-mu)/scale
        y = np.eye(5)[np.asarray(train)//5]-.2
        return b@a.T@np.linalg.solve(a@a.T+(n/25)*np.eye(n), y)+.2
    x = np.vstack([v.astype(float)/np.sqrt(np.dot(v.astype(float), v.astype(float))) for v in features])
    mean = np.sum(x[train], axis=0)/n
    a = x[train]-mean
    scale = np.linalg.norm(a)/np.sqrt(n)
    assert scale > 1e-12
    u, s, vh = np.linalg.svd(a/scale, full_matrices=False)
    targets = np.array([[float(c == i//5)-.2 for c in range(5)] for i in train])
    w = vh.T@((s/(s*s+n/25))[:, None]*(u.T@targets))
    return ((x-mean)/scale)@w+.2


def norm(z, scalar=False):
    if scalar:
        result = []
        for row in z:
            v = np.array([float(x)-sum(map(float, row))/5 for x in row])
            length = sum(float(x)*float(x) for x in v)**.5
            assert length > 1e-12
            result.append(v/length)
        return np.array(result)
    v = z-z.mean(1, keepdims=True)
    lengths = np.linalg.norm(v, axis=1, keepdims=True)
    assert np.min(lengths) > 1e-12
    return v/lengths


def probabilities(scores, normalized=False):
    r = scores-scores.mean(1, keepdims=True)
    if normalized:
        r = r/np.linalg.norm(r, axis=1, keepdims=True)
    z = 4*r
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p/p.sum(1, keepdims=True)


def metrics(native, full, folds, scalar=False):
    truth = np.repeat(np.arange(5), 15)
    good = lambda z: int(np.sum(z.argmax(1) == truth))
    combine = lambda z: (norm(native, scalar)+norm(z, scalar))/2
    counts = dict(native=good(native), full5_teacher=good(full), full5_fusion=good(combine(full)))
    per_fold = [dict(teacher=good(z), fusion=good(combine(z))) for z in folds]
    counts.update(expected4_teacher=sum(v['teacher'] for v in per_fold)/5,
                  expected4_fusion=sum(v['fusion'] for v in per_fold)/5)
    return counts, per_fold


def statistics(episodes, cfg, independent=False):
    arrays = {c: np.array([[e['correct'][c] for e in episodes if e['dataset'] == d] for d in cfg['datasets']], float)
              for c in episodes[0]['correct']}
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(8000, 4, 18))
    def stat(v, level):
        if independent:
            boot = sum(v[j][draws[:, j]].sum(1) for j in range(4))*100/(72*75)
        else:
            boot = np.stack([v[j][draws[:, j]].mean(1) for j in range(4)]).mean(0)*100/75
        alpha = (1-level)/2
        return dict(mean_pp=float(v.mean()*100/75), interval_level=level,
                    CI_pp=np.quantile(boot, [alpha, 1-alpha]).tolist(),
                    by_dataset_pp={d: float(v[j].mean()*100/75) for j, d in enumerate(cfg['datasets'])})
    primary = dict(full5_fusion_minus_expected4_fusion=stat(arrays['full5_fusion']-arrays['expected4_fusion'], .975),
                   expected4_fusion_minus_native=stat(arrays['expected4_fusion']-arrays['native'], .975))
    loss, retained = [primary[k]['CI_pp'] for k in cfg['statistics']['primary']]
    eq = stat(arrays['full5_fusion']-arrays['expected4_fusion'], .95)
    eq['within_half_pp'] = -.5 < eq['CI_pp'][0] and eq['CI_pp'][1] < .5
    return dict(accuracy={c: stat(v, .95) for c, v in arrays.items()}, primary=primary,
                context_contrast_equivalence=eq,
                interpretation_conditions=dict(dominant_context_loss_weakened=loss[1] < .5 and retained[0] > 1,
                    substantial_upstream_loss_supported=loss[0] > 1 and retained[1] < .5))


def verify(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifacts'].items():
        assert sha(run/p) == h


def prepare():
    started = time.monotonic()
    cfg = read(CONFIG)
    cap(cfg['budget']['prepare_wall_seconds'])
    source, feature = ROOT/cfg['source_run'], ROOT/cfg['feature_run']
    sm, fm = read(source/'metadata.json'), read(feature/'metadata.json')
    assert sm['status'] == fm['status'] == 'completed_audited'
    assert read(source/'audit.json')['status'] == read(feature/'audit.json')['status'] == 'passed'
    assert sha(source/'audit.json') == sm['audit_sha256']
    assert sha(source/'teacher_targets.npz') == sm['artifact_hashes']['teacher_targets.npz']
    tasks = read(source/'tasks.json')
    feature_tasks = {t['task_id']: t for t in read(feature/'tasks.json')}
    feature_digests = {r['task_id']: r['sha256'] for r in read(feature/'feature_records.json')}
    old = {e['task_id']: e for e in read(feature/'summary.json')['episodes']}
    parents = [p/f for p in [source, feature] for f in ['metadata.json', 'audit.json', 'tasks.json']]
    parents += [source/'teacher_targets.npz', source/'images.json', feature/'summary.json', feature/'feature_records.json']
    inputs = []
    assert len(tasks) == 72
    for d in cfg['datasets']:
        assert sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == list(range(2, 20))
    for t in tasks:
        tid = t['task_id']
        assert t['image_keys'] == feature_tasks[tid]['image_keys'] and len(set(t['image_keys'])) == 100
        f, s = feature/'features'/(tid+'.npz'), feature/'scores'/(tid+'.npz')
        assert sha(f) == feature_digests[tid] and sha(s) == old[tid]['score_sha256']
        parents.extend([f, s])
        inputs.append(dict(task_id=tid, features=str(f), original_scores=str(s)))
    rng = np.random.default_rng(84130)
    toy = rng.normal(size=(100, 11))
    errors = []
    for train in [np.arange(25), np.setdiff1d(np.arange(25), np.arange(0, 25, 5))]:
        errors.append(float(np.max(abs(predict(toy, train)-predict(toy, train, True)))))
    assert max(errors) < 5e-13
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_function_consistency')
    run.mkdir()
    sources = ['scripts/teacher_function_consistency.py', str(CONFIG.relative_to(ROOT)),
               'docs/literature/teacher_function_consistency_20261020.json', 'docs/EXPERIMENT_RULES.md',
               'scripts/support_negative_class_distillation.py', 'scripts/run_kd_teacher_confidence.py',
               'scripts/semantic_compatibility_evidence.py', 'scripts/vlm_head_evidence.py']
    for p in sources:
        dest = run/'source'/p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/p, dest)
    write(run/'tasks.json', tasks)
    write(run/'inputs.json', inputs)
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff'])]:
        (run/name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    m = dict(status='registered', config=cfg, source_hashes={p: sha(ROOT/p) for p in sources},
             parent_hashes={str(p): sha(p) for p in parents}, artifacts={p: sha(run/p) for p in ['tasks.json', 'inputs.json']},
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             python=sys.version, numpy=np.__version__, environment={k: os.environ[k] for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
             weights_sha256=sm['weights_sha256'], teacher_revision=sm['teacher_model_revision'],
             teacher_model_manifest_sha256=sm['teacher_model_manifest_sha256'], source_provenance=sm['source_provenance'],
             smoke_dual_primal_max_errors=errors, prepare_command=[sys.executable, *sys.argv],
             CPU_prepare_seconds=time.monotonic()-started, GPU_seconds=0, failures=[])
    write(run/'metadata.json', m)
    print(dict(run=str(run.relative_to(ROOT)), status=m['status'], CPU_prepare_seconds=m['CPU_prepare_seconds']), flush=True)


def execute(run, audit=False):
    started = time.monotonic()
    m = read(run/'metadata.json')
    cfg = m['config']
    stage = 'audit' if audit else 'analysis'
    cap(cfg['budget'][stage+'_wall_seconds'])
    verify(run, m)
    assert m['status'] == ('analysis_completed' if audit else 'registered')
    if not audit:
        (run/'scores').mkdir()
    targets = np.load(ROOT/cfg['source_run']/'teacher_targets.npz')
    inputs = {r['task_id']: r for r in read(run/'inputs.json')}
    stored = {e['task_id']: e for e in read(run/'episodes.json')} if audit else {}
    records = []
    maximum = dict(original5shot_score=0., heldout_RAW_target=0., heldout_NORM_target=0., primal_score=0., scalar_fusion=0.)
    for t in read(run/'tasks.json'):
        tid, row = t['task_id'], inputs[t['task_id']]
        with np.load(row['features']) as z:
            x = z['V']
        assert x.shape == (100, 2048)
        full = predict(x, np.arange(25), audit)
        folds, heldout = [], np.empty((25, 5))
        for k in range(5):
            held = np.arange(k, 25, 5)
            tr = np.setdiff1d(np.arange(25), held)
            v = predict(x, tr, audit)
            folds.append(v)
            heldout[held] = v[held]
        folds = np.array(folds)
        with np.load(row['original_scores']) as old:
            native = old['native'].astype(float)
            error = float(np.max(abs(full[25:]-old['V_ridge'])))
            maximum['original5shot_score'] = max(maximum['original5shot_score'], error)
            assert error < 3e-12
            np.testing.assert_array_equal(full[25:].argmax(1), old['V_ridge'].argmax(1))
            mixed = (norm(native, audit)+norm(full[25:], audit))/2
            error = float(np.max(abs(mixed-old['J_V_ridge'])))
            maximum['scalar_fusion'] = max(maximum['scalar_fusion'], error)
            assert error < 3e-12
            np.testing.assert_array_equal(mixed.argmax(1), old['J_V_ridge'].argmax(1))
        for name, normalized in [('RAW', False), ('NORM', True)]:
            error = float(np.max(abs(probabilities(heldout, normalized)-targets[tid+'__'+name+'_full'])))
            maximum['heldout_'+name+'_target'] = max(maximum['heldout_'+name+'_target'], error)
            assert error < 3e-12
        counts, fold_counts = metrics(native, full[25:], folds[:, 25:], audit)
        episode = dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'], correct=counts, per_fold_correct=fold_counts)
        path = run/'scores'/(tid+'.npz')
        if audit:
            assert episode == stored[tid]
            assert sha(path) == m['artifacts'][str(path.relative_to(run))]
            with np.load(path) as z:
                for name, v in [('full5', full), ('folds4', folds)]:
                    error = float(np.max(abs(z[name]-v)))
                    maximum['primal_score'] = max(maximum['primal_score'], error)
                    assert error < 3e-12
        else:
            np.savez_compressed(path, full5=full, folds4=folds)
            m['artifacts'][str(path.relative_to(run))] = sha(path)
        records.append(episode)
    result = statistics(records, cfg, audit)
    assert abs(result['accuracy']['native']['mean_pp']-65.87037037037038) < 1e-10
    full_gain = result['accuracy']['full5_fusion']['mean_pp']-result['accuracy']['native']['mean_pp']
    assert abs(full_gain-2.1481481481481484) < 1e-10
    if audit:
        original = read(run/'summary.json')
        def close(a, b):
            if isinstance(a, dict):
                assert set(a) == set(b)
                for key in a:
                    close(a[key], b[key])
            elif isinstance(a, list):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
            elif isinstance(a, float):
                assert abs(a-b) < 1e-12
            else:
                assert a == b
        for key in result:
            close(result[key], original[key])
        seconds = time.monotonic()-started
        total = seconds+m['CPU_prepare_seconds']+m['CPU_analysis_seconds']
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
        assert total <= cfg['budget']['CPU_total_wall_seconds'] and rss < cfg['budget']['memory_GiB']
        verification = dict(status='passed', tasks=72, primary_readouts=432, independent_primal_SVD=True,
            maxima=maximum, scalar_fusion_and_bootstrap_replayed=True, CPU_audit_seconds=seconds,
            CPU_total_seconds=total, peak_CPU_RSS_GiB=rss, GPU_seconds=0, command=[sys.executable, *sys.argv], script_sha256=sha(__file__))
        write(run/'audit.json', verification)
        original.update(status='completed_audited', audit=verification)
        write(run/'summary.json', original)
        m.update(status='completed_audited', audit_sha256=sha(run/'audit.json'), summary_sha256=sha(run/'summary.json'))
        write(run/'metadata.json', m)
        print(verification, flush=True)
    else:
        write(run/'episodes.json', records)
        result.update(status='analysis_completed', config=cfg, run=str(run.relative_to(ROOT)), maxima=maximum)
        write(run/'summary.json', result)
        m['artifacts']['episodes.json'] = sha(run/'episodes.json')
        m.update(status='analysis_completed', CPU_analysis_seconds=time.monotonic()-started,
                 analysis_command=[sys.executable, *sys.argv])
        write(run/'metadata.json', m)
        print(dict(status=m['status'], CPU_analysis_seconds=m['CPU_analysis_seconds']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--run', type=Path)
    p.add_argument('--stage', choices=['analysis', 'audit'])
    args = p.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    if args.prepare:
        prepare()
    else:
        try:
            execute(args.run.resolve(), args.stage == 'audit')
        except BaseException as error:
            m = read(args.run/'metadata.json')
            m['failures'].append(dict(stage=args.stage, type=type(error).__name__, message=str(error)))
            m['status'] = 'technical_failure'
            write(args.run/'metadata.json', m)
            raise
