"""Cache-only common-readout diagnosis of the fixed72-task KD replication."""
import argparse
from datetime import datetime, timezone
import hashlib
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
CONFIG = ROOT / 'experiments/configs/kd_readout_replication.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def timer(seconds):
    def stop(*_):
        raise TimeoutError('Fixed CPU diagnosis cap')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def processed(features):
    x = np.asarray(features, np.float64)
    assert x.ndim == 2 and len(x) >= 25 and np.isfinite(x).all()
    n = np.linalg.norm(x, axis=1, keepdims=True)
    assert (n > 1e-12).all()
    x = x / n
    x = x - x[:25].mean(0)
    rms = np.sqrt(np.mean(np.sum(x[:25] ** 2, axis=1)))
    assert rms > 1e-12
    return x / rms


def ridge(x):
    y = np.eye(5)[np.arange(25) // 5] - .2
    return x @ x[:25].T @ np.linalg.solve(x[:25] @ x[:25].T + np.eye(25), y) + .2


def smoke():
    x = np.random.default_rng(83972).normal(size=(100, 13))
    z = processed(x)
    u, sv, vh = np.linalg.svd(z[:25], full_matrices=False)
    w = (vh.T * (sv / (sv * sv + 1))) @ u.T @ (np.eye(5)[np.arange(25) // 5] - .2)
    np.testing.assert_allclose(ridge(z), z @ w + .2, atol=1e-11, rtol=0)
    np.testing.assert_allclose(ridge(processed(x[:26]))[-1], ridge(z)[25], atol=1e-11, rtol=0)
    return dict(status='passed', primal_dual=True, query_batch_independent=True)


def check(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT / p) == sha(run / 'source' / p) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifact_hashes'].items():
        assert sha(run / p) == h


def prepare():
    start = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    synthetic = smoke()
    source = ROOT / cfg['source_run']
    pm = read(source / 'metadata.json')
    assert pm['status'] == read(source / 'summary.json')['status'] == 'completed_audited'
    assert read(source / 'audit.json')['status'] == 'passed'
    assert sha(source / 'audit.json') == pm['audit_sha256']
    tasks = read(source / 'tasks.json')
    rr = {(r['task_id'], r['condition']): r for r in (json.loads(s) for s in (source / 'full_conditions.jsonl').read_text().splitlines())}
    inputs = []
    parents = [source / p for p in ['metadata.json', 'summary.json', 'audit.json', 'tasks.json', 'images.json', 'full_conditions.jsonl']]
    for t in tasks:
        assert t['episode_id'] in range(2, 20) and len(t['image_keys']) == 100
        assert len(set(t['image_keys'])) == 100
        for c in cfg['conditions']:
            r = t['cached'] if c == 'joint' else rr[t['task_id'], c]
            path = Path(r['output']) if c == 'joint' else source / r['output']
            assert sha(path) == r['output_sha256']
            parents.append(path)
            fkey, zkey = ('adapted_F', 'native_logits') if c == 'joint' else ('F', 'logits')
            with np.load(path) as z:
                features, logits = z[fkey], z[zkey]
                assert features.shape == (100, 512) and logits.shape == (100, 5)
                assert np.isfinite(features).all() and np.isfinite(logits).all()
                if c == 'joint' and t['dataset'] in ['CropDiseases', 'ChestX'] and t['episode_id'] == 2:
                    np.testing.assert_allclose(ridge(processed(features[:26]))[-1], ridge(processed(features))[25], atol=1e-11, rtol=0)
            inputs.append(dict(task_id=t['task_id'], condition=c, path=str(path), sha256=r['output_sha256'], feature_key=fkey, logit_key=zkey))
    assert len(tasks) == 72 and len(inputs) == 360
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_kd_readout_replication')
    run.mkdir()
    sources = ['scripts/run_kd_readout_replication.py', 'scripts/audit_kd_readout_replication.py', str(CONFIG.relative_to(ROOT)), 'docs/literature/kd_readout_replication_20261020.json', 'docs/EXPERIMENT_RULES.md']
    for p in sources:
        dst = run / 'source' / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / p, dst)
    for p, v in [('tasks.json', tasks), ('inputs.json', inputs), ('smoke.json', synthetic)]:
        write(run / p, v)
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']), ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    m = dict(status='registered', config=cfg, source_hashes={p: sha(ROOT / p) for p in sources}, parent_hashes={str(p): sha(p) for p in parents}, artifact_hashes={p: sha(run / p) for p in ['tasks.json', 'inputs.json', 'smoke.json']}, source_data_provenance=pm['source_provenance'], source_image_manifest_sha256=sha(source / 'images.json'), imported_baseline_hashes=pm['imported_source_sha256'], weights_sha256=pm['weights_sha256'], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), python=sys.version, numpy=np.__version__, command=[sys.executable, *sys.argv], environment={k: os.environ[k] for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']}, CPU_prepare_seconds=time.monotonic() - start, GPU_seconds=0, new_neural_fits=0, failures=[])
    write(run / 'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)), status='registered', tasks=72, readouts=360, CPU_prepare_seconds=m['CPU_prepare_seconds'])), flush=True)


def summarize(episodes, cfg):
    counts = {k: np.array([[e['counts'][k] for e in episodes if e['dataset'] == d] for d in cfg['datasets']]) for k in episodes[0]['counts']}
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(8000, 4, 18))
    def stats(values):
        boot = np.stack([values[i][draws[:, i]].mean(1) for i in range(4)]).mean(0) * 100 / 75
        return dict(mean_pp=float(values.mean() * 100 / 75), CI97_5_pp=np.quantile(boot, [.0125, .9875]).tolist(), descriptive_CI95_pp=np.quantile(boot, [.025, .975]).tolist(), by_dataset_pp={d: float(values[i].mean() * 100 / 75) for i, d in enumerate(cfg['datasets'])}, by_dataset_normal95={d: ((values[i].mean() + np.array([-1., 1.]) * 1.96 * values[i].std(ddof=1) / np.sqrt(18)) * 100 / 75).tolist() for i, d in enumerate(cfg['datasets'])})
    visual = counts['Qwen_ridge'] - counts['joint_ridge']
    native = counts['Qwen_native'] - counts['joint_native']
    return dict(accuracy={k: stats(v) for k, v in counts.items()}, primary=dict(visual_Qwen_minus_joint=stats(visual), readout_interaction=stats(visual-native)), secondary_Qwen_ridge_controls={c: stats(counts['Qwen_ridge']-counts[c+'_ridge']) for c in cfg['conditions'][2:]})


def execute(run):
    start = time.monotonic()
    m = read(run / 'metadata.json')
    assert m['status'] == 'registered'
    cfg = m['config']
    timer(cfg['budget']['CPU_analysis_seconds'])
    m['status'] = 'analysis_running'
    write(run / 'metadata.json', m)
    try:
        check(run, m)
        tasks = read(run / 'tasks.json')
        inputs = {(r['task_id'], r['condition']): r for r in read(run / 'inputs.json')}
        old = {e['task_id']: e for e in read(ROOT / cfg['source_run'] / 'summary.json')['episodes']}
        truth = np.arange(75) // 15
        episodes, records = [], []
        (run / 'outputs').mkdir()
        for t in tasks:
            tid = t['task_id']
            scores = {}
            for c in cfg['conditions']:
                r = inputs[tid, c]
                with np.load(r['path']) as z:
                    scores[c+'_ridge'] = ridge(processed(z[r['feature_key']]))[25:]
                    scores[c+'_native'] = z[r['logit_key']][25:].astype(float)
                assert np.isfinite(scores[c+'_ridge']).all()
            pred = {k: v.argmax(1) for k, v in scores.items()}
            correct = {k: p == truth for k, p in pred.items()}
            counts = {k: int(v.sum()) for k, v in correct.items()}
            assert {c: counts[c+'_native'] for c in cfg['conditions']} == old[tid]['correct']
            path = run / 'outputs' / (tid + '.npz')
            np.savez_compressed(path, **scores)
            records.append(dict(task_id=tid, path=str(path.relative_to(run)), sha256=sha(path)))
            episodes.append(dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'], counts=counts, predictions={k: v.tolist() for k, v in pred.items()}, ridge_native_transitions={c: dict(corrected=int(np.sum(correct[c+'_ridge'] & ~correct[c+'_native'])), broken=int(np.sum(~correct[c+'_ridge'] & correct[c+'_native']))) for c in cfg['conditions']}))
        result = dict(status='completed_pending_audit', config=cfg, run=str(run.relative_to(ROOT)), episodes=episodes, **summarize(episodes, cfg), archived_native_contrast=read(ROOT / cfg['source_run'] / 'summary.json')['contrasts']['joint'], no_method_promotion=True, data_role=cfg['data_role'])
        write(run / 'records.json', records)
        write(run / 'summary.json', result)
        m.update(status='completed_pending_audit', CPU_analysis_seconds=time.monotonic()-start, analysis_command=[sys.executable, *sys.argv], records_sha256=sha(run/'records.json'))
        write(run / 'metadata.json', m)
        print(json.dumps({k: result[k] for k in ['status', 'accuracy', 'primary', 'secondary_Qwen_ridge_controls']}, ensure_ascii=False), flush=True)
    except BaseException as error:
        m['status'] = 'technical_failure'
        m['failures'].append(dict(type=type(error).__name__, message=str(error)))
        write(run / 'metadata.json', m)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    prepare() if args.run is None else execute(args.run.resolve())
