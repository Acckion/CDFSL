"""Registered CPU-only raw-pixel evidence diagnostic."""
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
from PIL import __version__ as PIL_VERSION
import raw_frequency_information as method

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/raw_frequency_information.json'


def read(p): return json.loads(Path(p).read_text())
def write(p, v): Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def limit(seconds):
    def stop(*_): raise TimeoutError('Registered cumulative CPU300s limit')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def check(run, meta):
    for p, h in meta['source_hashes'].items():
        assert sha(ROOT / p) == sha(run / Path(p).name) == h
    for p, h in meta['parent_hashes'].items(): assert sha(p) == h
    for p, h in meta['artifact_hashes'].items(): assert sha(run / p) == h


def prepare():
    started = time.monotonic(); limit(60)
    cfg = read(CONFIG); parent = ROOT / cfg['source_run']; pm = read(parent / 'metadata.json')
    assert pm['status'] == 'completed_audited' and read(parent / 'audit.json')['status'] == 'passed'
    tasks = read(parent / 'tasks.json')
    assert len(tasks) == 8
    tasks = sorted(tasks, key=lambda t: (cfg['datasets'].index(t['dataset']), t['episode_id']))
    images = read(parent / 'images.json')
    assert {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(t['episode_id'] in [0, 1] for t in tasks)
    parents = [parent / name for name in ['metadata.json', 'audit.json', 'tasks.json', 'images.json']]
    inputs = {}
    for t in tasks:
        assert len(t['image_keys']) == 100 and len(set(t['image_keys'])) == 100
        out = Path(t['cached']['output']); assert sha(out) == t['cached']['output_sha256']; parents.append(out)
        with np.load(out) as z:
            for key in ['native_logits', 'adapted_F', 'frozen_F']:
                inputs[t['task_id']+'__'+key] = z[key]
    paths = ['scripts/raw_frequency_information.py', 'scripts/run_raw_frequency_information.py',
             'scripts/audit_raw_frequency_information.py', str(CONFIG.relative_to(ROOT)),
             'docs/literature/raw_frequency_information_20261020.json', 'docs/EXPERIMENT_RULES.md']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_raw_frequency_information')
    run.mkdir()
    for p in paths: shutil.copy2(ROOT / p, run / Path(p).name)
    write(run / 'tasks.json', tasks); write(run / 'images.json', images)
    np.savez_compressed(run / 'native_inputs.npz', **inputs)
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT, timeout=30))
    meta = dict(status='frozen', config=cfg, source_hashes={p: sha(ROOT / p) for p in paths},
                parent_hashes={str(p): sha(p) for p in parents},
                artifact_hashes={p: sha(run / p) for p in ['tasks.json', 'images.json', 'native_inputs.npz']},
                source_provenance=pm['source_provenance'], imported_source_sha256=pm['imported_source_sha256'],
                weights=pm['weights'], weights_sha256=pm['weights_sha256'],
                git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                python=sys.version, numpy=np.__version__, PIL=PIL_VERSION, CPU_threads=2,
                CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                CPU_prepare_seconds=time.monotonic()-started, prepare_command=[sys.executable, *sys.argv], stages={}, failures=[])
    write(run / 'metadata.json', meta)
    print(json.dumps(dict(run=str(run), status=meta['status'], CPU_prepare_seconds=meta['CPU_prepare_seconds'])), flush=True)


def smoke():
    x = np.full((224, 224, 3), .25)
    np.testing.assert_allclose(method.haar(x)[:288], np.log(1e-6), atol=1e-14)
    wave = np.sin(2*np.pi*np.arange(224)/8)[None, :, None]
    x = np.broadcast_to(wave, (224, 224, 3)).copy()
    h = next(method.bands(x))
    assert np.square(h[0]).mean() > .01
    assert np.abs(h[1]).max() < 1e-14 and np.abs(h[2]).max() < 1e-14
    y, invariants = method.phase(x, method.PHASE_SEEDS[0], 'synthetic')
    np.testing.assert_allclose(method.power(x), method.power(y), atol=1e-8)
    f = method.standardize(np.random.default_rng(83873).normal(size=(100, 10)))
    np.testing.assert_allclose(method.ridge(np.c_[f, f]/np.sqrt(2)), method.ridge(f), atol=1e-12)
    # Predictions at a query are independent of every other query row.
    alt = f.copy(); alt[26:] = 1e6
    np.testing.assert_allclose(method.ridge(alt)[25], method.ridge(f)[25], atol=1e-12)
    return dict(status='passed', constant_zero_highpass=True, sinusoid_orientation=True,
                phase_invariants=invariants, duplicate_branch_equivalence=True, query_row_independence=True)


def compute(run):
    started = time.monotonic(); m = read(run / 'metadata.json')
    assert m['status'] == 'frozen' and not m['failures']
    limit(300-m['CPU_prepare_seconds'])
    record = dict(status='running', command=[sys.executable, *sys.argv]); m['stages']['compute'] = record
    def save():
        record['elapsed_seconds'] = time.monotonic()-started; write(run / 'metadata.json', m)
    save()
    try:
        check(run, m)
        write(run / 'smoke.json', smoke())
        images = read(run / 'images.json'); features = {}; rows = []
        for key, row in images.items():
            assert sha(row['path']) == row['sha256']
            pix = method.crop(row['path'])
            assert hashlib.sha256(pix.tobytes()).hexdigest() == row['crop224_sha256']
            x = pix.astype(np.float64)/255
            values = dict(Haar=method.haar(x), RGB=method.rgb(x), power=method.power(x))
            errors = []
            for seed in method.PHASE_SEEDS:
                y, error = method.phase(x, seed, key)
                values['phase_'+str(seed)] = method.haar(y); errors.append(error)
            assert values['Haar'].shape == (294,) and all(np.all(np.isfinite(v)) for v in values.values())
            features[key] = values
            rows.append(dict(image_key=key, crop224_sha256=row['crop224_sha256'],
                             **{k: max(e[k] for e in errors) for k in errors[0]}))
        keys = list(images)
        cache = {kind: np.stack([features[k][kind] for k in keys]) for kind in features[keys[0]]}
        np.savez_compressed(run / 'measurements.npz', **cache)
        write(run / 'measurement_keys.json', keys); write(run / 'image_checks.json', rows)
        # No query labels/outcomes consumed before measurement construction completes.
        tasks = read(run / 'tasks.json'); lookup = {k: i for i, k in enumerate(keys)}
        labels = np.repeat(np.arange(5), 15); outputs = {}; accuracies = []
        with np.load(run / 'native_inputs.npz') as inputs:
            for t in tasks:
                tid = t['task_id']; idx = [lookup[k] for k in t['image_keys']]
                scores = method.readouts(inputs[tid+'__native_logits'], inputs[tid+'__adapted_F'],
                                         inputs[tid+'__frozen_F'], {k: v[idx] for k, v in cache.items()})
                acc = {k: float(100*np.mean(s[25:].argmax(1) == labels)) for k, s in scores.items()}
                for state in ['joint', 'frozen']:
                    acc[state+'_F_plus_phase_mean'] = float(np.mean([acc[state+'_F_plus_phase_'+str(s)] for s in method.PHASE_SEEDS]))
                accuracies.append(acc)
                outputs.update({tid+'__'+k: v for k, v in scores.items()})
        np.savez_compressed(run / 'scores.npz', **outputs)
        write(run / 'per_episode.json', [dict(task_id=t['task_id'], dataset=t['dataset'], episode_id=t['episode_id'], accuracy_percent=a)
                                        for t, a in zip(tasks, accuracies)])
        write(run / 'summary.json', method.summarize(tasks, accuracies, m['config']))
        for p in ['smoke.json', 'measurements.npz', 'measurement_keys.json', 'image_checks.json', 'scores.npz', 'per_episode.json', 'summary.json']:
            m['artifact_hashes'][p] = sha(run / p)
        record.update(status='completed', unique_images=len(images), tasks=len(tasks), new_neural_fits=0, GPU_seconds=0)
        m['status'] = 'computed_pending_audit'; save()
        print(json.dumps(dict(status=m['status'], CPU_seconds=record['elapsed_seconds'], run=str(run))), flush=True)
    except BaseException as e:
        record['status'] = 'failed'; m['status'] = 'failed'; m['failures'].append(dict(stage='compute', type=type(e).__name__, message=str(e))); save(); raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--prepare', action='store_true'); p.add_argument('--run', type=Path)
    a = p.parse_args()
    if a.prepare: prepare()
    else: compute(a.run.resolve())
