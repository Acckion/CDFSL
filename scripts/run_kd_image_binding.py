"""One prespecified within-class soft-target reassignment control, not a new method."""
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
from PIL import Image
import torch
from run_kd_readout_replication import ROOT, read, write, sha, timer
from run_kd_normalization_intervention import execute, check

CONFIG = ROOT / 'experiments/configs/kd_image_binding.json'


def lines(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def reassign(q, task_id, seed):
    q = np.asarray(q, np.float64)
    assert q.shape == (25, 5) and np.isfinite(q).all()
    entropy = int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(np.random.SeedSequence([seed, entropy]))
    index = np.concatenate([5*c + rng.permutation(5) for c in range(5)])
    assert np.array_equal(index // 5, np.arange(25) // 5)
    return q[index].copy(), index


def prepare():
    start = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_max_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    source, original, score = [ROOT / cfg[k] for k in ['raw_run', 'source_run', 'score_run']]
    sm, om, pm = [read(p / 'metadata.json') for p in [source, original, score]]
    for p, m in zip([source, original, score], [sm, om, pm]):
        assert m['status'] == 'completed_audited'
        assert read(p / 'audit.json')['status'] == 'passed'
        assert sha(p / 'audit.json') == m['audit_sha256']
    tasks, images = read(source / 'tasks.json'), read(source / 'images.json')
    assert tasks == read(original / 'tasks.json') == read(score / 'tasks.json')
    assert len(tasks) == 72
    assert all(sum(t['dataset'] == d for t in tasks) == 18 for d in cfg['datasets'])
    for row in images.values():
        assert sha(row['path']) == row['sha256']
        with Image.open(row['path']) as image:
            image.verify()
        with Image.open(row['path']) as image:
            image.convert('RGB').load()
    parents = [p / f for p in [source, original, score] for f in ['metadata.json', 'audit.json', 'tasks.json']]
    parents += [source/'images.json', original/'images.json']
    previous_run = ROOT / cfg['prior_resource_attempt']
    previous = read(previous_run/'metadata.json')
    assert previous['status'] == 'technical_failure' and 'full' not in previous['stages']
    previous_GPU = previous.get('prior_GPU_seconds', 0) + sum(v['elapsed_seconds'] for v in previous['stages'].values())
    assert abs(previous_GPU + cfg['budget']['GPU_total_seconds_including_smoke'] - cfg['budget']['GPU_total_seconds_all_attempts']) < 1e-9
    parents += [previous_run/'metadata.json', previous_run/'teacher_audit.json']
    parents += [source / 'teacher_targets.npz', source / 'full_conditions.jsonl', source / 'archived_conditions.json', score / 'outputs.json']
    old_targets = np.load(source / 'teacher_targets.npz')
    old_archive = read(source / 'archived_conditions.json')
    score_rows = {r['task_id']: r for r in read(score / 'outputs.json')}
    values, indexes, archive = {}, {}, {}
    for t in tasks:
        tid = t['task_id']
        assert t['episode_id'] in range(2, 20) and len(set(t['image_keys'])) == 100
        q = old_targets[tid + '__RAW_full']
        shuffled, index = reassign(q, tid, cfg['permutation_seed'])
        values[tid + '__RAW_rowshuffle'] = shuffled
        values[tid + '__RAW_full'] = q.copy()
        values[tid + '__NORM_full'] = old_targets[tid + '__NORM_full'].copy()
        indexes[tid] = index.tolist()
        archive[tid + '__NORM_full'] = old_archive[tid + '__NORM_full']
        for k in ['output', 'adapters']:
            p = original / archive[tid + '__NORM_full'][k]
            assert sha(p) == archive[tid + '__NORM_full'][k + '_sha256']
            parents.append(p)
            p = Path(t['cached'][k])
            assert sha(p) == t['cached'][k + '_sha256']
            parents.append(p)
        p = score / score_rows[tid]['path']
        assert sha(p) == score_rows[tid]['sha256']
        parents.append(p)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_kd_image_binding')
    run.mkdir()
    sources = ['scripts/run_kd_image_binding.py', 'scripts/audit_kd_image_binding.py',
               'scripts/run_kd_normalization_intervention.py', 'scripts/run_kd_readout_replication.py',
               'scripts/support_negative_class_distillation.py', 'scripts/run_atha_specificity.py',
               'scripts/compare_adaptation.py', 'scripts/resolution_information.py', 'scripts/layer_information.py',
               str(CONFIG.relative_to(ROOT)), 'docs/literature/kd_image_binding_20261020.json',
               'docs/literature/kd_image_binding_additional_scope_20261020.json', 'docs/EXPERIMENT_RULES.md']
    for p in sources:
        dst = run / 'source' / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / p, dst)
    for p, value in [('tasks.json', tasks), ('images.json', images), ('row_indexes.json', indexes),
                     ('archived_conditions.json', archive), ('score_inputs.json', score_rows)]:
        write(run / p, value)
    np.savez_compressed(run / 'teacher_targets.npz', **values)
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    m = dict(status='registered', config=cfg, source_hashes={p: sha(ROOT/p) for p in sources},
             parent_hashes={str(p): sha(p) for p in parents},
             artifact_hashes={p: sha(run/p) for p in ['tasks.json', 'images.json', 'row_indexes.json',
                 'archived_conditions.json', 'score_inputs.json', 'teacher_targets.npz']},
             weights=sm['weights'], weights_sha256=sm['weights_sha256'],
             source_provenance=sm['source_provenance'], imported_source_sha256=sm['imported_source_sha256'],
             teacher_model_revision=sm['teacher_model_revision'], teacher_model_manifest_sha256=sm['teacher_model_manifest_sha256'],
             teacher_parameter_hash=sm['teacher_parameter_hash'],
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             python=sys.version, torch=torch.__version__, CUDA_build=torch.version.cuda, numpy=np.__version__,
             CPU_prepare_seconds=time.monotonic()-start, prepare_command=[sys.executable, *sys.argv], stages={}, failures=[],
             prior_GPU_seconds=previous_GPU,
             prior_CPU_measured_seconds=previous.get('prior_CPU_measured_seconds', 0)+previous['CPU_prepare_seconds']+read(previous_run/'teacher_audit.json')['CPU_seconds'],
             failed_CPU_attempt_upper_bound_seconds=previous['failed_CPU_attempt_upper_bound_seconds'])
    write(run / 'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(dict(run=str(run.relative_to(ROOT)), status='registered', CPU_prepare_seconds=m['CPU_prepare_seconds']), flush=True)


def norm(z):
    z = np.asarray(z, float)
    z = z - z.mean(1, keepdims=True)
    den = np.linalg.norm(z, axis=1, keepdims=True)
    assert (den > 1e-12).all()
    return z / den


def pack_attention_tensor(tensor):
    # Only large contiguous FP32 attention tensors. Preserve shape, stride and dtype.
    # Leave parameter/noncontiguous tensors in their original GPU storage/layout.
    if tensor.is_cuda and tensor.dtype == torch.float32 and tensor.is_contiguous() and tensor.numel()*tensor.element_size() >= 32*1024**2:
        host = torch.empty_strided(tensor.size(), tensor.stride(), dtype=tensor.dtype, device='cpu', pin_memory=True)
        host.copy_(tensor)
        return tensor.device, host
    return tensor.detach()


def unpack_attention_tensor(packed):
    if isinstance(packed, tuple):
        device, host = packed
        tensor = host.to(device, non_blocking=True)
        assert tensor.stride() == host.stride()
        return tensor
    return packed


def statistics(episodes, cfg):
    names = list(episodes[0]['correct'])
    arrays = {c: np.array([[e['correct'][c] for e in episodes if e['dataset'] == d]
                          for d in cfg['datasets']], float) * 100 / 75 for c in names}
    n = cfg['statistics']['bootstrap_samples']
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(n, 4, 18))
    def stat(v, level):
        boot = np.stack([v[j][draws[:, j]].mean(1) for j in range(4)])
        tail = (1-level)/2
        return dict(mean_pp=float(v.mean()), interval_level=level,
                    CI_pp=np.quantile(boot.mean(0), [tail, 1-tail]).tolist(),
                    by_dataset_pp={d: float(v[j].mean()) for j, d in enumerate(cfg['datasets'])})
    pairs = cfg['statistics']['primary']
    primary = {a+'__minus__'+b: stat(arrays[a]-arrays[b], cfg['statistics']['interval_level']) for a, b in pairs}
    equivalence = {}
    margin = cfg['statistics']['equivalence_margin_pp']
    for a, b in pairs:
        s = stat(arrays[a]-arrays[b], cfg['statistics']['equivalence_interval_level'])
        s['within_prespecified_margin'] = s['CI_pp'][0] > -margin and s['CI_pp'][1] < margin
        equivalence[a+'__minus__'+b] = s
    return dict(accuracy={c: stat(v, .95) for c, v in arrays.items()}, primary=primary, equivalence=equivalence,
                secondary={c+'__minus__native': stat(arrays[c]-arrays['native'], .95)
                           for c in names if c != 'native'})


def summarize(run):
    start = time.monotonic()
    m = read(run / 'metadata.json')
    cfg = m['config']
    assert m['status'] == 'full_completed' and m['stages']['full']['completed_fits'] == 72
    timer(cfg['budget']['CPU_summary_max_seconds'])
    check(run, m)
    rr = {r['task_id']: r for r in lines(run / 'full_conditions.jsonl')}
    old = read(run / 'score_inputs.json')
    score = ROOT / cfg['score_run']
    records, episodes = [], []
    truth = np.repeat(np.arange(5), 15)
    (run / 'score_outputs').mkdir()
    for t in read(run / 'tasks.json'):
        tid = t['task_id']
        with np.load(run / rr[tid]['output']) as z:
            shuffled = z['logits'][25:].astype(float)
        with np.load(score / old[tid]['path']) as z:
            old_scores = {c: z[c].astype(float) for c in ['joint', 'RAW_full', 'RAW_flat']}
        native = old_scores['joint']
        scores = dict(native=native, RAW_full=old_scores['RAW_full'], RAW_flat=old_scores['RAW_flat'], RAW_rowshuffle=shuffled)
        for c in ['RAW_full', 'RAW_flat', 'RAW_rowshuffle']:
            scores['J_plus_'+c] = (norm(native)+norm(scores[c]))/2
        path = run / 'score_outputs' / (tid+'.npz')
        np.savez_compressed(path, **scores)
        records.append(dict(task_id=tid, path=str(path.relative_to(run)), sha256=sha(path)))
        correct = {c: z.argmax(1) == truth for c, z in scores.items()}
        episodes.append(dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'],
                             correct={c: int(v.sum()) for c, v in correct.items()},
                             rescued={c: int(np.sum(v & ~correct['native'])) for c, v in correct.items()},
                             broken={c: int(np.sum(~v & correct['native'])) for c, v in correct.items()}))
    result = statistics(episodes, cfg)
    assert abs(result['accuracy']['native']['mean_pp'] - 65.87037037037038) < 1e-10
    result.update(status='completed_pending_audit', run=str(run.relative_to(ROOT)), config=cfg, per_episode_results='episodes.json')
    for p, value in [('episodes.json', episodes), ('score_records.json', records), ('summary.json', result)]:
        write(run / p, value)
    m.update(status='completed_pending_audit', CPU_summary_seconds=time.monotonic()-start, summary_command=[sys.executable, *sys.argv])
    write(run / 'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(dict(status=m['status'], CPU_summary_seconds=m['CPU_summary_seconds']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--run', type=Path)
    p.add_argument('--stage', choices=['smoke', 'replay', 'full', 'summary'])
    args = p.parse_args()
    if args.prepare:
        prepare()
    elif args.stage == 'summary':
        summarize(args.run.resolve())
    else:
        # No stage mutation on an insufficient-resource observation.
        m = read(args.run / 'metadata.json')
        assert os.environ['CUDA_VISIBLE_DEVICES'] == str(m['config']['budget']['physical_GPU'])
        free, _ = torch.cuda.mem_get_info()
        if free < m['config']['budget']['minimum_free_GiB'] * 1024**3:
            print(dict(status='not_launched_insufficient_free_memory', free_GiB=free/1024**3), flush=True)
            sys.exit(3)
        assert os.environ['PYTORCH_CUDA_ALLOC_CONF'] == 'expandable_segments:True'
        m['GPU_execution_environment'] = {k: os.environ[k] for k in ['CUDA_VISIBLE_DEVICES', 'PYTORCH_CUDA_ALLOC_CONF', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']}
        write(args.run/'metadata.json', m)
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor, unpack_attention_tensor):
            execute(args.run.resolve(), args.stage)
