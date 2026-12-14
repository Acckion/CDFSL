"""Complete one missing cell of the fixed binding-by-tail factorial."""
import argparse
from datetime import datetime, timezone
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
from run_kd_image_binding import norm, pack_attention_tensor, unpack_attention_tensor

CONFIG = ROOT/'experiments/configs/kd_binding_factorial.json'


def lines(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def prepare():
    start = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_max_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    binding, raw, source = [ROOT/cfg[k] for k in ['binding_run', 'raw_run', 'source_run']]
    bm = read(binding/'metadata.json')
    for p in [binding, raw, source]:
        m = read(p/'metadata.json')
        assert m['status'] == 'completed_audited' and read(p/'audit.json')['status'] == 'passed'
        assert sha(p/'audit.json') == m['audit_sha256']
    tasks, images = read(binding/'tasks.json'), read(binding/'images.json')
    assert tasks == read(raw/'tasks.json') == read(source/'tasks.json')
    assert len(tasks) == 72
    assert all(sum(t['dataset'] == d for t in tasks) == 18 for d in cfg['datasets'])
    for row in images.values():
        assert sha(row['path']) == row['sha256']
        with Image.open(row['path']) as im:
            im.verify()
        with Image.open(row['path']) as im:
            im.convert('RGB').load()
    parents = [p/f for p in [binding, raw, source] for f in ['metadata.json', 'audit.json', 'summary.json', 'tasks.json']]
    parents += [binding/f for f in ['images.json', 'row_indexes.json', 'teacher_targets.npz', 'archived_conditions.json', 'score_records.json']]
    parents.append(raw/'teacher_targets.npz')
    bt, rt = np.load(binding/'teacher_targets.npz'), np.load(raw/'teacher_targets.npz')
    indexes, archive = read(binding/'row_indexes.json'), read(binding/'archived_conditions.json')
    scores = {r['task_id']: r for r in read(binding/'score_records.json')}
    targets = {}
    for t in tasks:
        tid = t['task_id']
        assert t['episode_id'] in range(2, 20) and len(set(t['image_keys'])) == 100
        index = np.array(indexes[tid])
        assert np.array_equal(index//5, np.arange(25)//5)
        targets[tid+'__RAW_full'] = bt[tid+'__RAW_full'].copy()
        targets[tid+'__RAW_rowshuffle'] = bt[tid+'__RAW_rowshuffle'].copy()
        targets[tid+'__RAW_flat'] = rt[tid+'__RAW_flat'].copy()
        targets[tid+'__RAW_flat_rowshuffle'] = rt[tid+'__RAW_flat'][index].copy()
        targets[tid+'__NORM_full'] = bt[tid+'__NORM_full'].copy()
        np.testing.assert_array_equal(bt[tid+'__RAW_full'], rt[tid+'__RAW_full'])
        for k in ['output', 'adapters']:
            p = source/archive[tid+'__NORM_full'][k]
            assert sha(p) == archive[tid+'__NORM_full'][k+'_sha256']
            parents.append(p)
            p = Path(t['cached'][k])
            assert sha(p) == t['cached'][k+'_sha256']
            parents.append(p)
        p = binding/scores[tid]['path']
        assert sha(p) == scores[tid]['sha256']
        parents.append(p)
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_kd_binding_factorial')
    run.mkdir()
    sources = ['scripts/run_kd_binding_factorial.py', 'scripts/audit_kd_binding_factorial.py',
               'scripts/run_kd_image_binding.py', 'scripts/audit_kd_image_binding.py',
               'scripts/run_kd_normalization_intervention.py', 'scripts/run_kd_readout_replication.py',
               'scripts/support_negative_class_distillation.py', 'scripts/run_atha_specificity.py',
               'scripts/compare_adaptation.py', 'scripts/resolution_information.py', 'scripts/layer_information.py',
               str(CONFIG.relative_to(ROOT)), 'docs/literature/kd_binding_factorial_20261020.json', 'docs/EXPERIMENT_RULES.md']
    for p in sources:
        dst = run/'source'/p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/p, dst)
    for p, value in [('tasks.json', tasks), ('images.json', images), ('row_indexes.json', indexes),
                     ('archived_conditions.json', archive), ('score_inputs.json', scores)]:
        write(run/p, value)
    np.savez_compressed(run/'teacher_targets.npz', **targets)
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    m = dict(status='registered', config=cfg, source_hashes={p: sha(ROOT/p) for p in sources},
             parent_hashes={str(p): sha(p) for p in parents},
             artifact_hashes={p: sha(run/p) for p in ['tasks.json', 'images.json', 'row_indexes.json', 'archived_conditions.json', 'score_inputs.json', 'teacher_targets.npz']},
             weights=bm['weights'], weights_sha256=bm['weights_sha256'],
             source_provenance=bm['source_provenance'], imported_source_sha256=bm['imported_source_sha256'],
             teacher_model_revision=bm['teacher_model_revision'], teacher_model_manifest_sha256=bm['teacher_model_manifest_sha256'],
             teacher_parameter_hash=bm['teacher_parameter_hash'],
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             python=sys.version, torch=torch.__version__, CUDA_build=torch.version.cuda, numpy=np.__version__,
             CPU_prepare_seconds=time.monotonic()-start, prepare_command=[sys.executable, *sys.argv], stages={}, failures=[])
    write(run/'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(dict(run=str(run.relative_to(ROOT)), status='registered', CPU_prepare_seconds=m['CPU_prepare_seconds']), flush=True)


def statistics(episodes, cfg):
    names = list(episodes[0]['correct'])
    arrays = {c: np.array([[e['correct'][c] for e in episodes if e['dataset'] == d] for d in cfg['datasets']], float)*100/75 for c in names}
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(cfg['statistics']['bootstrap_samples'], 4, 18))
    def stat(v, level):
        boot = np.stack([v[j][draws[:, j]].mean(1) for j in range(4)])
        alpha = (1-level)/2
        return dict(mean_pp=float(v.mean()), interval_level=level,
                    CI_pp=np.quantile(boot.mean(0), [alpha, 1-alpha]).tolist(),
                    by_dataset_pp={d: float(v[j].mean()) for j, d in enumerate(cfg['datasets'])})
    def contrast(terms):
        return sum(coef*arrays[c] for c, coef in terms.items())
    primary = {k: stat(contrast(t), cfg['statistics']['interval_level']) for k, t in cfg['statistics']['primary'].items()}
    equivalence = {}
    margin = cfg['statistics']['equivalence_margin_pp']
    for k, terms in cfg['statistics']['primary'].items():
        ref = stat(contrast(terms), cfg['statistics']['equivalence_interval_level'])
        ref['within_prespecified_margin'] = ref['CI_pp'][0] > -margin and ref['CI_pp'][1] < margin
        equivalence[k] = ref
    return dict(accuracy={c: stat(v, .95) for c, v in arrays.items()}, primary=primary, equivalence=equivalence,
                secondary={k: stat(contrast(t), .95) for k, t in cfg['statistics']['secondary'].items()},
                versus_native={c: stat(v-arrays['native'], .95) for c, v in arrays.items() if c != 'native'})


def summarize(run):
    start = time.monotonic()
    m = read(run/'metadata.json')
    cfg = m['config']
    assert m['status'] == 'full_completed' and m['stages']['full']['completed_fits'] == 72
    timer(cfg['budget']['CPU_summary_max_seconds'])
    check(run, m)
    fits = {r['task_id']: r for r in lines(run/'full_conditions.jsonl')}
    old = read(run/'score_inputs.json')
    binding = ROOT/cfg['binding_run']
    (run/'score_outputs').mkdir()
    outputs, episodes = [], []
    truth = np.repeat(np.arange(5), 15)
    for t in read(run/'tasks.json'):
        tid = t['task_id']
        with np.load(binding/old[tid]['path']) as z:
            scores = {k: z[k].astype(float) for k in z.files}
        with np.load(run/fits[tid]['output']) as z:
            scores['RAW_flat_rowshuffle'] = z['logits'][25:].astype(float)
        scores['J_plus_RAW_flat_rowshuffle'] = (norm(scores['native'])+norm(scores['RAW_flat_rowshuffle']))/2
        path = run/'score_outputs'/(tid+'.npz')
        np.savez_compressed(path, **scores)
        outputs.append(dict(task_id=tid, path=str(path.relative_to(run)), sha256=sha(path)))
        cc = {k: z.argmax(1) == truth for k, z in scores.items()}
        episodes.append(dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'],
            correct={k: int(v.sum()) for k, v in cc.items()},
            rescued={k: int(np.sum(v & ~cc['native'])) for k, v in cc.items()},
            broken={k: int(np.sum(~v & cc['native'])) for k, v in cc.items()}))
    s = statistics(episodes, cfg)
    for c, expected in [('native', 65.87037037037038), ('RAW_full', 65.27777777777777), ('RAW_flat', 65.40740740740742), ('RAW_rowshuffle', 64.87037037037038)]:
        assert abs(s['accuracy'][c]['mean_pp']-expected) < 1e-10
    s.update(status='completed_pending_audit', run=str(run.relative_to(ROOT)), config=cfg, per_episode_results='episodes.json')
    for p, value in [('score_records.json', outputs), ('episodes.json', episodes), ('summary.json', s)]:
        write(run/p, value)
    m.update(status='completed_pending_audit', CPU_summary_seconds=time.monotonic()-start, summary_command=[sys.executable, *sys.argv])
    write(run/'metadata.json', m)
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
        m = read(args.run/'metadata.json')
        assert os.environ['CUDA_VISIBLE_DEVICES'] == str(m['config']['budget']['physical_GPU'])
        assert os.environ['PYTORCH_CUDA_ALLOC_CONF'] == m['config']['budget']['CUDA_allocator']
        free, _ = torch.cuda.mem_get_info()
        if free < m['config']['budget']['minimum_free_GiB']*1024**3:
            print(dict(status='not_launched_insufficient_free_memory', free_GiB=free/1024**3), flush=True)
            sys.exit(3)
        m['GPU_execution_environment'] = {k: os.environ[k] for k in ['CUDA_VISIBLE_DEVICES', 'PYTORCH_CUDA_ALLOC_CONF', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']}
        write(args.run/'metadata.json', m)
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor, unpack_attention_tensor):
            execute(args.run.resolve(), args.stage)
