"""Replay archived fold encoders; change only fixed support-reference pairing."""
import argparse
import contextlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

import independent_reference_readout as prior
import compare_adaptation as base
from run_support_basis_switch import state_hash

ROOT = base.ROOT
CONFIG = ROOT/'experiments/configs/within5shot_reference_pairing.json'


def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n')
def sha(p): return base.sha256(p)


def verify(run, m):
    for p, h in m['source_hashes'].items(): assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items(): assert sha(p) == h
    for p, h in m['artifacts'].items(): assert sha(run/p) == h
    for p, h in m['imported_source_sha256'].items(): assert sha(ROOT/'clip_baseline'/p) == h
    assert sha(ROOT/m['weights']) == m['weights_sha256']


def prepare():
    start = time.monotonic(); cfg = read(CONFIG); prior.runtime.cap(cfg['budget']['CPU_prepare_seconds'])
    source, native, full = [ROOT/cfg[k] for k in ['fold_source', 'native_query_source', 'full5shot_source']]
    sm = read(source/'metadata.json'); assert read(source/'audit.json')['status'] == 'passed'
    assert sha(source/'tasks.json') == sm['tasks_sha256'] and sha(source/'images.json') == sm['images_sha256']
    assert read(full/'independent_audit.json')['status'] == 'passed'
    tasks, images = read(source/'tasks.json'), read(source/'images.json')
    assert len(tasks) == 8 and sorted({t['dataset'] for t in tasks}) == sorted(cfg['datasets'])
    folds = [json.loads(s) for s in (source/'full_conditions.jsonl').read_text().splitlines()]
    native_rows = {(r['task_id'], r['fold']): r for r in map(json.loads, (native/'full_models.jsonl').read_text().splitlines())}
    full_rows = [json.loads(s) for s in (full/'full_conditions.jsonl').read_text().splitlines()]
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_within5shot_reference_pairing')
    run.mkdir(); (run/'inputs').mkdir()
    files = ['scripts/within5shot_reference_pairing.py', str(CONFIG.relative_to(ROOT)),
             'scripts/independent_reference_readout.py', 'scripts/far_background_dependence.py',
             'scripts/compare_adaptation.py', 'scripts/run_support_basis_switch.py', 'docs/EXPERIMENT_RULES.md']
    for name in files:
        dest = run/'source'/name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/name, dest)
    parents = [source/n for n in ['metadata.json', 'audit.json', 'tasks.json', 'images.json', 'full_conditions.jsonl']]
    parents += [native/n for n in ['metadata.json', 'tasks.json', 'full_models.jsonl']]
    parents += [full/n for n in ['metadata.json', 'tasks.json', 'images.json', 'full_conditions.jsonl', 'independent_audit.json']]
    from data.datamgr import TransformLoader
    from torchvision.transforms import Compose
    transform = TransformLoader(224).get_composed_transform(aug=False)
    geometry, numeric = Compose(transform.transforms[:2]), Compose(transform.transforms[2:])
    input_records = []
    ntasks = {t['task_id']: t for t in read(native/'tasks.json')}
    ftasks = {(t['dataset'], t['episode_id']): t for t in read(full/'tasks.json')}
    for task in tasks:
        assert task['image_keys'] == ntasks[task['task_id']]['image_keys']
        ft = ftasks[task['dataset'], task['episode_id']]
        assert task['assignments']['class_ids'] == ft['class_ids']
        assert task['assignments']['support'] == ft['supports']['A'] and task['assignments']['query'] == ft['query']
        rows = sorted([r for r in folds if r['task_id'] == task['task_id']], key=lambda r: r['fold'])
        assert [r['fold'] for r in rows] == cfg['folds']
        task['fold_rows'] = []
        for r in rows:
            k = r['fold']; assert r['steps'] == 100 and r['actual_training_per_class'] == 4
            assert r['options']['n_shot'] == 5 and r['logit_scale'] == 4 and not r['options']['use_sdr']
            assert r['held_support_indices'] == [c*5+k for c in range(5)]
            assert set(r['training_support_indices']) == set(range(25))-set(r['held_support_indices'])
            rr = dict(r)
            for name in ['output', 'adapters']:
                path = source/r[name]; assert sha(path) == r[name+'_sha256']; parents.append(path); rr[name] = str(path)
            nr = native_rows.get((task['task_id'], k))
            if nr is not None:
                path = native/nr['output']; assert sha(path) == nr['output_sha256']; parents.append(path)
                rr['native_query_record'] = {**nr, 'output': str(path)}
            task['fold_rows'].append(rr)
        original, = [r for r in full_rows if r['task_id'] == ft['task_id'] and r['support_group'] == 'A' and r['training_seed'] == 0]
        fp = full/original['logits']; assert sha(fp) == original['logits_sha256']; parents.append(fp)
        task['full5shot_native_record'] = {**original, 'logits': str(fp)}
        assert sha(task['source_output']) == task['source_output_sha256']; parents.append(Path(task['source_output']))
        rgb = []
        assert len(task['image_keys']) == len(set(task['image_keys'])) == 100
        for key in task['image_keys']:
            rec = images[key]; assert sha(rec['path']) == rec['sha256']
            with Image.open(rec['path']) as im:
                original_image = im.convert('RGB'); pix = np.asarray(geometry(original_image)).copy()
                np.testing.assert_array_equal(numeric(Image.fromarray(pix)).numpy(), transform(original_image).numpy())
            rgb.append(pix)
        path = run/'inputs'/(task['task_id']+'.npz'); np.savez_compressed(path, pixels=np.array(rgb))
        input_records.append({'task_id': task['task_id'], 'path': str(path.relative_to(run)), 'sha256': sha(path)})
    write(run/'tasks.json', tasks); write(run/'images.json', images); write(run/'inputs.json', input_records)
    m = {'status': 'prepared_before_new_pairing_outcomes', 'config': cfg, 'stages': {}, 'failures': [],
         'source_hashes': {p: sha(ROOT/p) for p in files}, 'parent_hashes': {str(p): sha(p) for p in parents},
         'artifacts': {p: sha(run/p) for p in ['tasks.json', 'images.json', 'inputs.json']+[r['path'] for r in input_records]},
         'weights': sm['config']['weights'], 'weights_sha256': sm['config']['weights_sha256'],
         'imported_source_sha256': sm['imported_source_sha256'], 'source_provenance': sm['prior_dataset_sources'],
         'preprocessing': repr(transform), 'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
         'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         'prepare_command': sys.argv, 'CPU_prepare_seconds': time.monotonic()-start, 'new_neural_fits': 0}
    write(run/'metadata.json', m)
    (run/'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT))
    (run/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    m['CPU_prepare_seconds'] = time.monotonic()-start; write(run/'metadata.json', m)
    print(json.dumps({'run': str(run.relative_to(ROOT)), 'status': m['status'], 'tasks': len(tasks), 'CPU_seconds': m['CPU_prepare_seconds']}), flush=True)


def execute(run, stage):
    m = read(run/'metadata.json'); cfg = m['config']; verify(run, m)
    assert stage not in m['stages']
    if stage == 'full': assert m['stages']['smoke']['status'] == 'completed'
    remaining = cfg['budget']['GPU_total_seconds_including_smoke_and_failures']-sum(r['seconds'] for r in m['stages'].values())
    assert remaining > 0; prior.runtime.cap(remaining); start = time.monotonic()
    record = {'status': 'running', 'seconds': 0., 'command': sys.argv, 'outputs': []}; m['stages'][stage] = record
    def save(): record['seconds'] = time.monotonic()-start; write(run/'metadata.json', m)
    save()
    try:
        torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert os.environ['CUDA_VISIBLE_DEVICES'] == cfg['GPU'].split(',')[0]
        free, total = torch.cuda.mem_get_info(); assert free/1024**3 >= cfg['budget']['minimum_free_GiB_after_context']
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/total)
        torch.cuda.reset_peak_memory_stats()
        record.update(GPU=torch.cuda.get_device_name(), CUDA_build=torch.version.cuda,
                      CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'], initial_free_GiB=free/1024**3)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state = torch.jit.load(str(ROOT/m['weights']), map_location='cpu').state_dict()
        inputs = {r['task_id']: r for r in read(run/'inputs.json')}
        tasks = read(run/'tasks.json')
        if stage == 'smoke': tasks = tasks[:1]
        for task in tasks:
            with np.load(run/inputs[task['task_id']]['path'], allow_pickle=False) as f: x = prior.runtime.tensors(f['pixels'])
            folds = task['fold_rows'][:1] if stage == 'smoke' else task['fold_rows']
            for row in folds:
                begin = time.monotonic(); t = {**task, 'cached': row}
                with (run/(stage+'_'+task['task_id']+'_fold'+str(row['fold'])+'_model.log')).open('x') as f, contextlib.redirect_stdout(f):
                    model, params, initial, archive = prior.runtime.new_model(t, state)
                for key, hkey in [('initial', 'initial_adapters_sha256'), ('trained', 'trained_adapters_sha256')]:
                    assert state_hash(archive[key], list(archive[key])) == row[hkey]
                base.restore(model, {**initial, **archive['trained']}); model.requires_grad_(False)
                support_F = np.empty((25, 512), np.float32); support_native = np.empty((25, 5), np.float32)
                for l in range(5):
                    ids = [c*5+l for c in range(5)]
                    logits, z = prior.capture(model, params, x[ids], 5)
                    support_F[ids] = z; support_native[ids] = logits
                with np.load(row['output'], allow_pickle=False) as f: expected = f['J4_held_scores']
                np.testing.assert_array_equal(support_native[row['held_support_indices']], expected)
                if stage == 'full':
                    query_native, query_F = prior.capture(model, params, x[25:], 15)
                    if 'native_query_record' in row:
                        with np.load(row['native_query_record']['output'], allow_pickle=False) as f:
                            np.testing.assert_array_equal(query_native, f['query_logits'])
                else: query_native, query_F = np.empty((0, 5), np.float32), np.empty((0, 512), np.float32)
                path = run/(stage+'_outputs')/(task['task_id']+'_fold'+str(row['fold'])+'.npz'); path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path, support_F=support_F, query_F=query_F, support_native=support_native, query_native=query_native)
                base.restore(model, initial)
                for name, value in model.state_dict().items(): torch.testing.assert_close(value.cpu(), initial[name], atol=0, rtol=0)
                r = {'task_id': task['task_id'], 'fold': row['fold'], 'path': str(path.relative_to(run)), 'sha256': sha(path),
                     'initial_parameter_hash': row['initial_adapters_sha256'], 'trained_parameter_hash': row['trained_adapters_sha256'],
                     'archived_held5_logit_error': 0., 'archived_query_logits_replayed': 'native_query_record' in row and stage == 'full',
                     'initial_restore_bitexact': True, 'query_labels_passed_to_model': False, 'new_neural_fits': 0,
                     'seconds': time.monotonic()-begin}
                record['outputs'].append(r); save()
                del model, initial, archive; torch.cuda.empty_cache()
            del x; torch.cuda.empty_cache()
            print(json.dumps({'stage': stage, 'task_id': task['task_id'], 'completed_models': len(record['outputs'])}), flush=True)
        torch.cuda.synchronize()
        record.update(status='completed', peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,
                      peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3)
        assert record['peak_reserved_GiB'] <= cfg['budget']['GPU_memory_GiB']
        assert stage != 'full' or len(record['outputs']) == 40
        m['status'] = 'smoke_passed' if stage == 'smoke' else 'all40_fold_features_extracted_pending_analysis'; save()
        print(json.dumps({'stage': stage, 'status': m['status'], 'seconds': record['seconds'],
                          'models': len(record['outputs']), 'peak_reserved_GiB': record['peak_reserved_GiB']}), flush=True)
    except BaseException as e:
        record['status'] = 'failed'; m['status'] = 'technical_failure'
        m['failures'].append({'stage': stage, 'type': type(e).__name__, 'message': str(e)}); save(); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'smoke', 'full']); p.add_argument('--run', type=Path)
    args = p.parse_args()
    if args.stage == 'prepare': prepare()
    else: execute(args.run.resolve(), args.stage)
