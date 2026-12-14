"""Reproduce fixed B/C encoders for a balanced training/reference-role diagnosis."""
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

import independent_reference_readout as parent
import compare_adaptation as base
from run_support_basis_switch import state_hash

ROOT = base.ROOT
CONFIG = ROOT/'experiments/configs/crossed_reference_roles.json'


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
    start = time.monotonic(); cfg = read(CONFIG); parent.runtime.cap(cfg['budget']['CPU_prepare_seconds'])
    ref = ROOT/cfg['reference_feature_run']; old = ROOT/cfg['support_seed_run']
    pm = read(ref/'metadata.json'); assert pm['status'] == 'completed_audited'
    assert read(ref/'independent_audit.json')['status'] == read(old/'independent_audit.json')['status'] == 'passed'
    parent.verify(ref, pm)
    tasks = read(ref/'tasks.json'); images = read(ref/'images.json')
    assert len(tasks) == 8 and sorted({t['dataset'] for t in tasks}) == sorted(cfg['datasets'])
    oldrows = [json.loads(s) for s in (old/'full_conditions.jsonl').read_text().splitlines()]
    records = {t['task_id']: t for t in pm['stages']['full']['outputs']}
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_crossed_reference_roles')
    run.mkdir(); (run/'inputs').mkdir()
    files = ['scripts/crossed_reference_roles.py', str(CONFIG.relative_to(ROOT)), 'scripts/independent_reference_readout.py',
             'scripts/far_background_dependence.py', 'scripts/compare_adaptation.py', 'scripts/run_support_basis_switch.py', 'docs/EXPERIMENT_RULES.md']
    for name in files:
        dest = run/'source'/name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/name, dest)
    parents = [ref/n for n in ['metadata.json', 'tasks.json', 'images.json', 'completion_record.json', 'independent_audit.json']]
    parents += [old/n for n in ['metadata.json', 'tasks.json', 'images.json', 'full_conditions.jsonl', 'independent_audit.json']]
    from data.datamgr import TransformLoader
    from torchvision.transforms import Compose
    transform = TransformLoader(224).get_composed_transform(aug=False)
    geometry, numeric = Compose(transform.transforms[:2]), Compose(transform.transforms[2:])
    input_records = []
    for t in tasks:
        rows = {g: next(r for r in oldrows if r['task_id'] == t['old_task_id'] and r['support_group'] == g and r['training_seed'] == 0) for g in cfg['pools']}
        assert len({r['initial_adapters_sha256'] for r in rows.values()}) == 1
        assert len({r['optimizer_seed'] for r in rows.values()}) == 1
        keys = [f"{t['disk']}:{i}" for g in cfg['pools'] for c in t['reference_supports'][g] for i in c]+t['image_keys'][25:]
        assert len(keys) == len(set(keys)) == 150
        t.update(condition_rows=rows, all_image_keys=keys, reference_output=records[t['task_id']])
        for path, h in [(t['cached']['output'], t['cached']['output_sha256']), (t['cached']['adapters'], t['cached']['adapters_sha256']),
                        (str(ref/records[t['task_id']]['path']), records[t['task_id']]['sha256'])]:
            assert sha(path) == h; parents.append(Path(path))
        for r in rows.values():
            path = old/r['logits']; assert sha(path) == r['logits_sha256']; parents.append(path)
        rgb = []
        for key in keys:
            rec = images[key]; assert sha(rec['path']) == rec['sha256']
            with Image.open(rec['path']) as im:
                original = im.convert('RGB'); value = np.asarray(geometry(original)).copy()
                np.testing.assert_array_equal(numeric(Image.fromarray(value)).numpy(), transform(original).numpy())
            rgb.append(value)
        path = run/'inputs'/(t['task_id']+'.npz'); np.savez_compressed(path, pixels=np.array(rgb))
        input_records.append({'task_id': t['task_id'], 'path': str(path.relative_to(run)), 'sha256': sha(path)})
    write(run/'tasks.json', tasks); write(run/'images.json', images); write(run/'inputs.json', input_records)
    m = {'status': 'prepared_before_new_role_outcomes', 'config': cfg, 'stages': {}, 'failures': [],
         'source_hashes': {p: sha(ROOT/p) for p in files}, 'parent_hashes': {str(p): sha(p) for p in parents},
         'artifacts': {p: sha(run/p) for p in ['tasks.json', 'images.json', 'inputs.json']+[r['path'] for r in input_records]},
         'weights': pm['config']['weights'], 'weights_sha256': pm['config']['weights_sha256'],
         'imported_source_sha256': pm['imported_source_sha256'], 'source_provenance': pm['source_provenance'],
         'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'preprocessing': repr(transform),
         'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         'prepare_command': sys.argv, 'CPU_prepare_seconds': time.monotonic()-start, 'query_label_fitting': False}
    write(run/'metadata.json', m)
    (run/'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT))
    (run/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    m['CPU_prepare_seconds'] = time.monotonic()-start; write(run/'metadata.json', m)
    print(json.dumps({'run': str(run.relative_to(ROOT)), 'status': m['status'], 'tasks': len(tasks), 'CPU_seconds': m['CPU_prepare_seconds']}), flush=True)


def execute(run, stage):
    m = read(run/'metadata.json'); cfg = m['config']; verify(run, m)
    assert stage not in m['stages']
    if stage == 'full': assert m['stages']['smoke']['status'] == 'completed'
    spent = sum(r['seconds'] for r in m['stages'].values())
    remaining = cfg['budget']['GPU_total_wall_seconds_including_smoke_and_failures']-spent
    assert remaining > 0; parent.runtime.cap(remaining); start = time.monotonic()
    record = {'status': 'running', 'seconds': 0., 'command': sys.argv, 'outputs': [], 'new_neural_fits_started': 0}
    m['stages'][stage] = record
    def save(): record['seconds'] = time.monotonic()-start; write(run/'metadata.json', m)
    save()
    try:
        torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert os.environ['CUDA_VISIBLE_DEVICES'] == cfg['GPU'].split()[0]
        free, total = torch.cuda.mem_get_info(); assert free/1024**3 >= cfg['budget']['minimum_free_GiB_after_context']
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/total)
        torch.cuda.reset_peak_memory_stats()
        record.update(GPU=torch.cuda.get_device_name(), CUDA_build=torch.version.cuda,
                      CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'], initial_free_GiB=free/1024**3)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state = torch.jit.load(str(ROOT/m['weights']), map_location='cpu').state_dict()
        inputs = {r['task_id']: r for r in read(run/'inputs.json')}
        tasks = read(run/'tasks.json')
        reuse = m['stages'].get('smoke', {}).get('outputs', []) if stage == 'full' else []
        done = {(r['task_id'], r['training_pool']) for r in reuse}
        if stage == 'smoke': tasks = tasks[:1]
        old = ROOT/cfg['support_seed_run']
        for task in tasks:
            with np.load(run/inputs[task['task_id']]['path'], allow_pickle=False) as f:
                images = parent.runtime.tensors(f['pixels'])
            pools = ['B'] if stage == 'smoke' else ['B', 'C']
            for pool in pools:
                if (task['task_id'], pool) in done: continue
                began = time.monotonic(); expected = task['condition_rows'][pool]
                record['new_neural_fits_started'] += 1; save()
                assert sum(r['new_neural_fits_started'] for r in m['stages'].values()) <= cfg['budget']['new_neural_fits_maximum']
                with (run/(stage+'_'+task['task_id']+'_'+pool+'_model.log')).open('x') as f, contextlib.redirect_stdout(f):
                    model, params, initial, archive = parent.runtime.new_model(task, state)
                names = list(archive['initial'])
                assert state_hash(initial, names) == expected['initial_adapters_sha256']
                # Source fitting performed an initial eval before resetting optimizer RNG.
                initial_logits = base.predict(model, params, images, 15).numpy()
                with np.load(old/expected['logits'], allow_pickle=False) as f:
                    original_initial, original_trained = f['initial'].copy(), f['adapted'].copy()
                np.testing.assert_array_equal(initial_logits, original_initial)
                offset = cfg['pools'].index(pool)*25
                labels = torch.arange(5, device='cuda').repeat_interleave(5)
                info = base.train_support(model, params, images[offset:offset+25], labels, 'joint', 100, expected['optimizer_seed'])
                trained = base.snapshot(model); actual_hash = state_hash(trained, names)
                assert actual_hash == expected['trained_adapters_sha256'], (task['task_id'], pool, actual_hash, expected['trained_adapters_sha256'])
                for name in initial:
                    if base.adaptation_group(name) is None: torch.testing.assert_close(initial[name], trained[name], rtol=0, atol=0)
                native15 = base.predict(model, params, images, 15).numpy()
                np.testing.assert_array_equal(native15, original_trained)
                logits, feat = parent.capture(model, params, images, cfg['budget']['batch_size'])
                cp = run/'states'/(task['task_id']+'_'+pool+'.pt'); cp.parent.mkdir(exist_ok=True)
                torch.save({'trained': {n: trained[n] for n in names}}, cp)
                path = run/'features'/(task['task_id']+'_'+pool+'.npz'); path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path, F=feat, native10=logits, native15=native15)
                base.restore(model, initial)
                for name, val in model.state_dict().items(): torch.testing.assert_close(val.cpu(), initial[name], rtol=0, atol=0)
                r = {'task_id': task['task_id'], 'training_pool': pool, 'initialization_seed': expected['initialization_seed'],
                     'optimizer_seed': expected['optimizer_seed'], 'initial_parameter_hash': expected['initial_adapters_sha256'],
                     'trained_parameter_hash': actual_hash, 'expected_trained_parameter_hash': expected['trained_adapters_sha256'],
                     'initial_native_parity_max_error': 0., 'trained_native_parity_max_error': 0., 'initial_restore_bitexact': True,
                     'path': str(path.relative_to(run)), 'sha256': sha(path), 'state_path': str(cp.relative_to(run)), 'state_sha256': sha(cp),
                     'training': info, 'seconds': time.monotonic()-began, 'query_labels_passed_to_model': False,
                     'native10_vs15_argmax_disagreements': int(np.sum(logits.argmax(1) != native15.argmax(1)))}
                record['outputs'].append(r); save()
                print(json.dumps({'completed': len(reuse)+len(record['outputs']), 'task_id': task['task_id'], 'pool': pool,
                                  'parameter_hash_matches_archive': True, 'seconds': r['seconds']}), flush=True)
                del model, initial, archive, trained; torch.cuda.empty_cache()
            del images; torch.cuda.empty_cache()
        torch.cuda.synchronize()
        record.update(status='completed', peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,
                      peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3)
        assert record['peak_reserved_GiB'] <= cfg['budget']['GPU_memory_GiB']
        assert stage != 'full' or len(reuse)+len(record['outputs']) == 16
        m['status'] = 'smoke_passed' if stage == 'smoke' else 'all16_role_fits_reproduced_pending_analysis'; save()
        print(json.dumps({'stage': stage, 'status': m['status'], 'seconds': record['seconds'],
                          'new_fits_this_stage': record['new_neural_fits_started'], 'peak_reserved_GiB': record['peak_reserved_GiB']}), flush=True)
    except BaseException as e:
        record['status'] = 'failed'; m['status'] = 'technical_failure'
        m['failures'].append({'stage': stage, 'type': type(e).__name__, 'message': str(e)}); save(); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'smoke', 'full']); p.add_argument('--run', type=Path)
    args = p.parse_args()
    if args.stage == 'prepare': prepare()
    else: execute(args.run.resolve(), args.stage)
