"""Fixed native encoders, independent reference pools; extra-label diagnosis only."""
import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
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
import torch.nn.functional as F

import far_background_dependence as runtime
import compare_adaptation as base
from run_support_basis_switch import state_hash

ROOT = base.ROOT
CONFIG = ROOT/'experiments/configs/independent_reference_readout.json'


def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n')
def sha(p): return base.sha256(p)


def verify(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items(): assert sha(p) == h
    for p, h in m['artifacts'].items(): assert sha(run/p) == h
    for p, h in m['imported_source_sha256'].items(): assert sha(ROOT/'clip_baseline'/p) == h
    assert sha(ROOT/m['config']['weights']) == m['config']['weights_sha256']


def prepare():
    started = time.monotonic(); cfg = read(CONFIG); runtime.cap(cfg['budget']['prepare_wall_seconds'])
    source, old = ROOT/cfg['source_run'], ROOT/cfg['support_seed_run']
    assert read(source/'audit.json')['status'] == read(old/'independent_audit.json')['status'] == 'passed'
    sm = read(source/'metadata.json'); om = read(old/'metadata.json')
    assert sha(source/'tasks.json') == sm['tasks_sha256']
    assert sha(source/'images.json') == sm['images_sha256']
    assert sha(old/'tasks.json') == om['tasks_sha256']
    assert sha(old/'images.json') == om['image_records_sha256']
    tasks = [t for t in read(source/'tasks.json') if t['episode_id'] in cfg['episode_ids']]
    ot = {(t['dataset'], t['episode_id']): t for t in read(old/'tasks.json')}
    rows = {r['task_id']: r for r in map(json.loads, (source/'full_conditions.jsonl').read_text().splitlines())}
    orows = {(r['task_id'], r['support_group'], r['training_seed']): r
             for r in map(json.loads, (old/'full_conditions.jsonl').read_text().splitlines())}
    assert len(tasks) == 8
    from data.datamgr import TransformLoader
    from torchvision.transforms import Compose
    transform = TransformLoader(224).get_composed_transform(aug=False)
    geometry, numeric = Compose(transform.transforms[:2]), Compose(transform.transforms[2:])
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_independent_reference_readout')
    run.mkdir(); (run/'inputs').mkdir()
    files = ['scripts/independent_reference_readout.py', str(CONFIG.relative_to(ROOT)), 'scripts/far_background_dependence.py',
             'scripts/compare_adaptation.py', 'scripts/run_support_basis_switch.py', 'docs/EXPERIMENT_RULES.md']
    for p in files:
        dest = run/'source'/p; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/p, dest)
    parents = [source/n for n in ['metadata.json', 'audit.json', 'tasks.json', 'images.json', 'full_conditions.jsonl']]
    parents += [old/n for n in ['metadata.json', 'independent_audit.json', 'completion_record.json', 'tasks.json', 'images.json', 'full_conditions.jsonl']]
    parents += [ROOT/cfg['cohort_run']/n for n in ['per_query.jsonl', 'completion_record.json', 'independent_audit.json']]
    images, prior_images = read(old/'images.json'), read(source/'images.json')
    sentinel = list(range(10))+list(range(20, 30))
    records = []
    for t in tasks:
        a = ot[t['dataset'], t['episode_id']]; r = rows[t['task_id']]
        assert t['assignments']['class_ids'] == a['class_ids'] and t['assignments']['support'] == a['supports']['A']
        assert t['assignments']['query'] == a['query']
        rr = orows[a['task_id'], 'A', 0]
        assert rr['initial_adapters_sha256'] == r['initial_adapters_sha256']
        assert rr['trained_adapters_sha256'] == r['trained_adapters_sha256']
        t.update(cached=r, old_task_id=a['task_id'], reference_supports=a['supports'], old_condition=rr,
                 sentinel_positions=sentinel)
        for name in ['output', 'adapters']:
            assert sha(r[name]) == r[name+'_sha256']; parents.append(Path(r[name]))
        op = old/rr['logits']; assert sha(op) == rr['logits_sha256']; parents.append(op)
        missing = [f"{t['disk']}:{i}" for g in ['B', 'C'] for c in a['supports'][g] for i in c]
        keys = missing+[t['image_keys'][i] for i in sentinel]
        assert len(keys) == len(set(keys)) == 70
        for key in t['image_keys']:
            assert prior_images[key]['sha256'] == images[key]['sha256']
        pixels = []
        for key in keys:
            rec = images[key]; assert sha(rec['path']) == rec['sha256']
            with Image.open(rec['path']) as im:
                original = im.convert('RGB'); rgb = np.asarray(geometry(original)).copy()
                np.testing.assert_array_equal(numeric(Image.fromarray(rgb)).numpy(), transform(original).numpy())
            pixels.append(rgb)
        path = run/'inputs'/(t['task_id']+'.npz'); np.savez_compressed(path, pixels=np.array(pixels))
        records.append({'task_id': t['task_id'], 'path': str(path.relative_to(run)), 'sha256': sha(path),
                        'keys': keys, 'raw_hashes': [images[k]['sha256'] for k in keys]})
    write(run/'tasks.json', tasks); write(run/'images.json', images); write(run/'inputs.json', records)
    m = {'status': 'prepared_before_new_reference_predictions', 'config': cfg,
         'source_hashes': {p: sha(ROOT/p) for p in files}, 'parent_hashes': {str(p): sha(p) for p in parents},
         'artifacts': {p: sha(run/p) for p in ['tasks.json', 'images.json', 'inputs.json']+[r['path'] for r in records]},
         'imported_source_sha256': sm['imported_source_sha256'], 'source_provenance': sm['sources'],
         'preprocessing': repr(transform), 'stages': {}, 'failures': [],
         'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
         'prepare_command': sys.argv, 'CPU_prepare_wall_seconds': time.monotonic()-started,
         'new_neural_fits': 0, 'query_labels_passed_to_model': False}
    write(run/'metadata.json', m)
    (run/'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT))
    (run/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    m['CPU_prepare_wall_seconds'] = time.monotonic()-started; write(run/'metadata.json', m)
    print(json.dumps({'run': str(run.relative_to(ROOT)), 'status': m['status'], 'CPU_seconds': m['CPU_prepare_wall_seconds'],
                      'tasks': len(tasks), 'images_preprocessed': sum(len(r['keys']) for r in records)}), flush=True)


def capture(model, params, x, batch):
    values = []
    def hook(_m, _a, out): values.append(F.normalize(out.detach().float(), dim=-1).cpu())
    handle = model.image_encoder.register_forward_hook(hook)
    try: logits = base.predict(model, params, x, batch).numpy()
    finally: handle.remove()
    z = torch.cat(values).numpy()
    assert z.shape == (len(x), 512) and np.isfinite(z).all()
    return logits, z


def execute(run, stage):
    m = read(run/'metadata.json'); cfg = m['config']; verify(run, m)
    assert stage not in m['stages']
    if stage == 'full': assert m['stages']['smoke']['status'] == 'completed'
    spent = sum(s['seconds'] for s in m['stages'].values())
    remaining = cfg['budget']['GPU_total_wall_seconds_including_smoke']-spent
    assert remaining > 0; runtime.cap(remaining); start = time.monotonic()
    row = {'status': 'running', 'seconds': 0., 'command': sys.argv}; m['stages'][stage] = row
    def save(): row['seconds'] = time.monotonic()-start; write(run/'metadata.json', m)
    save()
    try:
        torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert os.environ['CUDA_VISIBLE_DEVICES'] == cfg['GPU'].split(',')[0]
        free, total = torch.cuda.mem_get_info()
        assert free/1024**3 >= cfg['budget']['minimum_free_GiB_after_context']
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/total)
        torch.cuda.reset_peak_memory_stats()
        row.update(GPU=torch.cuda.get_device_name(), CUDA_build=torch.version.cuda,
                   CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'], GPU_free_GiB=free/1024**3)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state = torch.jit.load(str(ROOT/cfg['weights']), map_location='cpu').state_dict()
        inputs = {r['task_id']: r for r in read(run/'inputs.json')}
        tasks = read(run/'tasks.json'); results = []
        if stage == 'smoke': tasks = tasks[:1]
        for task in tasks:
            with (run/(stage+'_'+task['task_id']+'_model.log')).open('x') as f, contextlib.redirect_stdout(f):
                model, params, initial, archived = runtime.new_model(task, state)
            for arm, key in [('initial', 'initial_adapters_sha256'), ('trained', 'trained_adapters_sha256')]:
                assert state_hash(archived[arm], list(archived[arm])) == task['cached'][key]
            with np.load(run/inputs[task['task_id']]['path'], allow_pickle=False) as f:
                x = runtime.tensors(f['pixels'])
            output, parity = {}, {}
            with np.load(task['cached']['output'], allow_pickle=False) as f:
                expected = {a: (f[lk][task['sentinel_positions']], f[fk][task['sentinel_positions']])
                            for a, lk, fk in [('initial', 'initial_logits', 'frozen_F'), ('trained', 'native_logits', 'adapted_F')]}
            for arm in ['initial', 'trained']:
                base.restore(model, {**initial, **archived[arm]})
                logits, z = capture(model, params, x, cfg['budget']['batch_size'])
                error_logits = float(np.max(abs(logits[50:]-expected[arm][0])))
                error_features = float(np.max(abs(z[50:]-expected[arm][1])))
                assert error_logits == error_features == 0., (task['task_id'], arm, error_logits, error_features)
                output[arm+'_logits'] = logits; output[arm+'_F'] = z
                parity[arm] = {'logit_max_error': error_logits, 'feature_max_error': error_features}
            base.restore(model, initial)
            replay, rz = capture(model, params, x[50:], cfg['budget']['batch_size'])
            np.testing.assert_array_equal(replay, output['initial_logits'][50:])
            np.testing.assert_array_equal(rz, output['initial_F'][50:])
            base.restore(model, initial)
            for name, val in model.state_dict().items():
                torch.testing.assert_close(val.cpu(), initial[name], rtol=0, atol=0)
            with np.load(ROOT/cfg['support_seed_run']/task['old_condition']['logits'], allow_pickle=False) as f:
                old_logits = f['adapted'][25:75]
            numeric = {'max_absolute_logit_difference': float(np.max(abs(old_logits-output['trained_logits'][:50]))),
                       'prediction_disagreements': int(np.sum(old_logits.argmax(1) != output['trained_logits'][:50].argmax(1))),
                       'scope': 'Archived support-seed evaluation used batch15; extraction uses exact layer batch10. No relaxation of sentinel parity.'}
            path = run/(stage+'_outputs')/(task['task_id']+'.npz'); path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path, **output)
            results.append({'task_id': task['task_id'], 'path': str(path.relative_to(run)), 'sha256': sha(path),
                            'sentinel_parity': parity, 'initial_restore_bitexact': True,
                            'old_batch15_BC_numeric_comparison': numeric})
            del model, initial, archived, x; torch.cuda.empty_cache(); save()
        torch.cuda.synchronize()
        row.update(status='completed', outputs=results,
                   peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,
                   peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3)
        assert row['peak_reserved_GiB'] <= cfg['budget']['GPU_memory_GiB']
        m['status'] = 'smoke_passed' if stage == 'smoke' else 'features_extracted_pending_analysis'; save()
        print(json.dumps({'stage': stage, 'status': m['status'], 'seconds': row['seconds'],
                          'peak_reserved_GiB': row['peak_reserved_GiB'], 'tasks': len(results)}), flush=True)
    except BaseException as e:
        row['status'] = 'failed'; m['status'] = 'technical_failure'
        m['failures'].append({'stage': stage, 'type': type(e).__name__, 'message': str(e)})
        save(); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'smoke', 'full']); p.add_argument('--run', type=Path)
    args = p.parse_args()
    if args.stage == 'prepare': prepare()
    else: execute(args.run.resolve(), args.stage)
