"""Register, extract and analyze a bounded frozen-observer replication."""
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
from multiimage_support import sha, geometry
from frozen_visual_replication import scores_for_task, support_folds, outcome, summarize

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/frozen_visual_replication.json'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def limit(seconds):
    def timeout(*_):
        raise TimeoutError(f'Registered wall-time cap: {seconds}s')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def verify(run, metadata):
    for path, expected in metadata['source_hashes'].items():
        assert sha(ROOT/path) == expected == sha(run/Path(path).name)
    for path, expected in metadata['imported_source_sha256'].items():
        assert sha(ROOT/'clip_baseline'/path) == expected
    for path, expected in metadata['parent_hashes'].items():
        assert sha(ROOT/path) == expected
    for name in ['tasks', 'images']:
        assert sha(run/(name+'.json')) == metadata[name+'_sha256']


def old_visual(pilot, task):
    arrays = []
    for pos in range(0, 100, 5):
        folder = 'support_outputs' if pos < 25 else 'query_outputs'
        with np.load(pilot/folder/f"{task['task_id']}_TC_{pos:03d}.npz") as cache:
            arrays.append(cache['V'].copy())
    return np.concatenate(arrays)


def prepare():
    start = time.monotonic()
    cfg = read(CONFIG)
    limit(cfg['budget']['CPU_prepare_max_seconds'])
    source = ROOT/cfg['source_run']
    pilot = ROOT/cfg['pilot_run']
    source_meta, pilot_meta = read(source/'metadata.json'), read(pilot/'metadata.json')
    assert source_meta['status'] == pilot_meta['status'] == 'completed_audited'
    assert read(source/'audit.json')['status'] == read(pilot/'audit.json')['status'] == 'passed'
    tasks = read(source/'tasks.json')
    assert len(tasks) == 80
    registry = read(ROOT/cfg['image_registry'])
    images = {key: dict(registry[key]) for task in tasks for key in task['image_keys']}
    pilot_images = read(pilot/'images.json')
    for key, record in images.items():
        assert sha(record['path']) == record['sha256']
        with Image.open(record['path']) as image:
            image.verify()
        record['crop224_sha256'] = hashlib.sha256(np.asarray(geometry(record['path'])).tobytes()).hexdigest()
        if key in pilot_images:
            assert record == pilot_images[key]
    for task in tasks:
        assert len(task['image_keys']) == len(set(task['image_keys'])) == 100
        assert sha(task['cached']['output']) == task['cached']['output_sha256']
    for d in cfg['datasets']:
        assert [t['episode_id'] for t in tasks if t['dataset'] == d] == list(range(20))
    folder = ROOT/cfg['model_folder']
    manifest = read(folder/'download_manifest.json')
    assert manifest['revision'] == cfg['model_revision']
    for record in manifest['files']:
        assert sha(folder/record['name']) == record['sha256']
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_frozen_visual_replication')
    run.mkdir()
    (run/'features').mkdir()
    sources = {}
    for path in ['scripts/frozen_visual_replication.py', 'scripts/run_frozen_visual_replication.py',
                 'scripts/audit_frozen_visual_replication.py', 'scripts/vlm_head_evidence.py',
                 'scripts/semantic_compatibility_evidence.py', 'scripts/task_scale.py',
                 'scripts/multiimage_support.py', 'scripts/run_multiimage_support.py',
                 str(CONFIG.relative_to(ROOT)), 'docs/EXPERIMENT_RULES.md',
                 'docs/literature/frozen_visual_replication_20261019.json']:
        sources[path] = sha(ROOT/path)
        shutil.copy2(ROOT/path, run/Path(path).name)
    write(run/'tasks.json', tasks)
    write(run/'images.json', images)
    pilot_sources = []
    for task in tasks:
        if task['episode_id'] in cfg['development_episode_ids']:
            visual = old_visual(pilot, task)
            np.savez_compressed(run/'features'/f"{task['task_id']}.npz", V=visual)
            for pos in range(0, 100, 5):
                directory = 'support_outputs' if pos < 25 else 'query_outputs'
                path = pilot/directory/f"{task['task_id']}_TC_{pos:03d}.npz"
                pilot_sources.append(str(path.relative_to(ROOT)))
    parents = [str((source/n).relative_to(ROOT)) for n in ['metadata.json', 'audit.json', 'tasks.json']]
    parents += [str((pilot/n).relative_to(ROOT)) for n in ['metadata.json', 'audit.json', 'tasks.json', 'images.json', 'query_screen.json']]
    parents += [cfg['image_registry'], *pilot_sources]
    for name, command in [('git-status.txt', ['git', 'status', '--short']),
                          ('git.diff', ['git', 'diff', '--no-ext-diff']),
                          ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run/name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    selected = [t for t in tasks if t['episode_id'] in cfg['replication_episode_ids']]
    selected_keys = {k for t in selected for k in t['image_keys']}
    metadata = dict(status='registered', config=cfg, source_hashes=sources,
                    parent_hashes={path: sha(ROOT/path) for path in parents},
                    tasks_sha256=sha(run/'tasks.json'), images_sha256=sha(run/'images.json'),
                    source_provenance=pilot_meta['source_provenance'],
                    imported_source_sha256=pilot_meta['imported_source_sha256'],
                    model_files=manifest['files'], model_manifest_sha256=sha(folder/'download_manifest.json'),
                    expected_parameter_hash=pilot_meta['stages']['support_GPU']['all_parameter_hash_before'],
                    observer_split_overlap=dict(replication_assignments=7200, replication_unique_images=len(selected_keys),
                        replication_unique_images_seen_in_pilot=len(selected_keys & set(pilot_images))),
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    python=sys.version, numpy=np.__version__, CPU_prepare_seconds=time.monotonic()-start,
                    prepare_command=[sys.executable, *sys.argv], stages={}, failures=[], new_neural_fits=0, model_downloads=0)
    write(run/'metadata.json', metadata)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(run, flush=True)


def extract(run, metadata):
    start = time.monotonic()
    cfg = metadata['config']
    assert metadata['status'] == 'registered'
    limit(cfg['budget']['GPU_total_seconds'])
    stage = dict(status='running', command=[sys.executable, *sys.argv], images_completed=0)
    metadata['stages']['GPU'] = stage
    write(run/'metadata.json', metadata)
    try:
        verify(run, metadata)
        import torch
        import bitsandbytes as bnb
        from transformers import Qwen3VLForConditionalGeneration, BitsAndBytesConfig
        from run_multiimage_support import processor, parameter_hash
        torch.set_num_threads(2)
        torch.manual_seed(cfg['seeds']['model'])
        torch.cuda.manual_seed_all(cfg['seeds']['model'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free, _ = torch.cuda.mem_get_info()
        assert free >= cfg['budget']['minimum_free_GiB']*1024**3
        stage.update(GPU_name=torch.cuda.get_device_name(), initial_free_bytes=free,
                     CUDA_build=torch.version.cuda, torch=torch.__version__,
                     visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
        (run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        folder = ROOT/cfg['model_folder']
        assert sha(folder/'download_manifest.json') == metadata['model_manifest_sha256']
        for record in metadata['model_files']:
            assert sha(folder/record['name']) == record['sha256']
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=['visual', 'lm_head'])
        model = Qwen3VLForConditionalGeneration.from_pretrained(str(folder), local_files_only=True,
            trust_remote_code=False, quantization_config=quant, dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation='sdpa')
        model.eval().requires_grad_(False)
        assert not any(isinstance(m, bnb.nn.Linear4bit) for m in model.model.visual.modules())
        before = parameter_hash(model)
        assert before == metadata['expected_parameter_hash']
        p = processor(folder)
        registry = read(run/'images.json')
        tasks = read(run/'tasks.json')

        def batch_features(keys):
            images = []
            for key in keys:
                record = registry[key]
                assert sha(record['path']) == record['sha256']
                image = geometry(record['path'])
                assert hashlib.sha256(np.asarray(image).tobytes()).hexdigest() == record['crop224_sha256']
                images.append(image)
            inputs = p.image_processor(images=images, return_tensors='pt')
            assert inputs['image_grid_thw'].tolist() == [[1, 14, 14]]*len(keys)
            pixel_hash = hashlib.sha256(inputs['pixel_values'].float().numpy().tobytes()).hexdigest()
            with torch.inference_mode():
                out = model.model.visual(inputs['pixel_values'].to('cuda', dtype=model.model.visual.dtype),
                                         grid_thw=inputs['image_grid_thw'].to('cuda'))
                features = out[0].reshape(len(keys), 49, 2048).float().mean(1).cpu().numpy().copy()
            assert np.isfinite(features).all()
            return features, pixel_hash

        smoke = []
        for task in [next(t for t in tasks if t['dataset'] == d and t['episode_id'] == 0) for d in cfg['datasets']]:
            value, pixel_hash = batch_features(task['image_keys'][:5])
            repeat, repeat_hash = batch_features(task['image_keys'][:5])
            with np.load(run/'features'/f"{task['task_id']}.npz") as old:
                np.testing.assert_array_equal(value, old['V'][:5])
            np.testing.assert_array_equal(value, repeat)
            assert pixel_hash == repeat_hash
            smoke.append(dict(task_id=task['task_id'], pixel_values_sha256=pixel_hash,
                              archived_visual_and_repeat_bit_exact=True))
        write(run/'GPU_smoke.json', dict(status='passed', cases=smoke))
        batches = []
        for task in tasks:
            if task['episode_id'] not in cfg['replication_episode_ids']:
                continue
            values = []
            for pos in range(0, 100, 5):
                value, pixel_hash = batch_features(task['image_keys'][pos:pos+5])
                values.append(value)
                batches.append(dict(task_id=task['task_id'], position=pos, pixel_values_sha256=pixel_hash))
            path = run/'features'/f"{task['task_id']}.npz"
            np.savez_compressed(path, V=np.concatenate(values))
            stage['images_completed'] += 100
            stage['elapsed_seconds'] = time.monotonic()-start
            write(run/'metadata.json', metadata)
        after = parameter_hash(model)
        assert after == before
        stage.update(status='completed', elapsed_seconds=time.monotonic()-start,
                     parameter_hash_before=before, parameter_hash_after=after,
                     peak_GPU_bytes=torch.cuda.max_memory_allocated(),
                     peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
        assert stage['elapsed_seconds'] <= cfg['budget']['GPU_total_seconds']
        assert stage['peak_GPU_bytes'] <= cfg['budget']['GPU_memory_limit_GiB']*1024**3
        assert stage['images_completed'] == 7200
        write(run/'batch_records.json', batches)
        write(run/'feature_records.json', [{'task_id': t['task_id'], 'sha256': sha(run/'features'/f"{t['task_id']}.npz")} for t in tasks])
        metadata['status'] = 'features_completed'
        write(run/'metadata.json', metadata)
        print(json.dumps(stage), flush=True)
    except BaseException as error:
        stage.update(status='failed', elapsed_seconds=time.monotonic()-start)
        metadata['status'] = 'technical_failure'
        metadata['failures'].append(dict(type=type(error).__name__, message=str(error)))
        write(run/'metadata.json', metadata)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def analyze(run, metadata):
    start = time.monotonic()
    cfg = metadata['config']
    assert metadata['status'] == 'features_completed'
    limit(cfg['budget']['CPU_analysis_max_seconds'])
    verify(run, metadata)
    tasks = read(run/'tasks.json')
    pilot = read(ROOT/cfg['pilot_run']/'query_screen.json')
    pilot_rows = {r['task_id']: r for r in pilot['episodes']}
    rows = []
    (run/'scores').mkdir()
    for task in tasks:
        with np.load(run/'features'/f"{task['task_id']}.npz") as cached:
            visual = cached['V'].copy()
        with np.load(task['cached']['output']) as cached:
            frozen, native = cached['frozen_F'].copy(), cached['native_logits'].copy()
        scores = scores_for_task(visual, frozen, native)
        result = outcome(scores)
        if task['episode_id'] in cfg['development_episode_ids']:
            for ours, previous in [('V_ridge', 'DC_V'), ('V_GDA', 'DC_V_GDA'),
                                   ('J_V_ridge', 'J_DC_V'), ('J_V_GDA', 'J_DC_V_GDA')]:
                assert result['predictions'][ours] == pilot_rows[task['task_id']]['predictions'][previous]
        path = run/'scores'/f"{task['task_id']}.npz"
        np.savez_compressed(path, **scores)
        result.update(task_id=task['task_id'], dataset=task['dataset'], episode_id=task['episode_id'],
                      score_sha256=sha(path), support_predictions=support_folds(visual, frozen))
        rows.append(result)
    summary = summarize(rows, cfg)
    summary.update(status='pending_independent_audit', episodes=rows, run=str(run.relative_to(ROOT)),
                   config=cfg, observer_split_overlap=metadata['observer_split_overlap'],
                   GPU_seconds=metadata['stages']['GPU']['elapsed_seconds'], new_neural_fits=0, model_downloads=0)
    write(run/'summary.json', summary)
    metadata['stages']['analysis'] = dict(status='completed', elapsed_seconds=time.monotonic()-start,
                                        command=[sys.executable, *sys.argv], pilot_predictions_exact=True)
    metadata['status'] = 'completed_pending_audit'
    write(run/'metadata.json', metadata)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({k: summary[k] for k in ['accuracy', 'co_primary', 'continue_gate_met']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--run', type=Path)
    parser.add_argument('--stage', choices=['extract', 'analyze'])
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        run = args.run.resolve()
        metadata = read(run/'metadata.json')
        (extract if args.stage == 'extract' else analyze)(run, metadata)
