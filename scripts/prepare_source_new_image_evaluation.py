"""Freeze new source-image roles, support draws and model hashes before inference."""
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
CONFIG = ROOT/'experiments/configs/source_new_image_evaluation.json'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def create(path, value):
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic(); cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s scientific registration cap')))
    signal.alarm(cfg['budget']['CPU_prepare_seconds'])
    exposure, ce, own, qwen = [ROOT/cfg[k] for k in ['exposure_run', 'ce_run', 'self_run', 'qwen_run']]
    exposure_summary = read(exposure/'summary.json')
    assert read(exposure/'independent_audit.json')['status'].startswith('passed')
    manifest_path = ROOT/cfg['images']['candidate_manifest']
    assert sha(manifest_path) == cfg['images']['manifest_sha256'] == exposure_summary['candidate_manifest_sha256']
    images = read(manifest_path)
    assert len(images['array_ids']) == len(set(images['image_sha256'])) == 4096
    assert images['class_names'] == read(own/'source_images.json')['validation']['class_names']
    index = read(Path(images['index'])); raw = np.load(images['array_path'], mmap_mode='r')
    assert sha(images['index']) == images['index_sha256'] and sha(images['array_path']) == images['array_sha256']
    forbidden = set(read(exposure/'exposure.json')['excluded_array_ids'])
    assert not set(images['array_ids']) & forbidden
    for aid, expected in zip(images['array_ids'], images['image_sha256']):
        assert hashlib.sha256(raw[aid].tobytes()).hexdigest() == expected
    models = {}
    parent = read(own/'registration.json')
    original = Path(parent['original_weights'])
    assert sha(original) == parent['input_hashes'][str(original)]
    models['baseline'] = dict(path=str(original), sha256=sha(original), checkpoint='original pretrained CLIP')
    for name, folder in [('ce_labels', ce), ('ce_kd_real', ce), ('ce_kd_shuffle', ce), ('ce_kd_self', own)]:
        receipt = read(folder/'completed_research_unit_receipt.json')
        assert receipt['status'] == 'completed_and_curated'
        record = read(folder/f'source_{name}_record.json')
        assert record['steps'] == 512 and record['successful_optimizer_steps_range'] == [512, 512]
        path = folder/f'source_{name}_canonical.pt'
        assert sha(path) == record['output_hashes'][path.name]
        models[name] = dict(path=str(path), sha256=sha(path), checkpoint='fixed final source step512',
            reference_features=str(folder/f'source_{name}_features.npz'),
            reference_features_sha256=record['output_hashes'][f'source_{name}_features.npz'])
    qm = read(qwen/'metadata.json')
    assert read(qwen/'audit.json')['status'] == 'passed'
    models['Qwen'] = dict(folder=str(ROOT/qm['config']['model_folder']), revision=qm['config']['model_revision'],
        parameter_hash=qm['expected_parameter_hash'], manifest_sha256=qm['model_manifest_sha256'],
        model_files=qm['model_files'], reference_features=str(qwen/'source_qwen_features.npz'),
        reference_features_sha256=qm['feature_sha256'])
    class_names = images['class_names']; roles = []
    for c, name in enumerate(class_names):
        ids = images['per_class'][name]
        assert len(ids) == 256 and images['array_ids'][c*256:(c+1)*256] == ids
        roles.append(dict(class_index=c, class_name=name,
            anchor_rows=list(range(c*256, c*256+4)), support_rows=list(range(c*256+4, c*256+32)),
            query_rows=list(range(c*256+32, (c+1)*256))))
    rng = np.random.default_rng(cfg['tasks']['support_seed'])
    support_draws = [[[int(i) for i in rng.choice(r['support_rows'], 5, replace=False)] for r in roles]
                     for _ in range(cfg['tasks']['repeats_per_focal_class'])]
    competitor_rng = np.random.default_rng(cfg['tasks']['competitor_seed'])
    order_rng = np.random.default_rng(cfg['tasks']['local_order_seed'])
    tasks = []
    for c in range(16):
        for rep in range(12):
            competitors = competitor_rng.choice([k for k in range(16) if k != c], 4, replace=False).tolist()
            order = order_rng.permutation(5).tolist()
            classes = np.array([c, *competitors])[order].tolist()
            support = [support_draws[rep][k] for k in classes]
            query = [roles[k]['query_rows'] for k in classes]
            tasks.append(dict(task_id=f'validation_pair{12*c+rep:03d}', focal_class=c, repetition=rep,
                local_order=order, uniform_classes=classes, focal_local=classes.index(c),
                uniform_support=support, uniform_query=query,
                similar_recipe='Replace four uniform competitors by the four nearest anchor-only originalCLIP prototypes; preserve local_order and support_draws.'))
            assert len(set(sum(support, [])+sum(query, []))) == 25+5*224
            assert len(set(sum(support, []))) == 25
    assert len(tasks) == 192
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_new_image_evaluation')
    run.mkdir(); (run/'source_code').mkdir()
    create(run/'roles.json', roles); create(run/'support_draws.json', support_draws); create(run/'uniform_tasks.json', tasks)
    shutil.copy2(manifest_path, run/'candidate_images.json')
    create(run/'source_images.json', {'validation': {k: images[k] for k in
        ['index', 'index_sha256', 'array_path', 'array_sha256', 'array_ids', 'image_sha256', 'class_names']}})
    create(run/'frozen_models.json', models)
    # Verify inherited preprocessing using old, already exposed reference images.
    sys.path.insert(0, str(ROOT/'clip_baseline'))
    from PIL import Image
    from data.datamgr import TransformLoader
    pixel_run = ROOT/parent['config']['pixel_run']
    old_spec = read(own/'source_images.json')['validation']
    old_pixels = np.load(pixel_run/'validation_pixels.npy', mmap_mode='r')
    transform = TransformLoader(224).get_composed_transform(aug=False)
    for row, aid in enumerate(old_spec['array_ids'][:10]):
        processed = transform(Image.fromarray(raw[aid]).convert('RGB')).numpy()
        np.testing.assert_array_equal(processed, old_pixels[row])
    for row in roles[:2]:
        aid = images['array_ids'][row['query_rows'][0]]
        processed = transform(Image.fromarray(raw[aid]).convert('RGB')).numpy()
        assert processed.shape == (3, 224, 224) and np.isfinite(processed).all()
    create(run/'CPU_smoke.json', dict(status='passed', old10_processed_pixels_bitexact=True,
        two_new_images_processed=True, all4096_raw_pixels_verified=True,
        support_query_anchor_disjoint=True, source_test_opened=False, new_model_outputs=0))
    files = [CONFIG, Path(__file__).resolve(), ROOT/'docs/EXPERIMENT_RULES.md',
        ROOT/'scripts/source_visual_relation_kd.py', ROOT/'scripts/source_task_direction_kd.py',
        ROOT/'scripts/audit_source_task_direction_kd.py', ROOT/'scripts/run_qwen_source_comparison.py',
        ROOT/'clip_baseline/data/datamgr.py']
    for i, p in enumerate(files):
        shutil.copy2(p, run/'source_code'/f'{i:02d}_{p.name}')
    inputs = [exposure/'registration.json', exposure/'exposure.json', exposure/'summary.json',
        exposure/'independent_audit.json', manifest_path, Path(images['index']), Path(images['array_path']),
        ce/'completed_research_unit_receipt.json', own/'completed_research_unit_receipt.json',
        own/'registration.json', qwen/'metadata.json', qwen/'audit.json', ROOT/cfg['evidence']]
    for k in ['ce_labels', 'ce_kd_real', 'ce_kd_shuffle', 'ce_kd_self']:
        inputs += [Path(models[k]['path']), Path(models[k]['reference_features'])]
    inputs += [original, Path(models['Qwen']['reference_features']), pixel_run/'validation_pixels.npy']
    for name, command in [('git_status.txt', ['git', 'status', '--short']), ('tracked_dirty.diff', ['git', 'diff', '--binary'])]:
        (run/name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    create(run/'registration.json', dict(status='scientific_protocol_and_inputs_frozen_before_new_model_outputs',
        UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
        source_hashes={str(p): sha(p) for p in files}, input_hashes={str(p): sha(p) for p in inputs},
        manifest_hashes={p: sha(run/p) for p in ['candidate_images.json', 'roles.json', 'support_draws.json',
            'uniform_tasks.json', 'source_images.json', 'frozen_models.json', 'CPU_smoke.json']},
        command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        CPU_seconds=time.monotonic()-start, GPU_seconds=0, new_model_outputs=0,
        execution_implementation_not_yet_pinned=True, similar_tasks_not_yet_materialized=True,
        target_inputs_opened=False, goal_complete=False))
    create(run/'state.json', dict(status='protocol_registered_execution_implementation_pending',
        active_GPU_session=None, no_live_workers=True, feature_banks_completed=[],
        new_neural_fits=0, new_target_fits=0, goal_complete=False))
    print(json.dumps(dict(run=str(run.relative_to(ROOT)), status='protocol_registered_execution_implementation_pending',
        images=4096, unique_query_images=3584, uniform_tasks=192, GPU_seconds=0,
        CPU_seconds=time.monotonic()-start), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
