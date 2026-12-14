"""Audit recorded miniImageNet validation exposure and reserve an image-disjoint pool.

No feature extraction, classifier evaluation or source-test access occurs here.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = None


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def create(path, value):
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def main():
    global RUN
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120s exposure audit cap')))
    signal.alarm(120)
    index_path = ROOT/'datasets/miniImageNet_source/validation_dedup_v1.json'
    index = read(index_path); index_hash = sha(index_path)
    dataset_audit = ROOT/'datasets/miniImageNet_source/audit_dedup_v1.json'
    audit = read(dataset_audit)
    assert audit['status'] == 'verified' and audit['class_splits_disjoint']
    assert audit['splits']['validation']['index_sha256'] == index_hash
    assert len(index['class_names']) == 16
    valid = set(sum(index['class_indices'].values(), []))
    pixel_to_id = {}
    for i, h in enumerate(index['image_sha256']):
        pixel_to_id.setdefault(h, []).append(i)
    pattern = 'validation_dedup_v1.json|miniImageNet_source/validation.npy|"selected_array_ids"|validation_features.pt'
    command = ['rg', '-l', '--hidden', '--no-ignore', '--glob', '*.json', pattern, 'experiments/runs']
    found = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
    json_paths = {ROOT/p for p in found}
    json_paths.update((ROOT/'experiments/runs').glob('*/source_images.json'))
    # This older controlled task stores row identities as individual image records.
    json_paths.update((ROOT/'experiments/runs').glob('*support_basis_switch/images.json'))
    cache_paths = set((ROOT/'experiments/runs').glob('*/validation_features.pt'))
    cache_paths.update((ROOT/'experiments/runs').glob('*/validation_tokens.pt'))
    RUN = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_validation_exposure')
    RUN.mkdir(); shutil.copy2(Path(__file__), RUN/Path(__file__).name)
    create(RUN/'registration.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
        purpose='Recorded-artifact exclusion before selecting new source-validation images or computing model outcomes.',
        discovery_command=command, JSON_artifacts=[str(p.relative_to(ROOT)) for p in sorted(json_paths)],
        tensor_caches=[str(p.relative_to(ROOT)) for p in sorted(cache_paths)],
        source_hash=sha(Path(__file__)), index_sha256=index_hash,
        dataset_audit_sha256=sha(dataset_audit), CPU_cap_seconds=120, GPU_seconds=0,
        candidate_pool_images_per_class=256, candidate_pool_seed=20261108,
        exclusion='Exclude recorded validation IDs, all validation pixel hashes mentioned in the discovered artifacts, and every later row with an identical pixel hash. Treat prepared/incomplete manifests conservatively as exposed.',
        scope='Recorded workspace artifacts and known validation-loading code paths; not a claim about pretraining or unrecorded external experiments.',
        command=[sys.executable, *sys.argv], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()))
    exposure = {}; pins = {}; all_ids = set()
    id_keys = {'array_ids', 'selected_array_ids', 'excluded_array_ids', 'validation_array_ids', 'used_array_ids'}

    def collect(data, path, mode=None, ids=None):
        if ids is None:
            ids = set()
        if isinstance(data, dict):
            direct = ' '.join(str(data.get(k, '')) for k in ['index', 'array_path', 'source_index', 'source_index_path'])
            if 'miniImageNet_source/validation' in direct or index_hash in [data.get('index_sha256'), data.get('source_index_sha256')]:
                mode = 'validation'
            elif 'miniImageNet_source/train' in direct:
                mode = 'train'
            for key, value in data.items():
                if key in id_keys and isinstance(value, list) and mode == 'validation':
                    ids.update(int(i) for i in value if isinstance(i, int) and 0 <= i < len(index['image_sha256']))
                if key == 'array_id' and isinstance(value, int) and mode == 'validation':
                    ids.add(value)
                collect(value, path+'.'+key, 'validation' if key == 'validation' else 'train' if key == 'train' else mode, ids)
        elif isinstance(data, list):
            for item in data:
                collect(item, path, mode, ids)
        elif isinstance(data, str) and data in pixel_to_id:
            ids.update(pixel_to_id[data])
        return ids

    for path in sorted(json_paths):
        pins[str(path)] = sha(path)
        ids = collect(read(path), str(path), 'validation' if path.parent.name.endswith('support_basis_switch') else None)
        if ids:
            assert all(0 <= i < 9600 for i in ids)
            exposure[str(path.relative_to(ROOT))] = dict(count=len(ids), array_ids=sorted(ids))
            all_ids.update(ids)
    # The cache path itself identifies the split; no feature tensors are used.
    import torch
    torch.set_num_threads(2)
    for path in sorted(cache_paths):
        cache = torch.load(path, map_location='cpu', weights_only=True)
        assert cache['index_sha256'] == index_hash, path
        ids = {int(i) for i in cache['array_ids']}
        assert all(i in valid for i in ids)
        pins[str(path)] = sha(path)
        exposure[str(path.relative_to(ROOT))] = dict(count=len(ids), array_ids=sorted(ids))
        all_ids.update(ids)
        del cache
    excluded_hashes = {index['image_sha256'][i] for i in all_ids}
    all_ids.update(i for h in excluded_hashes for i in pixel_to_id[h])
    available = {name: [i for i in index['class_indices'][name]
                       if i not in all_ids and index['image_sha256'][i] not in excluded_hashes]
                 for name in index['class_names']}
    counts = {name: len(ids) for name, ids in available.items()}
    assert min(counts.values()) >= 256, counts
    rng = np.random.default_rng(20261108)
    selected = {name: rng.choice(available[name], 256, replace=False).tolist() for name in index['class_names']}
    ids = sum(selected.values(), [])
    hashes = [index['image_sha256'][i] for i in ids]
    assert len(ids) == len(set(ids)) == len(set(hashes)) == 4096
    assert not set(ids) & all_ids and not set(hashes) & excluded_hashes
    array_path = Path(index['array_path'])
    assert sha(array_path) == index['array_sha256']
    raw = np.load(array_path, mmap_mode='r')
    assert raw.shape == (9600, 84, 84, 3) and raw.dtype == np.uint8
    for i, expected in zip(ids, hashes):
        assert hashlib.sha256(raw[i].tobytes()).hexdigest() == expected
    create(RUN/'exposure.json', dict(artifacts=exposure, excluded_array_ids=sorted(all_ids),
        excluded_pixel_sha256=sorted(excluded_hashes), input_hashes=pins))
    create(RUN/'candidate_images.json', dict(dataset='miniImageNet', split='validation',
        index=str(index_path), index_sha256=index_hash, array_path=str(array_path), array_sha256=index['array_sha256'],
        class_names=index['class_names'], per_class=selected, array_ids=ids, image_sha256=hashes,
        choice_seed=20261108, choice_used_model_features=False, choice_used_new_outcomes=False,
        pretraining_exposure_unknown=True, new_source_classes=False, source_test_used=False))
    for path, expected in pins.items():
        assert sha(path) == expected, path
    output = dict(status='completed_recorded_source_validation_exposure_audit', UTC=datetime.now(timezone.utc).isoformat(),
        run=str(RUN.relative_to(ROOT)), discovered_JSON_artifacts=len(json_paths), tensor_caches=len(cache_paths),
        artifacts_with_recorded_validation_images=len(exposure), dataset_validation_images=len(valid),
        excluded_recorded_valid_images=len(all_ids & valid), eligible_images=sum(counts.values()),
        eligible_per_class=counts, candidate_images=4096, candidate_images_per_class=256,
        candidate_manifest_sha256=sha(RUN/'candidate_images.json'), exposure_sha256=sha(RUN/'exposure.json'),
        pixels_verified=4096, duplicate_pixel_overlap=0, array_id_overlap=0,
        previous_256_image_only_exclusion_would_be_insufficient=True,
        CPU_seconds=time.monotonic()-started, CPU_cap_seconds=120,
        peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_seconds=0, new_feature_forwards=0, new_classifier_outcomes=0,
        claim='The selected images avoid validation identities documented in the audited artifacts. The 16 validation classes were already exposed in development. This is not a fresh-class or pretraining-disjoint claim.',
        unrecorded_external_use_not_verifiable=True, goal_complete=False)
    create(RUN/'summary.json', output)
    create(ROOT/'experiments/results/source_validation_exposure_20261024.json', output)
    print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        if RUN is not None:
            create(RUN/'technical_failure.json', dict(type=type(error).__name__, message=str(error)))
        raise
