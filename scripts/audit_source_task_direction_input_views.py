"""CPU provenance audit of source RGB views; no model forward or outcome selection."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_once(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()

    def timeout(*_):
        raise TimeoutError('CPU input-view audit exceeded 180 seconds')

    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 180)
    registration = read(run / 'registration.json')
    cfg = registration['config']
    parent = ROOT / cfg['parent_run']
    teacher = ROOT / cfg['source_teacher_run']
    original = read(parent / 'registration.json')
    tm = read(teacher / 'metadata.json')
    specs = read(run / 'source_images.json')
    assert specs == read(teacher / 'source_images.json') == read(parent / 'source_images.json')
    assert sha(teacher / 'source_qwen_features.npz') == tm['feature_sha256']
    files = [Path(__file__), run / 'registration.json', run / 'source_images.json',
             parent / 'registration.json', parent / 'pixel_records.json',
             teacher / 'metadata.json', teacher / 'source_images.json',
             teacher / 'source_qwen_features.npz']
    for relative in ['scripts/run_qwen_source_comparison.py', 'scripts/run_multiimage_support.py']:
        assert sha(ROOT / relative) == tm['source_hashes'][relative]
        files.append(ROOT / relative)
    loader_path = ROOT / 'clip_baseline/data/datamgr.py'
    expected_loader = tm['imported_source_sha256']['data/datamgr.py']
    assert sha(loader_path) == expected_loader
    files.append(loader_path)
    model_folder = ROOT / tm['config']['model_folder']
    for name in ['preprocessor_config.json', 'processor_config.json']:
        path = model_folder / name
        if path.exists():
            matches = [x for x in tm['model_files'] if x['name'] == name]
            assert len(matches) == 1 and sha(path) == matches[0]['sha256']
            files.append(path)
    before = {str(p): sha(p) for p in files}
    write_once(run / 'source_input_view_audit_registration.json', dict(
        status='registered_before_CPU_pixel_checks', UTC=datetime.now(timezone.utc).isoformat(),
        command=[sys.executable, *sys.argv], input_hashes=before,
        scope='All 2048 train and 256 validation images; no task outcomes or new neural forward.',
        CPU_wall_cap_seconds=180, CUDA_visible_devices='', GPU_seconds=0,
        checks=['raw image identity and order', 'RGB geometry equality',
                'CLIP normalized pixels vs actual source cache byte-for-byte',
                'Qwen processing equality with resizing explicitly disabled'],
        limits='Different normalizations, tokenization and representations are allowed; identical RGB does not prove equal student feature information.'))

    import torch
    from PIL import Image
    from torchvision.transforms import functional as vf, InterpolationMode
    from transformers import AutoProcessor
    sys.path.insert(0, str(ROOT / 'clip_baseline'))
    from data.datamgr import TransformLoader
    from resume_source_visual_relation_kd import PixelRows
    versions = {name: importlib.metadata.version(name) for name in
                ['torch', 'torchvision', 'transformers', 'numpy', 'Pillow']}
    assert versions['transformers'] == tm['stages']['extract']['environment']['transformers']
    torch.set_num_threads(2)
    student = TransformLoader(224).get_composed_transform(aug=False)
    processor = AutoProcessor.from_pretrained(str(model_folder), trust_remote_code=False,
                                              local_files_only=True, min_pixels=50176,
                                              max_pixels=50176).image_processor
    pixel_records = read(parent / 'pixel_records.json')
    results = {}
    for split, count in [('train', 2048), ('validation', 256)]:
        spec = specs[split]
        assert len(spec['array_ids']) == count
        assert sha(spec['index']) == spec['index_sha256']
        assert sha(spec['array_path']) == spec['array_sha256']
        cache_path = parent / f'{split}_pixels.npy'
        assert sha(cache_path) == original['pixel_file_hashes'][cache_path.name]
        index = read(spec['index'])
        raw = np.load(spec['array_path'], mmap_mode='r')
        cache = PixelRows(cache_path)
        rgb_hashes = []
        max_clip_error = 0.0
        max_processor_error = 0.0
        for lo in range(0, count, 5):
            views = []
            cached = cache.rows(range(lo, min(lo + 5, count)))
            for offset, row in enumerate(range(lo, min(lo + 5, count))):
                aid = spec['array_ids'][row]
                raw_hash = hashlib.sha256(raw[aid].tobytes()).hexdigest()
                assert raw_hash == spec['image_sha256'][row] == index['image_sha256'][aid]
                image = Image.fromarray(raw[aid]).convert('RGB')
                teacher_view = vf.center_crop(vf.resize(image, [257, 257],
                                                        InterpolationMode.BILINEAR), [224, 224])
                student_view = student.transforms[1](student.transforms[0](image))
                np.testing.assert_array_equal(np.asarray(teacher_view), np.asarray(student_view))
                rgb_hashes.append(hashlib.sha256(np.asarray(teacher_view).tobytes()).hexdigest())
                actual_clip = student(image).numpy()
                np.testing.assert_array_equal(actual_clip, cached[offset])
                assert hashlib.sha256(cached[offset].tobytes()).hexdigest() == pixel_records[split][row]
                max_clip_error = max(max_clip_error, float(np.max(np.abs(actual_clip - cached[offset]))))
                views.append(teacher_view)
            native = processor(images=views, return_tensors='pt')
            no_resize = processor(images=views, return_tensors='pt', do_resize=False)
            assert native['image_grid_thw'].tolist() == [[1, 14, 14]] * len(views)
            torch.testing.assert_close(native['image_grid_thw'], no_resize['image_grid_thw'], rtol=0, atol=0)
            torch.testing.assert_close(native['pixel_values'], no_resize['pixel_values'], rtol=0, atol=0)
            max_processor_error = max(max_processor_error,
                                      float((native['pixel_values'] - no_resize['pixel_values']).abs().max()))
        cache.close()
        results[split] = dict(images_checked=count, RGB_identity=True, native_CLIP_cache_bitexact=True,
                              Qwen_native_vs_no_resize_bitexact=True, CLIP_max_error=max_clip_error,
                              Qwen_processor_max_error=max_processor_error,
                              RGB_hashes_sha256=hashlib.sha256(('\n'.join(rgb_hashes) + '\n').encode()).hexdigest())
        del raw, cached
    assert {str(p): sha(p) for p in files} == before
    elapsed = time.monotonic() - started
    result = dict(status='passed', UTC=datetime.now(timezone.utc).isoformat(), results=results,
                  python=sys.version, environment=versions,
                  input_files_unchanged=True, registration_sha256=sha(run / 'source_input_view_audit_registration.json'),
                  script_sha256=sha(__file__), CPU_wall_seconds=elapsed,
                  peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  new_GPU_seconds=0, new_neural_forwards=0, new_target_outputs_opened=False,
                  conclusion='The source teacher and student saw byte-identical 224x224 RGB views for all 2304 images. Native Qwen preprocessing performs no additional resize on these views. Extra field-of-view is excluded in this setup.',
                  limits='This rules out an input-view mismatch, not capacity, normalization, representation availability, missing common labels, optimization or source-to-target generalization.')
    write_once(run / 'source_input_view_audit.json', result)
    write_once(ROOT / 'experiments/results/source_task_direction_input_views_20261023.json',
               dict(**result, run=str(run.relative_to(ROOT)), independent_confirmation=False,
                    new_method_claim=False, goal_complete=False))
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    main(parser.parse_args().run.resolve())
