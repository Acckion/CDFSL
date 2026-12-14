"""Independent CPU verification of deployed patches, input pixels and paired outcomes."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
from PIL import Image
from scipy.linalg import svd
import torch

import run_lora_intruder_causal as runner


def rounded_interval_check(real, saved):
    assert saved.dtype == np.float16 and np.isfinite(saved).all()
    below = np.nextafter(saved, np.float16(-np.inf)).astype(np.float64)
    above = np.nextafter(saved, np.float16(np.inf)).astype(np.float64)
    center = saved.astype(np.float64)
    assert np.all(real >= (below + center) / 2 - 1e-10)
    assert np.all(real <= (above + center) / 2 + 1e-10)


def reconstruct_pixels(item):
    with Image.open(item['path']) as im:
        im = im.convert('RGB').resize((257, 257), resample=Image.Resampling.BILINEAR)
        im = im.crop((16, 16, 240, 240))
        array = np.array(im, dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous().float().div(255)
    mean = torch.tensor([.48145466, .4578275, .40821073])[:, None, None]
    std = torch.tensor([.26862954, .26130258, .27577711])[:, None, None]
    return tensor.sub(mean).div(std)


def main(run):
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    m = runner.read(run / 'metadata.json')
    cfg = m['config']
    assert m['status'] == 'analyzed_awaiting_audit'
    records = runner.read(run / 'full_records.json')
    spectral_seconds = sum(r['CPU_spectral_seconds'] for r in records)
    remaining_cpu = cfg['budget']['CPU_prepare_and_audit_seconds_max'] - m['CPU_prepare_seconds'] - m['CPU_analysis_seconds'] - spectral_seconds
    signal.alarm(max(1, int(remaining_cpu)))
    for file, digest in m['source_hashes'].items():
        assert runner.sha(runner.ROOT / file) == digest == runner.sha(run / 'snapshots' / file)
    for file, digest in m['imported_source_sha256'].items():
        assert runner.sha(runner.ROOT / 'clip_baseline' / file) == digest
    for file, key in [('tasks.json', 'tasks_sha256'), ('images.json', 'images_sha256'), ('bootstrap_indices.npy', 'bootstrap_sha256')]:
        assert runner.sha(run / file) == m[key]
    tasks = runner.read(run / 'tasks.json')
    image_pool = runner.read(run / 'images.json')
    assert len(records) == 8 and len({r['task_id'] for r in records}) == 8
    assert sum(len(r['matrices']) for r in records) == 47
    assert all(v['status'] == 'completed' for v in m['stages'].values())
    gpu_seconds = sum(v['wall_seconds'] for v in m['stages'].values())
    peak = max(v['peak_reserved_bytes'] for v in m['stages'].values())
    assert gpu_seconds <= cfg['budget']['GPU_total_seconds_max'] and peak <= cfg['budget']['GPU_reserved_bytes_max']
    clip_state = torch.jit.load(str(runner.ROOT / m['weights']['path']), map_location='cpu').state_dict()
    assert runner.sha(runner.ROOT / m['weights']['path']) == m['weights']['sha256']
    max_overlap_error, max_relative_norm_mismatch = 0., 0.
    independent_rows = []
    pixel_batches = 0
    for task in tasks:
        result = next(r for r in records if r['task_id'] == task['task_id'])
        assert runner.sha(run / result['scores']) == result['scores_sha256']
        archive = torch.load(task['archived']['adapters'], map_location='cpu', weights_only=True)
        assert runner.sha(task['archived']['adapters']) == task['archived']['adapters_sha256']
        assert len(result['matrices']) == len(task['candidates'])
        for matrix_record in result['matrices']:
            assert runner.sha(run / matrix_record['path']) == matrix_record['sha256']
            data = np.load(run / matrix_record['path'])
            location = matrix_record['source_location']
            branch, block, projection = location['branch'], location['block'], location['projection']
            dimension = 768 if branch == 'image' else 512
            original_key = ('visual.' if branch == 'image' else '') + f'transformer.resblocks.{block}.attn.in_proj_weight'
            offset = {'q': 0, 'k': dimension, 'v': 2 * dimension}[projection]
            np.testing.assert_array_equal(data['pretrained_effective'], clip_state[original_key][offset:offset+dimension].numpy())
            np.testing.assert_array_equal(data['native_effective'], data['stored_merged'].astype(np.float16))
            assert matrix_record['stored_dtype'] == 'torch.float32'
            assert result['observed_forward_dtypes'][matrix_record['module']]['output'] == 'torch.float16'
            current = data['native_effective'].astype(np.float64)
            base_weight = data['pretrained_effective'].astype(np.float64)
            assert runner.sha(matrix_record['pretrained_basis_path']) == matrix_record['pretrained_basis_sha256']
            u0 = np.load(matrix_record['pretrained_basis_path'])['U']
            u, values, vt = svd(current, full_matrices=False, lapack_driver='gesdd')
            overlap = np.abs(np.einsum('ij,ik->jk', u0, u[:, :10], optimize=True)).max(0)
            error = float(np.max(np.abs(overlap - matrix_record['actual_top10_maxcos'])))
            max_overlap_error = max(max_overlap_error, error)
            assert error < 1e-8
            chosen = int(np.where(np.array(matrix_record['algebraic_top10_maxcos']) < .5)[0][0])
            assert chosen == matrix_record['intruder_rank_zero_based'] and overlap[chosen] < .5
            choices = [j for j in range(10) if overlap[j] >= .5]
            neighbor = sorted(choices, key=lambda j: (abs(values[j] - values[chosen]), j))[0]
            assert neighbor == matrix_record['neighbor_rank_zero_based']
            strength = .1 * values[chosen]
            coefficient = strength / np.sqrt(np.sum((current - base_weight) ** 2))
            assert 0 < coefficient <= 1
            changes = {'intruder_down': -strength * u[:, chosen, None] * vt[chosen, None, :],
                       'neighbor_down': -strength * u[:, neighbor, None] * vt[neighbor, None, :],
                       'update_shrink': -coefficient * (current - base_weight)}
            norms = {}
            for condition, change in changes.items():
                rounded_interval_check(current + change, data[condition])
                norms[condition] = float(np.sqrt(np.sum((data[condition].astype(np.float64) - current) ** 2)))
                assert abs(norms[condition] - matrix_record['actual_rounded_patch_norms'][condition]) < 1e-10
            mismatch = max(abs(norms[k] / norms['intruder_down'] - 1) for k in ['neighbor_down', 'update_shrink'])
            max_relative_norm_mismatch = max(max_relative_norm_mismatch, mismatch)
            assert mismatch <= .01
        pixels = []
        for key in task['image_keys']:
            item = image_pool[key]
            assert runner.sha(item['path']) == item['sha256']
            pixels.append(reconstruct_pixels(item))
        inputs = torch.stack(pixels)
        assert [runner.tensor_hash(batch) for batch in inputs.split(10)] == result['input_batch_hashes']
        pixel_batches += 10
        scores = np.load(run / result['scores'])
        archived_native = np.load(task['cached_output']['output'])['native_logits']
        np.testing.assert_array_equal(scores['native'], archived_native)
        np.testing.assert_array_equal(scores['native_after_restore'], archived_native)
        if result['source_stage'] == 'smoke':
            np.testing.assert_array_equal(scores['effective_roundtrip_null'], archived_native)
        row = {'task_id': task['task_id'], 'dataset': task['dataset'], 'episode_id': task['episode_id'],
               'query_accuracy': {}, 'support_accuracy': {}, 'corrections': {}}
        sy = torch.arange(5).repeat_interleave(5)
        qy = torch.arange(5).repeat_interleave(15)
        correct_native = torch.from_numpy(scores['native'][25:]).argmax(1).eq(qy)
        for condition in runner.CONDITIONS:
            array = torch.from_numpy(scores[condition])
            assert array.shape == (100, 5) and torch.isfinite(array).all()
            prediction = array.argmax(1)
            row['support_accuracy'][condition] = float(prediction[:25].eq(sy).double().mean() * 100)
            correct = prediction[25:].eq(qy)
            row['query_accuracy'][condition] = float(correct.double().mean() * 100)
            if condition != 'native':
                row['corrections'][condition] = {'corrected': int((correct & ~correct_native).sum()), 'broken': int((~correct & correct_native).sum())}
        independent_rows.append(row)
    expected_rows = runner.read(run / 'per_episode.json')
    for r in independent_rows:
        original = next(t for t in expected_rows if t['task_id'] == r['task_id'])
        for key in ['task_id', 'dataset', 'episode_id', 'corrections']:
            assert r[key] == original[key]
        for metric in ['query_accuracy', 'support_accuracy']:
            for condition in runner.CONDITIONS:
                assert abs(r[metric][condition] - original[metric][condition]) < cfg['statistics']['numeric_zero_tolerance_pp']
    draws = np.load(run / 'bootstrap_indices.npy')
    regenerated = np.random.default_rng(83593).integers(0, 2, size=(4000, 4, 2))
    np.testing.assert_array_equal(draws, regenerated)
    report = runner.read(run / 'analysis.json')
    independent_rows.sort(key=lambda r: (cfg['datasets'].index(r['dataset']), r['episode_id']))
    def independent_ci(values):
        values = np.asarray(values).reshape(4, 2)
        samples = np.zeros(4000)
        for d in range(4):
            samples += values[d][draws[:, d]].mean(1) / 4
        bounds = np.quantile(samples, [.025, .975])
        return {'mean': float(values.mean()), 'lower': float(bounds[0]), 'upper': float(bounds[1])}
    def check_ci(actual, expected):
        for key in ['mean', 'lower', 'upper']:
            assert abs(actual[key] - expected[key]) < 1e-10
    for condition in runner.CONDITIONS:
        for metric in ['query_accuracy', 'support_accuracy']:
            check_ci(independent_ci([r[metric][condition] for r in independent_rows]), report[metric][condition])
    delta_values = {}
    for comparator in ['native', 'neighbor_down', 'update_shrink']:
        ci = independent_ci([r['query_accuracy']['intruder_down'] - r['query_accuracy'][comparator] for r in independent_rows])
        delta_values[comparator] = ci
        check_ci(ci, report['paired_query_delta_pp']['intruder_minus_' + comparator])
    support_delta = independent_ci([r['support_accuracy']['intruder_down'] - r['support_accuracy']['native'] for r in independent_rows])
    check_ci(support_delta, report['paired_support_delta_pp']['intruder_minus_native'])
    domain_deltas = []
    for dataset in cfg['datasets']:
        rr = [r for r in independent_rows if r['dataset'] == dataset]
        d = sum(r['query_accuracy']['intruder_down'] - r['query_accuracy']['native'] for r in rr) / 2
        domain_deltas.append(d)
        assert abs(d - report['domains'][dataset]['intruder_minus_native']) < 1e-10
    tolerance = cfg['statistics']['numeric_zero_tolerance_pp']
    gates = {f'beats_{k}': value['mean'] + tolerance >= cfg['continue_all_required'][f'intruder_down_minus_{k}_min_pp'] and value['lower'] > tolerance for k, value in delta_values.items()}
    gates.update(positive_domains=sum(v > tolerance for v in domain_deltas) >= 3,
                 worst_domain=min(domain_deltas) >= -.5 - tolerance, support_retained=support_delta['mean'] >= -1 - tolerance)
    assert gates == report['performance_gates'] and all(gates.values()) == report['performance_gate_passed']
    audit_seconds = time.monotonic() - started
    cpu_seconds = m['CPU_prepare_seconds'] + m['CPU_analysis_seconds'] + spectral_seconds + audit_seconds
    assert cpu_seconds <= cfg['budget']['CPU_prepare_and_audit_seconds_max']
    audit = {'passed': True, 'command': [sys.executable, *sys.argv], 'auditor_sha256': runner.sha(Path(__file__)),
             'CPU_seconds': audit_seconds, 'GPU_seconds': 0, 'independent_deployed_SVDs': 47,
             'max_overlap_error': max_overlap_error, 'max_actual_norm_mismatch': max_relative_norm_mismatch,
             'independently_reconstructed_input_batches': pixel_batches, 'native_restore_and_roundtrip_bitexact': True,
             'native_parity_tasks': 8, 'restore_parity_tasks': 8, 'effective_roundtrip_null_tasks': 2,
             'all_task_metrics_and_paired_intervals_verified': True,
             'scope': 'Independent SciPy SVD, rounding-bin and control-norm checks on47actual effective matrices,80manual pixel batches and all8episode metric/bootstrap/gate checks; no new intervention model forward.'}
    runner.write(run / 'audit.json', audit)
    m['status'], m['audit'] = 'completed_audited', audit
    m['continue_gate_passed'] = report['performance_gate_passed']
    runner.write(run / 'metadata.json', m)
    curated = {'study': cfg['study'], 'status': m['status'], 'run': str(run.relative_to(runner.ROOT)), 'config': cfg,
               'analysis': report, 'per_episode': expected_rows, 'audit': audit, 'continue_gate_passed': m['continue_gate_passed'],
               'git_commit': m['git_commit'], 'source_hashes': m['source_hashes'], 'data': m['data'], 'weights': m['weights'],
               'tasks_sha256': m['tasks_sha256'], 'images_sha256': m['images_sha256'], 'bootstrap_sha256': m['bootstrap_sha256'],
               'GPU_seconds': gpu_seconds, 'peak_reserved_bytes': peak, 'CPU_seconds': cpu_seconds,
               'new_neural_fits': 0, 'decision': 'Allpilotgatespassed; unchanged72-taskreplicationrequiresseparateregistration.' if m['continue_gate_passed'] else cfg['stop']}
    runner.write(runner.ROOT / 'experiments/results/lora_intruder_causal_20261020.json', curated)
    lines = ['# Archived joint LoRA intruder causal pilot', '',
             'Eight reused tasks, two per exact dataset; same25supports and75queries. Native100step joint CoOp+LoRA fits reused. No new fitting or query-label patch selection.', '',
             '| Condition | Mean query accuracy (%) |', '|---|---:|']
    for condition in runner.CONDITIONS:
        lines.append(f'| {condition} | {report["query_accuracy"][condition]["mean"]:.4f} |')
    lines += ['', f'All continuation gates passed: **{m["continue_gate_passed"]}**. Independent audit passed. GPU {gpu_seconds:.2f}s, peak reserved {peak/1024**3:.3f}GiB; CPU {cpu_seconds:.2f}s.', '',
              'Presence and attenuation are established techniques. This is a causal diagnostic, not a novel method. Eight old development tasks cannot establish generalization or patient-level performance.', '',
              'Full fixed settings, per-domain/per-task outcomes, paired CIs, hashes, commands and limitations: `experiments/results/lora_intruder_causal_20261020.json`.']
    (runner.ROOT / 'experiments/results/lora_intruder_causal_20261020.md').write_text('\n'.join(lines) + '\n')
    signal.alarm(0)
    print(json.dumps({'audit': audit, 'continue_gate_passed': m['continue_gate_passed'], 'GPU_seconds': gpu_seconds, 'CPU_seconds': cpu_seconds}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    main(parser.parse_args().run.resolve())
