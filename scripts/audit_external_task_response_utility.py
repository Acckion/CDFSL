"""Independent selection, ridge response, softCE calculus and dense tangent audit."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def close(x, y):
    if isinstance(x, dict):
        assert set(x) == set(y)
        for k in x:
            close(x[k], y[k])
    elif isinstance(x, (list, tuple)):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-8)
    elif isinstance(x, (bool, int, str)) or x is None:
        assert x == y
    else:
        assert abs(x - y) < 1e-10 + 1e-8 * abs(x)


def local(raw, text, target):
    x, t = raw.astype(np.float64), text.astype(np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    f = x / norm
    z = 4 * f @ t.T
    mx = z.max(1, keepdims=True)
    e = np.exp(z - mx)
    prob = e / e.sum(1, keepdims=True)
    lp = z - mx - np.log(e.sum(1, keepdims=True))
    loss = float(-np.mean(np.sum(target * lp, axis=1)))
    df = 4 * (prob - target) @ t / len(x)
    g = (df - (df * f).sum(1, keepdims=True) * f) / norm
    return loss, g, z


def unpack(v, meta):
    out, offset = {}, 0
    for r in meta:
        n = int(np.prod(r['shape']))
        out[r['name']] = v[offset:offset + n].reshape(r['shape']).astype(np.float64)
        offset += n
    assert offset == len(v)
    return out


def dense(a, b, ga, gb):
    bi = np.linalg.pinv(b.T @ b, rcond=1e-16)
    ai = np.linalg.pinv(a @ a.T, rcond=1e-16)
    bg = b @ bi @ (ga / 2)
    ag = (gb / 2) @ ai @ a
    return bg + ag - b @ bi @ (b.T @ ag)


def stats(cfg, tasks, values):
    a = np.array([[values[t['task_id']] for t in tasks if t['dataset'] == d] for d in cfg['datasets']])
    draws = np.random.default_rng(83832).integers(2, size=(4000, 4, 2))
    boot = sum(a[j][draws[:, j]].mean(1) for j in range(4)) / 4
    return dict(mean=float(a.mean()), CI95=np.quantile(boot, [.025, .975]).tolist(),
                by_dataset={d: float(a[j].mean()) for j, d in enumerate(cfg['datasets'])})


def audit(run):
    started = time.monotonic()

    def stop(*_):
        raise TimeoutError('Fixed CPU audit cap120s')

    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, 120)
    torch.set_num_threads(2)
    m = read(run / 'metadata.json')
    assert m['status'] == 'computed_pending_audit'
    cfg = m['config']
    for p, h in m['source_hashes'].items():
        assert sha(ROOT / p) == sha(run / Path(p).name) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifact_hashes'].items():
        assert sha(run / p) == h
    for p, h in m['imported_source_sha256'].items():
        assert sha(ROOT / 'clip_baseline' / p) == h
    assert sha(ROOT / m['weights']) == m['weights_sha256']
    assert not m['failures']
    tasks, gtasks = read(run / 'tasks.json'), read(run / 'gpu_tasks.json')
    assert len(tasks) == len(gtasks) == 8
    assert all(t['episode_id'] in [0, 1] for t in tasks)
    assert m['stages']['smoke']['completed_states'] == 2
    assert m['stages']['full']['completed_states'] == 8
    assert m['stages']['full']['new_states'] == 6
    assert m['stages']['full']['reused_smoke_states'] == 2
    assert {t['dataset'] for t in tasks} == set(cfg['datasets'])
    for t, g in zip(tasks, gtasks):
        assert set(g) == {'task_id', 'dataset', 'disk', 'episode_id', 'class_names', 'initialization_seed', 'optimizer_seed', 'cached', 'parameter_metadata'}
        assert all(g[k] == t[k] for k in g)
        s, q = {v for row in t['assignments']['support'] for v in row}, {v for row in t['assignments']['query'] for v in row}
        assert len(s) == 25 and len(q) == 75 and s.isdisjoint(q)
    info = read(run / 'external_images.json')
    selected = np.random.default_rng(83830).choice(2048, 32, replace=False)
    np.testing.assert_array_equal(selected, info['selected_pool_positions'])
    rng = np.random.default_rng(83831)
    while True:
        perm = rng.permutation(32)
        if np.all(perm != np.arange(32)):
            break
    np.testing.assert_array_equal(perm, info['row_derangement'])
    src = ROOT / cfg['source_run']
    spec = read(src / 'source_images.json')['train']
    assert info['array_path'] == spec['array_path'] and info['index_path'] == spec['index']
    assert sha(info['array_path']) == info['array_sha256'] == spec['array_sha256']
    assert sha(info['index_path']) == info['index_sha256'] == spec['index_sha256']
    array = np.load(info['array_path'], mmap_mode='r')
    index = read(info['index_path'])
    from torchvision.transforms import functional as vf, InterpolationMode
    import sys as _sys
    _sys.path.insert(0, str(ROOT / 'clip_baseline'))
    from data.datamgr import TransformLoader
    transform = TransformLoader(224).get_composed_transform(aug=False)
    xx = []
    for pos, row in zip(selected, info['images']):
        sid = spec['array_ids'][int(pos)]
        assert row['pool_position'] == int(pos) and row['array_id'] == sid
        assert row['image_key'] == f'miniImageNet:train:{sid}'
        arr = array[sid]
        assert arr.shape == (84, 84, 3) and arr.dtype == np.uint8
        h = hashlib.sha256(arr.tobytes()).hexdigest()
        assert h == row['raw_sha256'] == spec['image_sha256'][int(pos)] == index['image_sha256'][sid]
        im = Image.fromarray(arr).convert('RGB')
        crop = vf.center_crop(vf.resize(im, [257, 257], InterpolationMode.BILINEAR), [224, 224])
        assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest() == row['crop224_sha256']
        xx.append(transform(im))
    input_hash = hashlib.sha256(torch.stack(xx).numpy().tobytes()).hexdigest()
    assert all(s['student_input_sha256'] == input_hash for s in m['stages'].values())
    teacher = np.load(run / 'teacher_inputs.npz')
    gpu = np.load(run / 'gpu_inputs.npz')
    assert len(gpu.files) == 24 and set(gpu.files) == {t['task_id'] + '__' + k for t in tasks for k in ['paired', 'shuffled', 'text']}
    with np.load(src / 'source_qwen_features.npz') as z:
        np.testing.assert_array_equal(z['train_V'][selected], teacher['external_Qwen_features'])
    teachers = {r['task_id']: r for r in read(run / 'teacher_records.json')}
    teacher_error = 0.
    for t in tasks:
        tid = t['task_id']
        with np.load(t['teacher_features']['path']) as z:
            np.testing.assert_array_equal(z['V'][:25], teacher[tid + '__support'])
        s, x = teacher[tid + '__support'].astype(np.float64), teacher['external_Qwen_features'].astype(np.float64)
        s /= np.linalg.norm(s, axis=1, keepdims=True)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        mu = s.mean(0)
        rms = np.sqrt(np.mean(np.sum((s - mu)**2, axis=1)))
        a, b = (s - mu) / rms, (x - mu) / rms
        # Solve for external interpolation weights instead of saved output coefficients.
        weights = np.linalg.solve(a @ a.T + .8 * np.eye(25), a @ b.T).T
        scores = weights @ (np.eye(5)[np.repeat(np.arange(5), 5)] - .2) + .2
        np.testing.assert_allclose(scores, teacher[tid + '__scores'], atol=1e-12, rtol=1e-10)
        np.testing.assert_allclose(mu, teacher[tid + '__support_mean'], atol=1e-14, rtol=1e-14)
        close(float(rms), float(teacher[tid + '__support_RMS']))
        centered = scores - scores.mean(1, keepdims=True)
        z = 4 * centered / np.linalg.norm(centered, axis=1, keepdims=True)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        err = float(np.max(abs(p - teacher[tid + '__paired'])))
        teacher_error = max(teacher_error, err)
        assert err < 1e-11
        paired = teacher[tid + '__paired']
        np.testing.assert_array_equal(teacher[tid + '__shuffled'], paired[perm])
        np.testing.assert_array_equal(np.sort(teacher[tid + '__shuffled'], axis=0), np.sort(paired, axis=0))
        np.testing.assert_allclose(paired.sum(1), 1, atol=1e-14)
        for k in ['paired', 'shuffled', 'text']:
            np.testing.assert_array_equal(teacher[tid + '__' + k], gpu[tid + '__' + k])
        ent = -(paired * np.log(paired)).sum(1)
        r = teachers[tid]
        assert not r['source_labels_used'] and r['support_rows_used'] == list(range(25)) and r['query_rows_used'] == []
        close(r['entropy_mean'], float(ent.mean()))
        close(r['entropy_min'], float(ent.min()))
        close(r['class_marginals'], paired.mean(0).tolist())
        close(r['row_variation_Frobenius'], float(np.linalg.norm(paired - paired.mean(0))))
        close(r['mean_max_probability'], float(paired.max(1).mean()))
        assert r['centered_rank'] == np.linalg.matrix_rank(paired - paired.mean(0))
    lookup, vectors = {t['task_id']: t for t in tasks}, {}
    count, max_grad, max_chain, max_cast, peak = 0, 0., 0., 0., 0
    for stage in ['smoke', 'full']:
        for r in rows(run / (stage + '_records.jsonl')):
            t = lookup[r['task_id']]
            tid = t['task_id']
            assert sha(run / r['path']) == r['sha256']
            assert r['external_inputs'] == 32 and not r['source_labels_used'] and r['target_support_or_query_inputs'] == []
            assert r['steps'] == 0 and not r['query_inputs_used']
            assert r['parameters_unchanged'] and r['no_assigned_gradients'] and r['parameter_hash_before'] == r['parameter_hash_after']
            assert r['native_forward_bitexact'] and r['VJP_loss_scale'] == 1024
            assert r['parameter_metadata'] == t['parameter_metadata']
            meta = t['parameter_metadata']
            assert len(meta) == 72 and sum(np.prod(v['shape']) for v in meta) == 884736
            assert r['checkpoint_state_sha256'] == t['cached']['trained_adapters_sha256']
            peak = max(peak, r['peak_GPU_reserved_bytes'])
            assert peak <= 5 * 1024**3
            with np.load(run / r['path']) as z, np.load(t['query_evaluation']['path']) as qz:
                raw = z['raw']
                assert raw.shape == (32, 512) and raw.dtype == np.float32
                np.testing.assert_array_equal(raw, z['native_reference_raw'])
                np.testing.assert_array_equal(z['text'], qz['text'])
                np.testing.assert_array_equal(z['text'], gpu[tid + '__text'])
                for name in ['paired', 'shuffled']:
                    np.testing.assert_array_equal(z[name + '_target'], gpu[tid + '__' + name])
                    ll, gg, zz = local(raw, z['text'], z[name + '_target'])
                    error = float(np.max(abs(gg - z[name + '_raw_gradient'])))
                    assert error < 1e-9
                    max_grad = max(max_grad, error)
                    np.testing.assert_allclose(zz, z[name + '_logits'], atol=1e-12, rtol=1e-12)
                    close(ll, r['losses'][name])
                    cast = (gg * 1024).astype(np.float16).astype(np.float64) / 1024
                    ce = float(np.linalg.norm(cast - gg) / np.linalg.norm(gg))
                    close(ce, r['raw_gradient_cast_relative_errors'][name])
                    assert ce <= .002
                    max_cast = max(max_cast, ce)
                    batch = z[name + '_batch_gradient']
                    assert batch.shape == (7, 884736) and batch.dtype == np.float32 and np.isfinite(batch).all()
                    total = batch.astype(np.float64).sum(0)
                    np.testing.assert_array_equal(total, z[name + '_parameter_gradient'])
                    if stage == 'full':
                        vectors[(tid, name)] = total
                if stage == 'smoke':
                    np.testing.assert_array_equal(z['smoke_raw'], raw[:5])
                    np.testing.assert_array_equal(z['smoke_target'], gpu[tid + '__paired'][:5])
                    ll, gg, _ = local(z['smoke_raw'], z['text'], z['smoke_target'])
                    close(ll, r['chain_loss'])
                    np.testing.assert_allclose(gg, z['smoke_local_gradient'], atol=1e-9, rtol=1e-9)
                    dv, cv = z['smoke_direct'].astype(np.float64), z['smoke_chain'].astype(np.float64)
                    err = float(np.linalg.norm(dv - cv) / np.linalg.norm(dv))
                    close(err, r['chain_relative_error'])
                    assert err <= 2e-4
                    max_chain = max(max_chain, err)
            count += 1
    summary = read(run / 'summary.json')
    output = {r['task_id']: r for r in summary['episodes']}
    computed, layers, max_reconstruction = {}, 0, 0.
    for t in tasks:
        tid, meta = t['task_id'], t['parameter_metadata']
        state = torch.load(t['cached']['adapters'], map_location='cpu', weights_only=True)['trained']
        with np.load(t['query_evaluation']['path']) as z:
            q = z['parameter_query_gradient'].copy()
        directions = [unpack(v, meta) for v in [vectors[(tid, 'paired')], vectors[(tid, 'shuffled')], q]]
        gram = np.zeros((3, 3))
        local_error = 0.
        for item in meta:
            if not item['name'].endswith('w_lora_A'):
                continue
            pre = item['name'][:-len('w_lora_A')]
            ak, bk = pre + 'w_lora_A', pre + 'w_lora_B'
            a, b = state[ak].numpy().astype(np.float64), state[bk].numpy().astype(np.float64)
            mats = []
            for g in directions:
                mat = dense(a, b, g[ak], g[bk])
                error = float(np.sqrt((np.square(2 * b.T @ mat - g[ak]).sum() + np.square(2 * mat @ a.T - g[bk]).sum()) /
                                      (np.square(g[ak]).sum() + np.square(g[bk]).sum())))
                assert error <= 2e-4
                local_error = max(local_error, error)
                mats.append(mat)
                layers += 1
            for i in range(3):
                for j in range(3):
                    gram[i, j] += np.sum(mats[i] * mats[j])
        max_reconstruction = max(max_reconstruction, local_error)
        pn, sn, qn = np.sqrt(np.diag(gram))
        pc, sc = float(gram[0, 2] / (pn * qn)), float(gram[1, 2] / (sn * qn))
        value = dict(paired_query_cosine=pc, shuffled_query_cosine=sc, paired_minus_shuffle_cosine=pc - sc,
                     paired_query_inner_product=float(gram[0, 2]), shuffled_query_inner_product=float(gram[1, 2]),
                     paired_norm=float(pn), shuffled_norm=float(sn), query_norm=float(qn),
                     paired_shuffled_cosine=float(gram[0, 1] / (pn * sn)))
        close(value, output[tid]['metrics'])
        close(local_error, output[tid]['max_layer_factor_reconstruction_relative_error'])
        computed[tid] = value
    metrics = {k: stats(cfg, tasks, {tid: v[k] for tid, v in computed.items()})
               for k in ['paired_query_cosine', 'shuffled_query_cosine', 'paired_minus_shuffle_cosine']}
    close(metrics, summary['metrics'])
    p, d = metrics['paired_query_cosine'], metrics['paired_minus_shuffle_cosine']
    n = sum(v['paired_query_cosine'] > 0 and v['paired_minus_shuffle_cosine'] > 0 for v in computed.values())
    gates = dict(mean_paired_at_least_point02=p['mean'] >= .02, mean_delta_at_least_point02=d['mean'] >= .02,
                 paired_CI95_lower_positive=p['CI95'][0] > 0, delta_CI95_lower_positive=d['CI95'][0] > 0,
                 three_positive_domains_paired=sum(v > 0 for v in p['by_dataset'].values()) >= 3,
                 three_positive_domains_delta=sum(v > 0 for v in d['by_dataset'].values()) >= 3,
                 six_tasks_both_positive=n >= 6, all_numeric_checks=True)
    assert n == summary['positive_tasks_both'] and gates == summary['gates']
    assert summary['external_response_utility_gate_passed'] == all(gates.values())
    gpu_seconds = sum(v['elapsed_seconds'] for v in m['stages'].values())
    assert gpu_seconds <= 180
    elapsed = time.monotonic() - started
    total = m['CPU_prepare_seconds'] + m['CPU_summary_seconds'] + elapsed
    assert total <= 210
    report = dict(status='passed', fixed_source_images_verified=32, independent_support_teachers=8, max_teacher_probability_error=teacher_error,
                  source_labels_used=False, image_response_derangement_and_multiset_verified=True, unique_new_GPU_states=8,
                  state_records=count, independent_softCE_derivatives=2 * count, microbatch_vectors_summed=14 * count,
                  independent_dense_weight_directions=layers, max_raw_gradient_error=max_grad,
                  max_smoke_direct_chain_relative_L2_error=max_chain, max_raw_gradient_cast_relative_error=max_cast,
                  max_layer_factor_reconstruction_relative_error=max_reconstruction, query_inputs_in_new_VJP=False,
                  cached_query_gradients_for_posthoc_evaluation_only=True, new_training=0, parameters_unchanged=True,
                  metrics_intervals_gates_replayed=True, GPU_phase_wall_seconds=gpu_seconds, peak_GPU_reserved_bytes=peak,
                  CPU_audit_seconds=elapsed, CPU_total_stage_wall_seconds=total, auditor_sha256=sha(__file__), command=[sys.executable, *sys.argv],
                  limits='Two direct GPU chain checks; independent target construction/readout calculus/dense LoRA tangent/statistics. No finite parameter update, full joint optimizer, classification gain or fresh-task confirmation.')
    write(run / 'audit.json', report)
    summary['status'] = 'completed_audited'
    write(run / 'summary.json', summary)
    m.update(status='completed_audited', audit_sha256=sha(run / 'audit.json'))
    write(run / 'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    args = p.parse_args()
    audit(args.run.resolve())
