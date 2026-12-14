"""Independent target-reassignment, recorded-training and classification audit."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
from PIL import Image
import torch
from run_kd_readout_replication import ROOT, read, write, sha, timer


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def hashes(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifact_hashes'].items():
        assert sha(run/p) == h
    for p, h in m['imported_source_sha256'].items():
        assert sha(ROOT/'clip_baseline'/p) == h
    assert sha(ROOT/m['weights']) == m['weights_sha256']


def tensor_hash(values):
    h = hashlib.sha256()
    for name in sorted(values):
        h.update(name.encode())
        h.update(str(values[name].dtype).encode())
        h.update(values[name].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def scalar_norm(z):
    out = np.empty_like(z, dtype=float)
    for i, row in enumerate(z):
        center = np.array([float(x)-sum(float(v) for v in row)/5 for x in row])
        length = sum(v*v for v in center)**.5
        assert length > 1e-12
        out[i] = center/length
    return out


def preflight(run, m):
    start = time.monotonic()
    cfg = m['config']
    timer(cfg['budget']['CPU_preflight_max_seconds'])
    assert m['status'] == 'registered'
    tasks, images = read(run/'tasks.json'), read(run/'images.json')
    indexes = read(run/'row_indexes.json')
    actual, old = np.load(run/'teacher_targets.npz'), np.load(ROOT/cfg['raw_run']/'teacher_targets.npz')
    all_orders = np.array(list(itertools.permutations(range(5))))
    deranged = all_orders[np.all(all_orders != np.arange(5), axis=1)]
    assert len(all_orders) == 120 and len(deranged) == 44
    unchanged = {}; max_error = 0.
    random = np.random.default_rng(84113)
    for t in tasks:
        tid = t['task_id']
        assert len(set(t['image_keys'])) == 100
        assert set(t['image_keys'][:25]).isdisjoint(t['image_keys'][25:])
        q = actual[tid+'__RAW_full']
        np.testing.assert_array_equal(q, old[tid+'__RAW_full'])
        np.testing.assert_array_equal(actual[tid+'__NORM_full'], old[tid+'__NORM_full'])
        entropy = int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(np.random.SeedSequence([cfg['permutation_seed'], entropy]))
        expected = [c*5+int(j) for c in range(5) for j in rng.permutation(5)]
        assert indexes[tid] == expected
        p = actual[tid+'__RAW_rowshuffle']
        np.testing.assert_array_equal(p, q[expected])
        assert (q > 0).all() and (p > 0).all()
        np.testing.assert_allclose(q.sum(1), 1, atol=2e-15, rtol=0)
        unchanged[tid] = sum(i == j for i, j in enumerate(expected))
        z = random.normal(size=(25, 5))
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        probs = np.exp(logp)
        for c in range(5):
            s = slice(5*c, 5*c+5)
            a, b = q[s], p[s]
            assert sorted(map(tuple, a)) == sorted(map(tuple, b))
            for v, w in [(a.mean(0), b.mean(0)), (a.T@a, b.T@b),
                         ((probs[s]-a).sum(0), (probs[s]-b).sum(0))]:
                np.testing.assert_allclose(v, w, atol=3e-15, rtol=0)
            # The complete120-way mean is the class mean, not anti-correlated.
            mean = a.mean(0)
            avg = a[all_orders].mean(0, dtype=np.longdouble).astype(float)
            np.testing.assert_allclose(avg, np.broadcast_to(mean, a.shape), atol=2e-15, rtol=0)
            np.testing.assert_allclose(a[deranged].mean(0, dtype=np.longdouble).astype(float)-mean, -(a-mean)/4, atol=2e-15, rtol=0)
            expected_loss = np.mean([-np.sum(a[order]*logp[s])/5 for order in all_orders])
            mean_loss = -np.sum(mean*logp[s])/5
            max_error = max(max_error, abs(expected_loss-mean_loss))
            assert abs(expected_loss-mean_loss) < 2e-14
            # Exact class mean/instance residual decomposition at a fixed state.
            full = -np.sum(a*logp[s])/5
            decomposed = mean_loss - np.sum((a-mean)*z[s])/5
            np.testing.assert_allclose(full, decomposed, atol=2e-14, rtol=0)
        labels = np.repeat(np.arange(5), 5)
        assert np.array_equal((.5*np.eye(5)[labels]+.5*p).argmax(1), labels)
    # Actual autodiff of the softCE gradient, independently of training helper.
    z = torch.tensor(random.normal(size=(25, 5)), dtype=torch.float64, requires_grad=True)
    q = torch.tensor(actual[tasks[0]['task_id']+'__RAW_full'])
    p = torch.tensor(actual[tasks[0]['task_id']+'__RAW_rowshuffle'])
    gradients = []
    for target in [q, p]:
        value = -.5*(target*torch.log_softmax(z, 1)).sum(1).mean()
        gradients.append(torch.autograd.grad(value, z)[0])
    torch.testing.assert_close((gradients[1]-gradients[0]).reshape(5, 5, 5).sum(1), torch.zeros(5, 5, dtype=torch.float64), atol=2e-17, rtol=0)
    for image in images.values():
        assert sha(image['path']) == image['sha256']
        with Image.open(image['path']) as im:
            im.verify()
    result = dict(status='passed', tasks=72, support_assignments=1800,
                  permutations_enumerated=72*5*120, exact_row_reassignment=True,
                  per_class_target_multiset_and_gradient_sums_preserved=True,
                  full_permutation_expectation_and_derangement_contrast_verified=True,
                  fixed_state_loss_decomposition=True, max_loss_expectation_error=max_error,
                  unchanged_support_rows=sum(unchanged.values()), unchanged_rows_by_task=unchanged,
                  images_verified=len(images), CPU_seconds=time.monotonic()-start, GPU_seconds=0,
                  query_outcomes_opened=0, command=[sys.executable, *sys.argv], auditor_sha256=sha(__file__))
    write(run/'teacher_audit.json', result)
    m.update(teacher_audit_sha256=sha(run/'teacher_audit.json'))
    write(run/'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print({k: v for k, v in result.items() if k != 'unchanged_rows_by_task'}, flush=True)


def audit(run):
    start = time.monotonic()
    m = read(run/'metadata.json')
    cfg = m['config']
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    hashes(run, m)
    if args.preflight:
        preflight(run, m)
        return
    timer(cfg['budget']['CPU_audit_max_seconds'])
    assert m['status'] == 'completed_pending_audit'
    assert sha(run/'teacher_audit.json') == m['teacher_audit_sha256']
    assert [m['stages'][s]['completed_fits'] for s in ['smoke', 'replay', 'full']] == [2, 2, 72]
    tasks = read(run/'tasks.json')
    ts = {t['task_id']: t for t in tasks}
    target = np.load(run/'teacher_targets.npz')
    archived = read(run/'archived_conditions.json')
    nloss = ncheckpoint = 0
    max_hard = max_soft = peak = 0.
    formal = {}
    for stage in ['smoke', 'replay', 'full']:
        records = rows(run/(stage+'_conditions.jsonl'))
        assert len(records) == m['stages'][stage]['completed_fits'] and m['stages'][stage]['status'] == 'completed'
        for r in records:
            t = ts[r['task_id']]
            assert r['initialization_seed'] == t['initialization_seed'] and r['optimizer_seed'] == t['optimizer_seed']
            assert r['options'] == t['cached']['options'] and r['training_support_indices'] == list(range(25))
            assert r['frozen_parameters_exact']
            assert not any(r[k] for k in ['query_labels_passed_to_model', 'query_images_used_for_training', 'teacher_query_features_used', 'teacher_model_at_query_inference'])
            for k in ['output', 'adapters', 'trajectory']:
                assert sha(run/r[k]) == r[k+'_sha256']
            cp = torch.load(run/r['adapters'], map_location='cpu', weights_only=True)
            assert len(cp['initial']) == len(cp['trained']) == 145
            assert sum(v.numel() for v in cp['trained'].values()) == 1476608
            assert tensor_hash(cp['initial']) == r['initial_adapters_sha256'] == t['cached']['initial_adapters_sha256']
            assert tensor_hash(cp['trained']) == r['trained_adapters_sha256']
            assert all(torch.isfinite(v).all() for v in cp['trained'].values())
            ncheckpoint += 1
            steps = 4 if stage == 'smoke' else 100
            trace = read(run/r['trajectory'])
            assert trace['CoOp_update_steps'] == len(trace['trajectory']) == r['steps'] == steps
            assert len(trace['actual_lora_optimizer_steps']) == 144 and set(trace['actual_lora_optimizer_steps'].values()) == {steps}
            assert trace['soft_target_weight'] == .5
            q = target[t['task_id']+'__'+r['condition']].astype(np.float32).astype(float)
            rng = np.random.RandomState(t['optimizer_seed'])
            for j, entry in enumerate(trace['trajectory']):
                order = rng.permutation(25)
                assert entry['step'] == j and entry['support_permutation'] == order.tolist()
                z = np.array(entry['training_logits'], float)
                z -= z.max(1, keepdims=True)
                logp = z-np.log(np.exp(z).sum(1, keepdims=True))
                hard = -logp[np.arange(25), order//5].mean()
                soft = -np.sum(q[order]*logp)/25
                max_hard = max(max_hard, abs(hard-entry['hardCE']))
                max_soft = max(max_soft, abs(soft-entry['softCE']))
                assert abs(hard-entry['hardCE']) < .005 and abs(soft-entry['softCE']) < 3e-6
                assert abs(entry['loss']-(entry['hardCE']+entry['softCE'])/2) < 3e-6
                nloss += 25
            with np.load(run/r['output']) as z:
                assert z['logits'].shape == (25 if stage == 'smoke' else 100, 5)
                assert z['F'].shape == (25 if stage == 'smoke' else 100, 512)
                assert np.isfinite(z['logits']).all() and np.isfinite(z['F']).all()
                if stage == 'replay':
                    old = archived[t['task_id']+'__NORM_full']
                    with np.load(ROOT/cfg['source_run']/old['output']) as b:
                        np.testing.assert_array_equal(z['logits'], b['logits'])
                        np.testing.assert_array_equal(z['F'], b['F'])
                    previous = torch.load(ROOT/cfg['source_run']/old['adapters'], map_location='cpu', weights_only=True)
                    for name in cp['trained']:
                        torch.testing.assert_close(cp['trained'][name], previous['trained'][name], atol=0, rtol=0)
                if stage == 'full':
                    formal[t['task_id']] = z['logits'][25:].astype(float)
            peak = max(peak, r['peak_GPU_reserved_bytes'])
    old = read(run/'score_inputs.json')
    outputs = {r['task_id']: r for r in read(run/'score_records.json')}
    episodes = read(run/'episodes.json')
    truth = np.repeat(np.arange(5), 15)
    computed = []
    for t, episode in zip(tasks, episodes):
        tid = t['task_id']
        assert tid == episode['task_id']
        with np.load(ROOT/cfg['score_run']/old[tid]['path']) as z:
            scores = {c: z[k].astype(float) for c, k in [('native', 'joint'), ('RAW_full', 'RAW_full'), ('RAW_flat', 'RAW_flat')]}
        scores['RAW_rowshuffle'] = formal[tid]
        for c in ['RAW_full', 'RAW_flat', 'RAW_rowshuffle']:
            scores['J_plus_'+c] = (scalar_norm(scores['native'])+scalar_norm(scores[c]))/2
        assert sha(run/outputs[tid]['path']) == outputs[tid]['sha256']
        with np.load(run/outputs[tid]['path']) as stored:
            for c, z in scores.items():
                np.testing.assert_allclose(z, stored[c], atol=1e-14, rtol=0)
                np.testing.assert_array_equal(z.argmax(1), stored[c].argmax(1))
        correct = {c: z.argmax(1) == truth for c, z in scores.items()}
        for c, v in correct.items():
            assert int(v.sum()) == episode['correct'][c]
            assert int(np.sum(v & ~correct['native'])) == episode['rescued'][c]
            assert int(np.sum(~v & correct['native'])) == episode['broken'][c]
        computed.append(dict(dataset=t['dataset'], correct={c: int(v.sum()) for c, v in correct.items()}))
    s = read(run/'summary.json')
    arrays = {c: np.array([[e['correct'][c] for e in computed if e['dataset'] == d] for d in cfg['datasets']], float)
              for c in computed[0]['correct']}
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(8000, 4, 18))
    def verify(v, ref):
        boot = np.zeros(8000)
        for j in range(4):
            boot += v[j][draws[:, j]].sum(1)/72*100/75
        tail = (1-ref['interval_level'])/2
        np.testing.assert_allclose(ref['mean_pp'], v.mean()*100/75, atol=1e-12, rtol=0)
        np.testing.assert_allclose(ref['CI_pp'], np.quantile(boot, [tail, 1-tail]), atol=1e-12, rtol=0)
        for j, d in enumerate(cfg['datasets']):
            np.testing.assert_allclose(ref['by_dataset_pp'][d], v[j].mean()*100/75, atol=1e-12, rtol=0)
    for c, v in arrays.items():
        verify(v, s['accuracy'][c])
        if c != 'native':
            verify(v-arrays['native'], s['secondary'][c+'__minus__native'])
    for a, b in cfg['statistics']['primary']:
        key = a+'__minus__'+b
        verify(arrays[a]-arrays[b], s['primary'][key])
        ref = s['equivalence'][key]
        verify(arrays[a]-arrays[b], ref)
        margin = cfg['statistics']['equivalence_margin_pp']
        assert ref['within_prespecified_margin'] == (ref['CI_pp'][0] > -margin and ref['CI_pp'][1] < margin)
    gpu = sum(m['stages'][k]['elapsed_seconds'] for k in ['smoke', 'replay', 'full'])
    assert gpu <= cfg['budget']['GPU_total_seconds_including_smoke'] and peak <= cfg['budget']['GPU_memory_GiB']*1024**3
    assert gpu + m['prior_GPU_seconds'] <= cfg['budget']['GPU_total_seconds_all_attempts']
    assert m['GPU_execution_environment']['PYTORCH_CUDA_ALLOC_CONF'] == 'expandable_segments:True'
    seconds = time.monotonic()-start
    cpu = seconds + m['CPU_prepare_seconds'] + m['CPU_summary_seconds'] + read(run/'teacher_audit.json')['CPU_seconds'] + m['prior_CPU_measured_seconds']
    failed_upper = m.get('failed_CPU_attempt_upper_bound_seconds', 0)
    assert cpu + failed_upper <= cfg['budget']['CPU_total_seconds']
    result = dict(status='passed', tasks=72, checkpoints=ncheckpoint, support_loss_rows=nloss,
                  max_FP16_hardCE_error=max_hard, max_FP32_softCE_error=max_soft,
                  NORM100step_replays_bitexact=True, scalar_fusions_and_statistics_replayed=True,
                  GPU_current_run_seconds=gpu, GPU_seconds=gpu+m['prior_GPU_seconds'], peak_GPU_reserved_GiB=peak/1024**3, CPU_audit_seconds=seconds,
                  CPU_measured_seconds=cpu, failed_CPU_attempt_upper_bound_seconds=failed_upper,
                  CPU_total_upper_bound_seconds=cpu+failed_upper,
                  command=[sys.executable, *sys.argv], auditor_sha256=sha(__file__),
                  scope='Onefixedreassignment/task on reuseddevelopmenttasks;wholeconfidencebinding changes. Not exactconditionalrandomization or complete independent72neuralreplication.')
    write(run/'audit.json', result)
    m.update(status='completed_audited', audit_sha256=sha(run/'audit.json'))
    write(run/'metadata.json', m)
    s.update(status='completed_audited', audit=result)
    write(run/'summary.json', s)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    audit(args.run.resolve())
