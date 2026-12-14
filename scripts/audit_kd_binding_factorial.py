"""Independent four-target identity, trace, replay and factorial-statistic audit."""
import argparse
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
from audit_kd_image_binding import hashes, tensor_hash, scalar_norm


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def flatten(q):
    out = q.copy()
    for i in range(25):
        other = [c for c in range(5) if c != i//5]
        out[i, other] = sum(float(q[i, c]) for c in other)/4
    return out


def preflight(run, m):
    started = time.monotonic()
    cfg = m['config']
    timer(cfg['budget']['CPU_preflight_max_seconds'])
    assert m['status'] == 'registered'
    ts, images = read(run/'tasks.json'), read(run/'images.json')
    values = np.load(run/'teacher_targets.npz')
    previous = ROOT/cfg['binding_run']
    original = np.load(ROOT/cfg['raw_run']/'teacher_targets.npz')
    indexes = read(run/'row_indexes.json')
    assert indexes == read(previous/'row_indexes.json')
    rng = np.random.default_rng(84123)
    max_loss = max_grad = 0.
    moved_confidence = 0
    for t in ts:
        tid = t['task_id']
        assert len(set(t['image_keys'])) == 100 and set(t['image_keys'][:25]).isdisjoint(t['image_keys'][25:])
        F, C, SF, SC = [values[tid+'__'+c] for c in ['RAW_full', 'RAW_flat', 'RAW_rowshuffle', 'RAW_flat_rowshuffle']]
        index = indexes[tid]
        np.testing.assert_array_equal(F, original[tid+'__RAW_full'])
        np.testing.assert_array_equal(C, original[tid+'__RAW_flat'])
        np.testing.assert_array_equal(SF, F[index])
        np.testing.assert_array_equal(SC, C[index])
        np.testing.assert_allclose(flatten(SF), SC, atol=2e-15, rtol=0)
        np.testing.assert_allclose(flatten(F), C, atol=2e-15, rtol=0)
        labels = np.arange(25)//5
        np.testing.assert_array_equal(F[np.arange(25), labels], C[np.arange(25), labels])
        np.testing.assert_array_equal(SF[np.arange(25), labels], SC[np.arange(25), labels])
        moved_confidence += int(np.count_nonzero(C[np.arange(25), labels] != SC[np.arange(25), labels]))
        for c in range(5):
            s = slice(c*5, (c+1)*5)
            assert sorted(map(tuple, C[s])) == sorted(map(tuple, SC[s]))
            assert sorted(map(tuple, F[s])) == sorted(map(tuple, SF[s]))
        D = F-C-SF+SC
        np.testing.assert_array_equal(D[np.arange(25), labels], np.zeros(25))
        np.testing.assert_allclose(D.reshape(5, 5, 5).sum(1), 0, atol=2e-15, rtol=0)
        z = rng.normal(size=(25, 5))
        logp = z-np.log(np.exp(z).sum(1, keepdims=True))
        losses = [-.5*np.sum(q*logp)/25 for q in [F, C, SF, SC]]
        error = abs(losses[0]-losses[1]-losses[2]+losses[3]+.5*np.sum(D*logp)/25)
        max_loss = max(max_loss, error)
        assert error < 2e-14
        zz = torch.tensor(z, dtype=torch.float64, requires_grad=True)
        gradients = []
        for q in [F, C, SF, SC]:
            loss = -.5*(torch.tensor(q)*torch.log_softmax(zz, 1)).sum(1).mean()
            gradients.append(torch.autograd.grad(loss, zz)[0].numpy())
            assert np.isfinite(q).all() and (q > 0).all()
            np.testing.assert_allclose(q.sum(1), 1, atol=2e-15, rtol=0)
            assert np.array_equal((.5*np.eye(5)[labels]+.5*q).argmax(1), labels)
        error = float(np.max(abs(gradients[0]-gradients[1]-gradients[2]+gradients[3]+.5*D/25)))
        max_grad = max(max_grad, error)
        assert error < 2e-17
    for image in images.values():
        assert sha(image['path']) == image['sha256']
        with Image.open(image['path']) as im:
            im.verify()
    result = dict(status='passed', tasks=72, support_assignments=1800, images_verified=len(images),
        archived_row_permutation_exact=True, flatten_and_shuffle_commute=True,
        per_image_GT_matching=True, per_class_multisets_preserved=True,
        factorial_target_GT_and_classsums_zero=True, moved_GT_probabilities=moved_confidence,
        max_fixed_state_loss_identity_error=max_loss, max_logit_gradient_identity_error=max_grad,
        GPU_seconds=0, new_missingcell_accuracy_opened=False, CPU_seconds=time.monotonic()-started,
        command=[sys.executable, *sys.argv], auditor_sha256=sha(__file__),
        scope='Targetinvariants/fixed-stateidentities,not finiteparameter-updateorquerygain prediction.')
    write(run/'teacher_audit.json', result)
    m['teacher_audit_sha256'] = sha(run/'teacher_audit.json')
    write(run/'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(result, flush=True)


def audit(run, before):
    started = time.monotonic()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    m = read(run/'metadata.json')
    cfg = m['config']
    hashes(run, m)
    if before:
        preflight(run, m)
        return
    timer(cfg['budget']['CPU_audit_max_seconds'])
    assert m['status'] == 'completed_pending_audit'
    assert sha(run/'teacher_audit.json') == m['teacher_audit_sha256']
    assert [m['stages'][k]['completed_fits'] for k in ['smoke', 'replay', 'full']] == [2, 2, 72]
    ts = read(run/'tasks.json')
    by_id = {t['task_id']: t for t in ts}
    targets = np.load(run/'teacher_targets.npz')
    archive = read(run/'archived_conditions.json')
    max_hard = max_soft = peak = 0.
    checkpoints = lossrows = 0
    outputs = {}
    for stage in ['smoke', 'replay', 'full']:
        rr = rows(run/(stage+'_conditions.jsonl'))
        assert len(rr) == m['stages'][stage]['completed_fits'] and m['stages'][stage]['status'] == 'completed'
        for r in rr:
            t = by_id[r['task_id']]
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
            checkpoints += 1
            trace = read(run/r['trajectory'])
            steps = 4 if stage == 'smoke' else 100
            assert r['steps'] == trace['CoOp_update_steps'] == len(trace['trajectory']) == steps
            assert trace['soft_target_weight'] == .5
            assert len(trace['actual_lora_optimizer_steps']) == 144 and set(trace['actual_lora_optimizer_steps'].values()) == {steps}
            q = targets[t['task_id']+'__'+r['condition']].astype(np.float32).astype(float)
            rng = np.random.RandomState(t['optimizer_seed'])
            for j, step in enumerate(trace['trajectory']):
                order = rng.permutation(25)
                assert step['step'] == j and step['support_permutation'] == order.tolist()
                z = np.array(step['training_logits'], float)
                z -= z.max(1, keepdims=True)
                lp = z-np.log(np.exp(z).sum(1, keepdims=True))
                hard = -lp[np.arange(25), order//5].mean()
                soft = -np.sum(q[order]*lp)/25
                max_hard = max(max_hard, abs(hard-step['hardCE']))
                max_soft = max(max_soft, abs(soft-step['softCE']))
                assert abs(hard-step['hardCE']) < .005 and abs(soft-step['softCE']) < 3e-6
                assert abs(step['loss']-(step['hardCE']+step['softCE'])/2) < 3e-6
                lossrows += 25
            with np.load(run/r['output']) as z:
                assert z['logits'].shape == (25 if stage == 'smoke' else 100, 5)
                assert z['F'].shape == (25 if stage == 'smoke' else 100, 512)
                assert np.isfinite(z['logits']).all() and np.isfinite(z['F']).all()
                if stage == 'replay':
                    old = archive[t['task_id']+'__NORM_full']
                    prev = torch.load(ROOT/cfg['source_run']/old['adapters'], map_location='cpu', weights_only=True)
                    for name in cp['trained']:
                        torch.testing.assert_close(cp['trained'][name], prev['trained'][name], atol=0, rtol=0)
                    with np.load(ROOT/cfg['source_run']/old['output']) as prev:
                        np.testing.assert_array_equal(z['logits'], prev['logits'])
                        np.testing.assert_array_equal(z['F'], prev['F'])
                if stage == 'full':
                    outputs[t['task_id']] = z['logits'][25:].astype(float)
            peak = max(peak, r['peak_GPU_reserved_bytes'])
    old = read(run/'score_inputs.json')
    records = {r['task_id']: r for r in read(run/'score_records.json')}
    episodes = read(run/'episodes.json')
    truth = np.repeat(np.arange(5), 15)
    computed = []
    for t, episode in zip(ts, episodes):
        tid = t['task_id']
        assert tid == episode['task_id']
        with np.load(ROOT/cfg['binding_run']/old[tid]['path']) as z:
            scores = {k: z[k].astype(float) for k in z.files}
        scores['RAW_flat_rowshuffle'] = outputs[tid]
        scores['J_plus_RAW_flat_rowshuffle'] = (scalar_norm(scores['native'])+scalar_norm(outputs[tid]))/2
        assert sha(run/records[tid]['path']) == records[tid]['sha256']
        with np.load(run/records[tid]['path']) as z:
            for c, v in scores.items():
                np.testing.assert_allclose(v, z[c], atol=1e-14, rtol=0)
                np.testing.assert_array_equal(v.argmax(1), z[c].argmax(1))
        cc = {c: v.argmax(1) == truth for c, v in scores.items()}
        for c, v in cc.items():
            assert int(v.sum()) == episode['correct'][c]
            assert int(np.sum(v & ~cc['native'])) == episode['rescued'][c]
            assert int(np.sum(~v & cc['native'])) == episode['broken'][c]
        computed.append(dict(dataset=t['dataset'], correct={c: int(v.sum()) for c, v in cc.items()}))
    s = read(run/'summary.json')
    arrays = {c: np.array([[e['correct'][c] for e in computed if e['dataset'] == d] for d in cfg['datasets']], float) for c in computed[0]['correct']}
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(8000, 4, 18))
    def verify(v, ref):
        boot = np.zeros(8000)
        for j in range(4):
            boot += v[j][draws[:, j]].sum(1)/72*100/75
        alpha = (1-ref['interval_level'])/2
        np.testing.assert_allclose(ref['mean_pp'], v.mean()*100/75, atol=1e-12, rtol=0)
        np.testing.assert_allclose(ref['CI_pp'], np.quantile(boot, [alpha, 1-alpha]), atol=1e-12, rtol=0)
        for j, d in enumerate(cfg['datasets']):
            np.testing.assert_allclose(ref['by_dataset_pp'][d], v[j].mean()*100/75, atol=1e-12, rtol=0)
    for c, v in arrays.items():
        verify(v, s['accuracy'][c])
        if c != 'native':
            verify(v-arrays['native'], s['versus_native'][c])
    for kind in ['primary', 'secondary']:
        for key, terms in cfg['statistics'][kind].items():
            contrast = sum(coef*arrays[c] for c, coef in terms.items())
            verify(contrast, s[kind][key])
            if kind == 'primary':
                ref = s['equivalence'][key]
                verify(contrast, ref)
                margin = cfg['statistics']['equivalence_margin_pp']
                assert ref['within_prespecified_margin'] == (ref['CI_pp'][0] > -margin and ref['CI_pp'][1] < margin)
    gpu = sum(m['stages'][k]['elapsed_seconds'] for k in ['smoke', 'replay', 'full'])
    assert gpu <= cfg['budget']['GPU_total_seconds_including_smoke'] and peak <= cfg['budget']['GPU_memory_GiB']*1024**3
    assert m['GPU_execution_environment']['PYTORCH_CUDA_ALLOC_CONF'] == 'expandable_segments:True'
    seconds = time.monotonic()-started
    cpu = seconds+m['CPU_prepare_seconds']+m['CPU_summary_seconds']+read(run/'teacher_audit.json')['CPU_seconds']
    assert cpu <= cfg['budget']['CPU_total_seconds']
    result = dict(status='passed', tasks=72, checkpoints=checkpoints, support_loss_rows=lossrows,
        max_FP16_hardCE_error=max_hard, max_FP32_softCE_error=max_soft,
        NORM100step_replays_bitexact=True, scalar_fusions_and_factorial_statistics_replayed=True,
        GPU_seconds=gpu, peak_GPU_reserved_GiB=peak/1024**3, CPU_audit_seconds=seconds, CPU_total_seconds=cpu,
        command=[sys.executable, *sys.argv], auditor_sha256=sha(__file__),
        scope='One newSCcell withthreecacheddevelopmentcells. Finite-traininginteraction,not puresemanticmediation or a fullsecond72neuralreproduction.')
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
    audit(args.run.resolve(), args.preflight)
