"""Independent QR reconstruction of the observation-span diagnostic; no training."""
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from response_target_qualification import ROOT, read, write, sha, npdata


def prob(z):
    v = np.exp(z-z.max(-1, keepdims=True))
    return v/v.sum(-1, keepdims=True)


def ranked(p, native):
    out = np.empty_like(p)
    for i in range(len(p)):
        out[i, np.argsort(-native[i], kind='stable')] = np.sort(p[i])[::-1]
    return out


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic()
    cfg = read(ROOT/'experiments/configs/teacher_constraint_span.json')
    parent, teacher = ROOT/cfg['actual_training_parent'], ROOT/cfg['teacher_cache']
    side = ROOT/cfg['accessibility_run']/'constraint_span'
    assert not (side/'independent_QR_audit.json').exists()
    shutil.copy2(__file__, side/'independent_QR_audit_source.py')
    registration = read(side/'registration.json')
    for path, digest in registration['parent_hashes'].items():
        assert sha(Path(path)) == digest, path
    for path, digest in registration['source_hashes'].items():
        assert sha(ROOT/path) == digest, path
    saved = npdata(side/'predictions.npz')
    targets, source = npdata(parent/'targets.npz'), npdata(parent/'scores.npz')
    tasks, splits = read(parent/'tasks.json'), read(parent/'splits.json')
    inputs = {r['task_id']: r for r in read(teacher/'inputs.json')}
    rows, max_error, identities, scalar_events = [], 0., 0, 0
    for task in tasks:
        tid = task['task_id']
        h = npdata(teacher/inputs[tid]['head_path'])
        x = h['V'].astype(np.float64)
        x /= np.sqrt(np.sum(x*x, axis=1, keepdims=True))
        u, e = np.array(splits[tid]['U40']), np.array(splits[tid]['E'])
        original, projected = [], {c: [] for c in cfg['conditions']}
        for f in range(5):
            w = 4*h['w'][f]/h['scale'][f]
            a = w-w.mean(1, keepdims=True)
            b = .8-4*h['mu'][f]@h['w'][f]/h['scale'][f]
            b -= b.mean()
            original.append(prob(x@a+b))
            for name in cfg['conditions']:
                ids = list(u)
                if name == 'actual_fold_S5_plus_U40': ids += list(range(f, 25, 5))
                if name == 'all_S25_plus_U40': ids += list(range(25))
                mu = x[ids].mean(0)
                # Full row rank except the centering dependency, checked separately by SVD.
                q, r = np.linalg.qr((x[ids[:-1]]-mu).T, mode='reduced')
                assert np.min(np.abs(np.diag(r))) > 1e-8
                w_min = q@(q.T@a)
                assert np.linalg.norm(w_min) <= np.linalg.norm(a)*(1+1e-12)
                np.testing.assert_allclose(q.T@(a-w_min), 0, atol=2e-12, rtol=0)
                z = x@w_min + b + mu@(a-w_min)
                p = prob(z)
                np.testing.assert_allclose(p[ids], original[-1][ids], atol=2e-12, rtol=0)
                projected[name].append(p)
                identities += 1
        original = np.stack(original)
        full = original.mean(0)
        truth = np.r_[np.arange(25)//5, np.arange(75)//15]
        base = full[e].argmax(1)
        changes = {}
        for name, folds in projected.items():
            folds = np.stack(folds)
            p = folds.mean(0)
            err = float(np.abs(p-saved[tid+'__'+name]).max())
            max_error = max(max_error, err)
            assert err < 2e-12
            if name == 'actual_fold_S5_plus_U40':
                sp = folds[np.arange(25)%5, np.arange(25)]
                np.testing.assert_array_equal(sp.astype('float32'), targets[tid+'__point_q'].astype('float32'))
                np.testing.assert_array_equal(p[u].astype('float32'), targets[tid+'__teacher_reference'][u].astype('float32'))
                np.testing.assert_array_equal(ranked(p[u], source[tid+'__native'][u]).astype('float32'), targets[tid+'__native_rank_teacher_confidence'][u].astype('float32'))
            if name == 'all_S25_plus_U40': assert np.abs(p-full).max() < 1e-11
            pred = p[e].argmax(1)
            changes[name] = dict(top1_changes=int((pred != base).sum()),
                full_correct_projection_wrong=int(((base == truth[e]) & (pred != truth[e])).sum()),
                full_wrong_projection_correct=int(((base != truth[e]) & (pred == truth[e])).sum()),
                both_wrong_different=int(((pred != base) & (base != truth[e]) & (pred != truth[e])).sum()),
                E_correct=int((pred == truth[e]).sum()))
            scalar_events += len(e)
        rows.append(dict(task_id=tid, dataset=task['dataset'], changes=changes))
    audit = dict(status='passed', independent_construction='Reduced QR after dropping the centering-dependent observation; primary used SVD.',
        audit_after_primary_outcomes=True, full_source_hashes_verified=True,
        affine_identities=identities, classification_scalar_events=scalar_events,
        prediction_max_error=max_error, all_actual_training_arms_targets_bitexact_float32=True,
        all_support_span_identity=True, E_never_used_for_projector=True,
        minimum_weight_norm_interpolant=True,
        scope='Minimum norm is in privileged teacher-feature affine coordinates, not actual CoOp/LoRA parameter coordinates. No actual-student attribution.',
        CPU_seconds=time.monotonic()-start, source_sha256=sha(Path(__file__)), episodes=rows)
    write(side/'independent_QR_audit.json', audit)
    print(json.dumps(audit), flush=True)


if __name__ == '__main__': main()
