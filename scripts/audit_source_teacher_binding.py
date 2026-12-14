"""Source target-factor audit only; no model forward or learner is evaluated."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/source_teacher_binding_audit.json'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def quantiles(x):
    return np.quantile(x, [0, .1, .5, .9, 1]).tolist()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic()
    cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('90s CPU cap')))
    signal.alarm(cfg['budget']['CPU_seconds'])
    parent = ROOT / cfg['source_run']
    reg = read(parent / 'registration.json')
    assert read(parent / 'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    assert sha(parent / 'source_schedule.npz') == reg['manifest_hashes']['source_schedule.npz']
    run = ROOT / 'experiments/runs' / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_teacher_binding_audit')
    run.mkdir()
    inputs = [CONFIG, Path(__file__).resolve(), parent / 'registration.json',
              parent / 'source_schedule.npz', ROOT / cfg['previous_reading'],
              ROOT / cfg['old_different_factorial']]
    registration = dict(status='registered_before_target_factor_statistics',
        UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
        input_sha256={str(p): sha(p) for p in inputs},
        command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        GPU_seconds=0, new_fits=0, new_method_claim=False, goal_complete=False)
    write(run / 'registration.json', registration)
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    (run / 'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=ROOT))
    with np.load(parent / 'source_schedule.npz') as z:
        direction = z['teacher_directions'].astype(np.float64)
        permutation = z['permutations'].copy()
        image_indices = z['indices'].copy()
    assert direction.shape == (512, 25, 5) and permutation.shape == (512, 25)
    y = np.tile(np.repeat(np.arange(5), 5), (512, 1))
    assert np.array_equal(np.take_along_axis(y, permutation, 1), y)
    assert np.all(permutation != np.arange(25)[None])
    q = softmax(cfg['score_scale'] * direction)
    shuffled = np.take_along_axis(q, permutation[..., None], axis=1)
    mask = np.eye(5)[y]
    a = (q * mask).sum(-1, keepdims=True)
    r = q * (1 - mask) / (1 - a)
    ap = np.take_along_axis(a, permutation[..., None], axis=1)
    rp = np.take_along_axis(r, permutation[..., None], axis=1)
    qs = {
        'C_original_R_original': a * mask + (1-a) * r,
        'C_original_R_shuffled': a * mask + (1-a) * rp,
        'C_shuffled_R_original': ap * mask + (1-ap) * r,
        'C_shuffled_R_shuffled': ap * mask + (1-ap) * rp,
    }
    np.testing.assert_allclose(qs['C_original_R_original'], q, atol=3e-16, rtol=0)
    np.testing.assert_allclose(qs['C_shuffled_R_shuffled'], shuffled, atol=3e-16, rtol=0)
    summaries = {}
    max_attachment_error = 0.
    for condition, target in qs.items():
        ca = ap if condition.startswith('C_shuffled') else a
        cr = rp if condition.endswith('R_shuffled') else r
        np.testing.assert_allclose(target.sum(-1), 1, atol=1e-14, rtol=0)
        assert np.all(target > 0)
        actual_a = (target * mask).sum(-1, keepdims=True)
        actual_r = target * (1-mask) / (1-actual_a)
        max_attachment_error = max(max_attachment_error, float(abs(actual_a-ca).max()),
                                   float(abs(actual_r-cr).max()))
        np.testing.assert_allclose(actual_a, ca, atol=1e-14, rtol=0)
        np.testing.assert_allclose(actual_r, cr, atol=1e-14, rtol=0)
        for factor, ref in [(actual_a, a), (actual_r, r)]:
            # Same-class donors preserve every factor-vector multiset.
            for step in range(512):
                for c in range(5):
                    sl = slice(5*c, 5*c+5)
                    aa = sorted(map(tuple, factor[step, sl]))
                    bb = sorted(map(tuple, ref[step, sl]))
                    np.testing.assert_allclose(aa, bb, atol=1e-14, rtol=0)
        mixture = (target + mask) / 2
        assert np.array_equal(mixture.argmax(-1), y)
        logq = np.log(target)
        logq -= logq.mean(-1, keepdims=True)
        summaries[condition] = dict(
            true_class_probability_quantiles=quantiles(actual_a),
            entropy_mean=float(-(target*np.log(target)).sum(-1).mean()),
            entropy_quantiles=quantiles(-(target*np.log(target)).sum(-1)),
            centered_log_probability_norm_quantiles=quantiles(np.linalg.norm(logq, axis=-1)),
            count_log_norm_differs_from4_at1e5=int((abs(np.linalg.norm(logq, axis=-1)-4)>1e-5).sum()),
            mean_L1_difference_from_real=float(abs(target-q).sum(-1).mean()),
            teacher_top1_errors=int((target.argmax(-1)!=y).sum()),
            equal_CE_KL_mixture_classranking_errors=0,
        )
    oo, os_, so, ss = [qs[k] for k in cfg['conditions']]
    interaction = oo - os_ - so + ss
    np.testing.assert_allclose(interaction, (a-ap)*(rp-r), atol=5e-16, rtol=0)
    confidence = .5*((oo-so)+(os_-ss))
    relation = .5*((oo-os_)+(so-ss))
    np.testing.assert_allclose(confidence+relation, oo-ss, atol=5e-16, rtol=0)
    # A scalar identity check is an algebra audit, not a classification model/test.
    rng = np.random.default_rng(20261114)
    p = softmax(rng.normal(size=q.shape))
    joint_ce = -(interaction*np.log(p)).sum(-1)
    factorial_ce = (-(oo*np.log(p)).sum(-1) + (os_*np.log(p)).sum(-1)
                    + (so*np.log(p)).sum(-1) - (ss*np.log(p)).sum(-1))
    np.testing.assert_allclose(joint_ce, factorial_ce, atol=3e-15, rtol=0)
    np.savez_compressed(run / 'factor_targets.npz', **qs, source_image_indices=image_indices,
                        permutations=permutation)
    result = dict(status='completed_source_target_binding_manipulation_audit',
        UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
        source_steps=512, source_query_allocations=12800, summary=summaries,
        factor_attachment_max_error=max_attachment_error,
        full_shuffle_true_mass_absolute_change_quantiles=quantiles(abs(a-ap)),
        full_shuffle_conditional_non_target_L1_change_quantiles=quantiles(abs(r-rp).sum(-1)),
        interaction_L2_quantiles=quantiles(np.linalg.norm(interaction, axis=-1)),
        symmetrized_target_difference_squared_components=dict(
            confidence=float(np.square(confidence).sum(-1).mean()),
            relation=float(np.square(relation).sum(-1).mean()),
            twice_cross_term=float((2*confidence*relation).sum(-1).mean()),
            total=float(np.square(oo-ss).sum(-1).mean())),
        fixed_state_softCE_factorial_identity_max_error=float(abs(joint_ce-factorial_ce).max()),
        target_sha256=sha(run/'factor_targets.npz'),
        interpretations=[
            'The two hybrid targets manipulate the intended factors in probability space.',
            'They do not preserve the fixed norm of the original teacher logits. That limitation must accompany any later finite control.',
            'Neither target discrepancy nor this fixed-state loss identity identifies finite AdamW behavior or a useful acquired rule.',
            'Existing target-domain uniform-tail factorial is a different intervention;no novelty claim for this source control.',
        ],
        CPU_seconds=time.monotonic()-start, GPU_seconds=0, new_fits=0,
        validation_outcomes_opened=False, target_inputs_opened=False,
        new_method_claim=False, major_progress_claim=False, goal_complete=False)
    write(run/'result.json', result)
    write(ROOT/'experiments/results/source_teacher_binding_audit_20261024.json', result)
    signal.alarm(0)
    print(json.dumps(dict(run=result['run'], summary=summaries,
        interaction_L2_quantiles=result['interaction_L2_quantiles'],
        factor_attachment_max_error=max_attachment_error, CPU_seconds=result['CPU_seconds'],
        no_new_training=True), ensure_ascii=False))


if __name__ == '__main__':
    main()
