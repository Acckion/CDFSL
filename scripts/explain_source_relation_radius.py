"""Posthoc explanation of archived source feasibility masks; no model/readout fit."""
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


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('10s cached-data explanation cap')))
    signal.setitimer(signal.ITIMER_REAL, 10)
    started = time.monotonic()
    parent = ROOT / 'experiments/runs/20261024T172712_205034Z_source_relation_preserving_repair_control'
    geom = parent / 'normalized_role_geometry_audit'
    reg = json.loads((geom / 'registration.json').read_text())
    targets = next(ROOT / p for p in reg['input_and_code_sha256'] if p.endswith('conditional_control_targets.npz'))
    assert hashlib.sha256(targets.read_bytes()).hexdigest() == reg['input_and_code_sha256'][str(targets.relative_to(ROOT))]
    out = ROOT / 'experiments/results/source_relation_radius_explanation_20261025.json'
    assert not out.exists()
    with np.load(targets) as z:
        q = z['original'].reshape(-1, 5)
    with np.load(geom / 'source_feasibility_masks.npz') as z:
        feasible = z['correct_classification_feasible'].copy()
        archived_wrong = z['source_wrong'].copy()
    y = np.tile(np.arange(5).repeat(5), 512)
    rows = np.arange(len(y))
    wrong = q.argmax(-1) != y
    np.testing.assert_array_equal(wrong, archived_wrong)
    assert wrong.sum() == 382
    logits = np.log(q)
    logits -= logits.mean(-1, keepdims=True)
    t = logits[rows, y]
    non_target = ~np.eye(5, dtype=bool)[y]
    delta = logits[non_target].reshape(-1, 4) + t[:, None] / 4
    # Use each cached row's actual radius to avoid treating FP32 teacher norm
    # roundoff as an exact norm-four target. Its error cases must agree with
    # the earlier strict norm-four feasibility audit.
    radius_sq = np.square(logits).sum(-1)
    positive_t = np.sqrt(np.maximum(radius_sq - np.square(delta).sum(-1), 0) * 4 / 5)
    branch_error = float(np.max(np.abs(positive_t - np.abs(t))))
    assert branch_error < 1e-9
    best_gap = 1.25 * positive_t - delta.max(-1)
    np.testing.assert_array_equal(best_gap[wrong] > 0, feasible[wrong])
    sign_groups = {'positive': t > 1e-6, 'negative': t < -1e-6, 'near_zero': np.abs(t) <= 1e-6}
    counts = {n: dict(source_errors=int((wrong & m).sum()),
                     feasible_correction=int((wrong & m & feasible).sum()),
                     incompatible=int((wrong & m & ~feasible).sum())) for n, m in sign_groups.items()}
    assert sum(v['source_errors'] for v in counts.values()) == 382
    assert counts['positive']['feasible_correction'] == 0
    paths = [targets, geom / 'registration.json', geom / 'source_feasibility_masks.npz', Path(__file__).resolve()]
    result = dict(
        UTC=datetime.now(timezone.utc).isoformat(), posthoc=True,
        status='completed_cached_source_geometry_explanation',
        counts_by_original_true_class_centered_logit_sign=counts,
        positive_branch_absolute_logit_error=branch_error,
        algebra='At fixed conditional non-target probabilities and radius, true-class centered logit has only the two values +/-|t|. If an erroneous teacher already has t>0, it already uses the better branch; changing its sign cannot correct it.',
        interpretation='Positive centered true-class logit means q_y exceeds the geometric mean of the non-target probabilities, not that q_y is the largest probability. Negative t allows a better branch but does not guarantee correction.',
        scope='An explanation of the archived auxiliary norm-four source study. No new normalized-model accuracy, student acquisition, target data or causal claim for new-image losses. This does not reject teacher relations or change the running raw-score control.',
        input_and_code_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
        CPU_cap_seconds=10, CPU_seconds=time.monotonic()-started,
        GPU_seconds=0, new_neural_fits=0, new_readouts=0, new_visual_forwards=0,
        new_method_claim=False, new_theorem_claim=False, major_progress_claim=False, goal_complete=False)
    with out.open('x') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write('\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
