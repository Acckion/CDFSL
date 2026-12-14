"""Recompute pairwise capacity certificates using Torch and a new union basis."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal
import sys
import time


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    run = ap.parse_args().run.resolve()
    started = time.monotonic()
    def stop(*_):
        raise TimeoutError('30second reachability independent audit budget')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, 30)
    import numpy as np
    import torch
    torch.set_num_threads(2)
    assert not (run / 'reachability_audit.json').exists()
    shutil.copy2(__file__, run / Path(__file__).name)
    result = json.loads((run / 'reachability.json').read_text())
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((run / 'support_orientation_finite.json').read_text())
    source = root / cfg['source_run']
    rr = {x['task_id']: x for x in map(json.loads, (source / 'full_tasks.jsonl').read_text().splitlines())}
    assert sha(run / 'locked_heads.npz') == result['immutable_heads_sha256']
    assert sha(run / 'reachability_arrays.npz') == result['arrays_sha256']
    assert sha(run / 'audit.json') == result['parent_audit_sha256']
    maximum_radius_difference = 0.
    minimum_distance_to_certificate_boundary = float('inf')
    with np.load(run / 'locked_heads.npz') as h, np.load(run / 'query_scores.npz') as z, np.load(run / 'reachability_arrays.npz') as arrays:
        for rec in result['per_episode']:
            tid = rec['task_id']
            assert sha(rr[tid]['raw_features']) == rr[tid]['raw_features_sha256']
            with np.load(rr[tid]['raw_features']) as fz:
                f = torch.from_numpy(fz['Ft'][25:].astype(float))
            f = torch.nn.functional.normalize(f, dim=1)
            s, t, t0 = [torch.from_numpy(h[tid + '__' + n]) for n in ['S', 'smooth_baseline', 'initial_reference']]
            v = torch.linalg.qr(s.T, mode='reduced').Q
            off = lambda x: x - x @ v @ v.T
            a, b = off(t - t.mean(0)), off(t0 - t0.mean(0))
            # Rebuild the union from inputs; do not use stored E to compute radii.
            both = torch.cat([a, b], dim=0)
            _, sig, vh = torch.linalg.svd(both, full_matrices=False)
            rank = min(8, int((sig > max(both.shape) * torch.finfo(torch.float64).eps * sig[0]).sum()))
            e = vh[:rank].T
            fn, tn = off(f), off(t)
            pair = torch.linalg.vector_norm(tn[:, None] - tn[None, :], dim=-1)
            span = 4 * (f @ v) @ (t @ v).T
            sp = span[:, :, None] - span[:, None, :]
            pred = torch.from_numpy(z[tid + '__smooth_baseline'].argmax(1))
            truth = torch.arange(75) // 15
            ii = torch.arange(75)
            for name, qnorm in [('union', torch.linalg.vector_norm(f @ e, dim=1)), ('full_null', torch.linalg.vector_norm(fn, dim=1))]:
                radius = 4 * qnorm[:, None, None] * pair[None]
                err = float(torch.max(torch.abs(radius - torch.from_numpy(arrays[tid + '__' + name + '_pair_radius']))))
                maximum_radius_difference = max(maximum_radius_difference, err)
                assert err < 1e-10
                low, high = sp - radius, sp + radius
                low = low[ii, pred].clone()
                high = high[ii, truth].clone()
                low[ii, pred], high[ii, truth] = float('inf'), float('inf')
                fixed = low.min(1).values > 1e-9
                impossible = high.min(1).values < -1e-9
                boundary = min(float(torch.min(torch.abs(low))), float(torch.min(torch.abs(high))))
                minimum_distance_to_certificate_boundary = min(minimum_distance_to_certificate_boundary, boundary)
                assert boundary > 1e-8, 'A numerical boundary needs conservative handling'
                np.testing.assert_array_equal(fixed.numpy(), arrays[tid + '__' + name + '_winner_fixed'])
                np.testing.assert_array_equal(impossible.numpy(), arrays[tid + '__' + name + '_truth_impossible'])
                wrong = pred != truth
                counts = dict(winner_fixed_under_entire_family=int(fixed.sum()), wrong_winner_fixed_under_entire_family=int((fixed & wrong).sum()),
                              errors_impossible_to_correct_by_pairwise_certificate=int((impossible & wrong).sum()),
                              potentially_correctable_errors_UPPER_BOUND=int((~impossible & wrong).sum()))
                assert counts == rec[name]
    seconds = time.monotonic() - started
    total = result['total_chain_CPU_wall_seconds'] + seconds
    assert total < cfg['budget']['CPU_total_wall_seconds']
    audit = dict(status='passed', method='Torch64 QR and freshly reconstructed class-centered residual union; independent pair certificates/counts',
                 maximum_radius_difference=maximum_radius_difference, minimum_distance_to_certificate_boundary=minimum_distance_to_certificate_boundary,
                 parent_reachability_sha256=sha(run / 'reachability.json'), code_sha256=sha(__file__), CPU_wall_seconds=seconds,
                 total_chain_CPU_wall_seconds_including_this_audit=total, GPU_seconds=0, new_fits=0, command=[sys.executable, *sys.argv],
                 scope='Post-outcome explanatory upper bounds on this finite classifier family. Not achieved oracle accuracy, a feasible selector, or confirmation on fresh tasks.')
    (run / 'reachability_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
