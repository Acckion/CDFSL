"""CPU algebra checks of printed LDKA objectives; no model or dataset fit."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('30s algebra cap')))
    signal.alarm(30)
    started = time.monotonic()
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(20261106)
    rows = []
    for dim in [3, 5, 7]:
        z = torch.randn(dim, generator=generator, dtype=torch.float64, requires_grad=True)
        target = torch.randn(dim, generator=generator, dtype=torch.float64)
        discrepancy = (z-target).square().sum()
        grad = torch.autograd.grad(discrepancy, z, create_graph=True)[0]
        penalty = grad.square().sum()
        hessian = torch.autograd.functional.hessian(lambda x: (x-target).square().sum(), z)
        torch.testing.assert_close(penalty, 4*discrepancy, atol=1e-13, rtol=0)
        torch.testing.assert_close(hessian, 2*torch.eye(dim, dtype=z.dtype), atol=1e-13, rtol=0)
        weight = torch.randn((dim, 4), generator=generator, dtype=z.dtype, requires_grad=True)
        x = torch.randn(4, generator=generator, dtype=z.dtype)
        response = torch.tanh(weight @ x)
        loss = (response-target).square().sum()
        g = torch.autograd.grad(loss, response, create_graph=True)[0]
        gp = torch.autograd.grad(g.square().sum(), weight, retain_graph=True)[0]
        reference = 4*torch.autograd.grad(loss, weight)[0]
        torch.testing.assert_close(gp, reference, atol=1e-12, rtol=0)
        rows.append(dict(dimension=dim, gradient_norm_penalty_over_MSE=float((penalty/discrepancy).detach()),
            Hessian_squared_Frobenius=float(hessian.square().sum()),
            nonlinear_parameter_gradient_max_error=float((gp-reference).abs().max())))
    # v = e_y-e_c changes the actual class gap by twice its path coordinate.
    z = torch.tensor([1., 1., 0.], dtype=torch.float64)
    v = torch.tensor([1., -1., 0.], dtype=z.dtype)
    ce = lambda x: torch.logsumexp(x, 0)-x[0]
    h = torch.autograd.functional.hessian(ce, z)
    p = z.softmax(0)
    paper_value = p[0]+p[1]-(p[0]-p[1]).square()
    path_value = v @ h @ v
    gap_value = (v/2) @ h @ (v/2)
    torch.testing.assert_close(path_value, paper_value, atol=1e-14, rtol=0)
    torch.testing.assert_close(gap_value, paper_value/4, atol=1e-14, rtol=0)
    output = dict(status='passed_printed_objective_algebra', UTC=datetime.now(timezone.utc).isoformat(),
        paper='https://proceedings.mlr.press/v306/zhang26jo.html',
        paper_pdf_sha256='c1a40919fa3fb48cee9ed9e8c8156f0f32f689a99502618b54cc73f54055f0a6',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source='Equations 15-17 and Appendix C.11 Algorithm 2; formula pages visually checked.',
        rows=rows, margin_direction_path_curvature=float(path_value),
        actual_gap_coordinate_curvature=float(gap_value),
        interpretation=['For the printed unnormalized squared discrepancy with frozen teacher, Algorithm 2 is exactly four times the original discrepancy, including nonlinear parameter gradients.',
                        'Literal feature Hessian in Eq16 is 2I; its squared Frobenius norm is constant at fixed dimension. This does not establish what uninspected released code computes.',
                        'Uniform mean reductions change constant factors, not the identity of the objectives. No claim about data-dependent weighting or another unstated implementation.',
                        'The displayed CE expression is a valid directional Hessian along e_y-e_c; differentiating with respect to the actual gap while holding the pair mean fixed gives one quarter of that value.',
                        'Neither identity refutes the complete method benchmark. They prevent treating these written terms as evidence for a new, independently controlled curvature mechanism.'],
        CPU_seconds=time.monotonic()-started, CPU_cap_seconds=30, GPU_seconds=0,
        new_fits=0, dataset_inputs=0, goal_complete=False)
    path = ROOT/'experiments/results/ldka_objective_scope_audit_20261024.json'
    assert not path.exists()
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(output, ensure_ascii=False))


if __name__ == '__main__':
    main()
