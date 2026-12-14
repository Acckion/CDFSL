"""Known Z-score KL, isolated to the unchanged trainer's U auxiliary loss."""
import types

import torch
import torch.nn.functional as F

import compare_adaptation as base
import response_native_anchor as original
from evidence_response_intervention import functional_evaluation


def standardize(x):
    centered = x - x.mean(1, keepdim=True)
    sigma = centered.square().mean(1, keepdim=True).sqrt()
    assert torch.isfinite(sigma).all() and torch.all(sigma > 0), 'Zero/nonfinite class variance'
    return centered / sigma


class LossNamespace:
    def __init__(self, normalized):
        self.normalized = normalized
        self.calls = 0

    def __getattr__(self, name):
        return getattr(F, name)

    def kl_div(self, logp, target, reduction='batchmean', **kwargs):
        assert reduction == 'batchmean' and not kwargs
        assert logp.shape == target.shape and target.shape[1] == 5
        assert not target.requires_grad and torch.all(target > 0)
        self.calls += 1
        if self.normalized:
            logp = standardize(logp).log_softmax(1)
        return F.kl_div(logp, target, reduction=reduction)


def output_gradient(logits, target):
    # Include log_softmax's Jacobian, including floating-point row-sum error.
    ell = logits.log_softmax(1)
    centered = ell - ell.mean(1, keepdim=True)
    sigma = centered.square().mean(1, keepdim=True).sqrt()
    assert torch.all(sigma > 0)
    y = centered / sigma
    gy = (y.softmax(1) * target.sum(1, keepdim=True) - target) / len(target)
    gl = (gy - gy.mean(1, keepdim=True) - y * (gy * y).mean(1, keepdim=True)) / sigma
    return gl - ell.exp() * gl.sum(1, keepdim=True)


class MethodFacade:
    def __init__(self, stage):
        assert stage in ['smoke', 'replay', 'full']
        self.normalized = stage != 'replay'
        self.stage = stage

    def train(self, *args, **kwargs):
        scope = LossNamespace(self.normalized)
        fn = types.FunctionType(original.train.__code__, {**original.train.__globals__, 'F': scope},
                                name=original.train.__name__, argdefs=original.train.__defaults__,
                                closure=original.train.__closure__)
        assert fn.__code__ is original.train.__code__
        result = fn(*args, **kwargs)
        result['standardized_loss_dispatch'] = dict(
            stage=self.stage, normalized=self.normalized, calls=scope.calls,
            original_training_code_object_unchanged=True,
            global_torch_functional_unmodified=F.kl_div is original.F.kl_div,
            scope='Only U auxiliary KL; S point objective is unchanged; base temperature1')
        return result

    def technical_anchor_check(self, model, params, views, target):
        assert self.normalized
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        ps = [p for p in model.parameters() if p.requires_grad]
        assert len(names) == len(ps) == 145
        q = torch.as_tensor(target, dtype=torch.float32, device=views.device)
        with functional_evaluation(model, params) as forward:
            z = forward(views[:, 0])
            loss = LossNamespace(True).kl_div(z.float().log_softmax(1), q)
            automatic = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
            manual = output_gradient(z.detach().float(), q)
            chain = torch.autograd.grad(z, ps, grad_outputs=manual.to(z.dtype), allow_unused=True)
        numerator = denominator = 0.
        groups = dict(coop=0., visual_lora=0., text_lora=0.)
        for name, a, b in zip(names, automatic, chain):
            assert (a is None) == (b is None)
            if a is None:
                continue
            numerator += float((a.double() - b.double()).square().sum())
            denominator += float(a.double().square().sum())
            group = 'coop' if base.adaptation_group(name) == 'coop' else (
                'visual_lora' if name.startswith('image_encoder.') else 'text_lora')
            groups[group] += float(a.double().square().sum())
        relative = (numerator / max(denominator, 1e-30)) ** .5
        assert relative < .01 and all(v > 0 for v in groups.values())
        return dict(status='passed', automatic_vs_manual_output_chain_relative_error=relative,
                    parameter_gradient_squared_norms=groups,
                    scope='Technical VJP identity; not gradient matching or evidence of finite utility')


def cpu_smoke():
    generator = torch.Generator().manual_seed(20261022)
    maximum = invariance = radial = 0.
    checks = 0
    for dtype in [torch.float64, torch.float32]:
        z = torch.randn(7, 5, generator=generator, dtype=dtype, requires_grad=True)
        q = torch.randn(7, 5, generator=generator, dtype=dtype).softmax(1)
        loss = LossNamespace(True).kl_div(z.log_softmax(1), q)
        got = torch.autograd.grad(loss, z, retain_graph=True)[0]
        expected = output_gradient(z.detach(), q)
        error = float((got - expected).abs().max())
        maximum = max(maximum, error)
        assert error < (1e-12 if dtype == torch.float64 else 2e-6)
        r = float((got * (z.detach() - z.detach().mean(1, keepdim=True))).sum(1).abs().max())
        radial = max(radial, r)
        assert r < (1e-12 if dtype == torch.float64 else 2e-6)
        for scale in [.5, 2.]:
            shifted = scale * z + 3.7
            other = LossNamespace(True).kl_div(shifted.log_softmax(1), q)
            error = abs(float((loss - other).detach()))
            invariance = max(invariance, error)
            assert error < (1e-12 if dtype == torch.float64 else 2e-6)
            checks += 1
        a = LossNamespace(False).kl_div(z.log_softmax(1), q)
        b = F.kl_div(z.log_softmax(1), q, reduction='batchmean')
        assert torch.equal(a, b)
        assert torch.equal(torch.autograd.grad(a, z, retain_graph=True)[0],
                           torch.autograd.grad(b, z, retain_graph=True)[0])
    return dict(status='passed', FP64_and_FP32_analytic_gradient=True,
                max_output_gradient_error=maximum, positive_scale_and_shift_checks=checks,
                max_invariance_error=invariance, max_radial_inner_product=radial,
                raw_loss_and_gradient_bitexact=True, global_torch_functional_unmodified=True)
