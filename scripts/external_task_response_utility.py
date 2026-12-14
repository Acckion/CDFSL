"""Support-defined teacher and external-only native-value visual VJP; no query data."""
import numpy as np
import torch
from relation_interaction_vjp_exact import native_reference, setup, forward, parameter_hash, flatten


def responses(support, external):
    s = np.asarray(support, dtype=np.float64)
    x = np.asarray(external, dtype=np.float64)
    assert s.shape == (25, 2048) and x.shape == (32, 2048)
    s = s / np.linalg.norm(s, axis=1, keepdims=True)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    mu = s.mean(0)
    scale = np.sqrt(np.mean(np.sum((s - mu)**2, axis=1)))
    assert scale > 0
    a, b = (s - mu) / scale, (x - mu) / scale
    y = np.eye(5)[np.repeat(np.arange(5), 5)] - .2
    coefficient = np.linalg.solve(a @ a.T + .8 * np.eye(25), y)
    scores = b @ a.T @ coefficient + .2
    centered = scores - scores.mean(1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    assert np.all(norms > 1e-12)
    z = 4 * centered / norms
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p, dict(scores=scores, support_mean=mu, support_RMS=np.array(scale), coefficient=coefficient)


def local(raw, text, target):
    x = torch.tensor(np.asarray(raw, dtype=np.float64), requires_grad=True)
    t = torch.tensor(np.asarray(text, dtype=np.float64))
    p = torch.tensor(np.asarray(target, dtype=np.float64))
    z = 4 * (x / x.norm(dim=1, keepdim=True)) @ t.T
    loss = -(p * torch.log_softmax(z, 1)).sum(1).mean()
    g = torch.autograd.grad(loss, x)[0].numpy()
    return float(loss.detach()), g, z.detach().numpy()


def probe(model, params, x, text, targets, smoke):
    assert x.shape == (32, 3, 224, 224)
    reference = native_reference(model, params, x)
    named = setup(model)
    pp = [p for _, p in named]
    before = parameter_hash(model)
    with torch.no_grad():
        raw = np.concatenate([forward(model, params, b).float().cpu().numpy().copy() for b in x.split(5)])
        np.testing.assert_array_equal(raw[:5], forward(model, params, x[:5]).float().cpu().numpy())
    np.testing.assert_array_equal(raw, reference)
    arrays = dict(raw=raw, native_reference_raw=reference, text=text)
    losses, cast_errors, grads, vectors = {}, {}, {}, {k: [] for k in targets}
    for name, target in targets.items():
        loss, g, z = local(raw, text, target)
        cast = (g * 1024).astype(np.float16).astype(np.float64) / 1024
        cast_errors[name] = float(np.linalg.norm(cast - g) / np.linalg.norm(g))
        assert cast_errors[name] <= .002
        grads[name], losses[name] = g, loss
        arrays.update({name + '_target': target, name + '_raw_gradient': g, name + '_logits': z})
    for start in range(0, 32, 5):
        r = forward(model, params, x[start:start + 5])
        np.testing.assert_array_equal(r.detach().float().cpu().numpy(), raw[start:start + 5])
        for i, name in enumerate(targets):
            g = torch.tensor(grads[name][start:start + 5] * 1024, device=x.device, dtype=r.dtype)
            v = torch.autograd.grad(r, pp, grad_outputs=g, retain_graph=i == 0)
            vectors[name].append(flatten(v) / 1024)
            del v, g
        del r
        params.aux_container = {}
    for name in targets:
        batch = np.stack(vectors[name])
        assert batch.shape == (7, 884736) and np.isfinite(batch).all()
        arrays[name + '_batch_gradient'] = batch
        arrays[name + '_parameter_gradient'] = batch.astype(np.float64).sum(0)
    info = {}
    if smoke:
        r = forward(model, params, x[:5])
        rf = r.double()
        t = torch.tensor(text.astype(np.float64), device=x.device)
        p = torch.tensor(targets['paired'][:5], device=x.device)
        z = 4 * (rf / rf.norm(dim=1, keepdim=True)) @ t.T
        loss5 = -1024 * (p * torch.log_softmax(z, 1)).sum(1).mean()
        direct = flatten(torch.autograd.grad(loss5, pp)) / 1024
        rr = r.detach().float().cpu().numpy().copy()
        del r, rf, z, loss5
        params.aux_container = {}
        ll, gg, _ = local(rr, text, targets['paired'][:5])
        r = forward(model, params, x[:5])
        np.testing.assert_array_equal(rr, r.detach().float().cpu().numpy())
        chain = flatten(torch.autograd.grad(r, pp, grad_outputs=torch.tensor(gg * 1024, device=x.device, dtype=r.dtype))) / 1024
        err = float(np.linalg.norm(direct.astype(np.float64) - chain) / np.linalg.norm(direct.astype(np.float64)))
        assert err <= 2e-4
        arrays.update(smoke_raw=rr, smoke_target=targets['paired'][:5], smoke_local_gradient=gg, smoke_direct=direct, smoke_chain=chain)
        info.update(chain_loss=ll, chain_relative_error=err)
        del r
        params.aux_container = {}
    after = parameter_hash(model)
    assert before == after and all(p.grad is None for p in model.parameters())
    info.update(losses=losses, raw_gradient_cast_relative_errors=cast_errors, VJP_loss_scale=1024,
                parameter_hash_before=before, parameter_hash_after=after, parameters_unchanged=True,
                no_assigned_gradients=True, native_forward_bitexact=True, query_inputs_used=False,
                parameter_metadata=[dict(name=n, shape=list(p.shape), dtype=str(p.dtype)) for n, p in named])
    return arrays, info
