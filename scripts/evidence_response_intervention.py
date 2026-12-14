"""Finite response supervision with unchanged native original-image KD."""
import contextlib
import hashlib
import itertools
import numpy as np
import torch
import torch.nn.functional as F
import compare_adaptation as base


def response_targets(teacher, task_id, seed, floor):
    def softmax(x):
        p = np.exp(x - x.max(axis=-1, keepdims=True))
        return p / p.sum(axis=-1, keepdims=True)
    indices = np.arange(25)
    original = softmax(teacher['original'][indices % 5, indices])
    changed = softmax(teacher['changed'][indices % 5, indices])
    correct = .5 * (changed - original[:, None])
    entropy = int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(np.random.SeedSequence([seed, entropy]))
    choices = [x for x in itertools.permutations(range(5)) if all(i != j for i, j in enumerate(x))]
    assert len(choices) == 44
    order = np.concatenate([5*c + np.array(choices[rng.integers(44)]) for c in range(5)])
    assert np.all(order != indices) and np.array_equal(order // 5, indices // 5)
    denominator = max(float(np.mean(correct**2)), floor)
    return dict(response=correct, response_shuffled=correct[order], invariance=np.zeros_like(correct)), original, order, denominator


@contextlib.contextmanager
def functional_evaluation(model, params):
    """Native merged values, differentiable BA, no in-place merge/unmerge."""
    modules = list(model.modules())
    training = [m.training for m in modules]
    layers = [(n, m) for n, m in model.named_modules() if hasattr(m, 'w_lora_A')]
    assert model.training and len(layers) == 72 and all(not m.merged for _, m in layers)
    for m in modules:
        m.training = False
    for _, m in layers:
        m.merged = True
    weights = {n+'.weight': (m.weight.detach().float() + m.merge_BA('weight').float()*m.scaling).to(m.weight.dtype)
               for n, m in layers}
    try:
        def forward(images):
            params.aux_container = {}
            return torch.func.functional_call(model, weights, (images,), {'params': params}, strict=False)
        yield forward
    finally:
        for m, flag in zip(modules, training):
            m.training = flag
        for _, m in layers:
            m.merged = False
        params.aux_container = {}


def technical_check(model, params, images, target, denominator):
    from student_evidence_response import full_state_hash
    before = full_state_hash(model)
    cpu_rng = torch.get_rng_state().clone()
    gpu_rng = torch.cuda.get_rng_state().clone()
    saved = base.snapshot(model)
    model.eval()
    with torch.no_grad():
        params.aux_container = {}
        reference = model(images, params=params).detach().clone()
    base.restore(model, saved)
    assert full_state_hash(model) == before
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    with functional_evaluation(model, params) as forward:
        z = forward(images)
        torch.testing.assert_close(z, reference, atol=0, rtol=0)
        # An actual finite response, not a scalar point loss, must reach both branches.
        altered = forward(images.flip(-1))
        residual = altered.float().softmax(1) - z.float().softmax(1) - target
        loss = residual.square().mean() / denominator
        grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=False)
    norms = {}
    for group, predicate in [('CoOp', lambda n: n == 'prompt_learner.ctx'),
                             ('visual_LoRA', lambda n: n.startswith('image_encoder.') and 'lora_' in n),
                             ('text_LoRA', lambda n: n.startswith('text_encoder.') and 'lora_' in n)]:
        values = [g.detach().float().square().sum().double() for (n, _), g in zip(named, grads) if predicate(n)]
        assert values
        norms[group] = float(torch.stack(values).sum().sqrt())
        assert np.isfinite(norms[group]) and norms[group] > 0
    assert full_state_hash(model) == before and all(p.grad is None for p in model.parameters())
    assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, torch.cuda.get_rng_state())
    return dict(status='passed', functional_logits_native_merged_bitexact=True,
                full_state_unchanged=True, RNG_unchanged=True, gradient_group_norms=norms,
                adaptive_tensor_count=len(named), gradient_probe='technical horizontalflip only;not an experimental training view')


def train(model, params, views, labels, probabilities, target, denominator, steps, seed, weight):
    base.set_seed(seed)
    model.train()
    optimizers = base.configure_trainable(model, 'joint', params)
    probabilities = torch.as_tensor(probabilities, dtype=torch.float32, device=views.device)
    target = torch.as_tensor(target, dtype=torch.float32, device=views.device)
    records = []
    for step in range(steps):
        order = torch.as_tensor(np.random.permutation(25), device=views.device)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        params.aux_container = {'label': labels[order]}
        logits = model(views[order, 0], label=labels[order], params=params)
        hard = F.cross_entropy(logits, labels[order])
        soft = -(probabilities[order] * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
        point = .5*hard + .5*soft
        assert torch.isfinite(point)
        point.backward()
        native_trace = logits.detach().float().cpu().numpy().tolist()
        del logits
        params.aux_container = {}
        cpu_rng, gpu_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
        response_loss = 0.
        auxiliary_logits = []
        view = step % 2
        for start in range(0, 25, 5):
            with functional_evaluation(model, params) as forward:
                z = forward(views[start:start+5, 0])
                zv = forward(views[start:start+5, view+1])
                delta = F.softmax(zv.float(), 1) - F.softmax(z.float(), 1)
                loss = (delta-target[start:start+5, view]).square().mean() / denominator
                assert torch.isfinite(loss)
                (weight * (5/25) * loss).backward()
                response_loss += float(loss.detach()) * (5/25)
                auxiliary_logits.extend(torch.stack([z.detach(), zv.detach()],dim=1).float().cpu().numpy().tolist())
            del z, zv, delta, loss
        assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, torch.cuda.get_rng_state())
        assert model.training and all(not m.merged for m in model.modules() if hasattr(m, 'w_lora_A'))
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        for optimizer in optimizers:
            optimizer.step()
        records.append(dict(step=step, point_loss=float(point.detach()), hardCE=float(hard.detach()),
                            softCE=float(soft.detach()), response_loss=response_loss,
                            total_loss=float(point.detach())+weight*response_loss,
                            support_permutation=order.cpu().tolist(), view=view,
                            training_logits=native_trace, auxiliary_logits=auxiliary_logits, auxiliary_RNG_unchanged=True))
    actual = {n: int(optimizers[1].state[p].get('step', 0)) for n, p in model.named_parameters()
              if base.adaptation_group(n) == 'lora'}
    assert len(actual) == 144 and all(v == steps for v in actual.values())
    params.aux_container = {}
    return dict(trajectory=records, actual_lora_optimizer_steps=actual, CoOp_update_steps=steps,
                response_weight=weight, denominator=denominator, training_rows=list(range(25)),
                no_changed_image_hard_labels=True, no_query_adaptation=True)
