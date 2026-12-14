"""Known conditional KD directions; unchanged native CE and native optimizers."""
import numpy as np
import torch
import compare_adaptation as base


def components(logits, labels, teacher):
    z = logits.float()
    mask = torch.nn.functional.one_hot(labels, 5).bool()
    r = torch.softmax(z[~mask].reshape(-1, 4), 1)
    q = teacher[~mask].reshape(-1, 4)
    q = q / q.sum(1, keepdim=True)
    u = torch.zeros_like(z)
    u[~mask] = (r-q).reshape(-1)
    ordered = torch.sort(r-q, dim=1).values
    prefixes = torch.cat([torch.zeros_like(ordered[:, :1]), ordered.cumsum(1)], 1)
    floor = (prefixes / torch.arange(1, 6, device=z.device)).min(1).values
    d = torch.maximum(u, floor[:, None])
    d[mask] = floor
    compensation = torch.ones_like(z)/4
    compensation[mask] = -1
    compensation = compensation * (-floor[:, None])
    return u.detach(), d.detach(), compensation.detach(), q.detach(), r.detach()


def train(model, params, images, labels, probabilities, steps, seed, condition):
    base.set_seed(seed)
    model.train()
    optimizers = base.configure_trainable(model, 'joint', params)
    teacher = torch.as_tensor(probabilities, device=images.device, dtype=torch.float32)
    record = []
    for step in range(steps):
        order = torch.as_tensor(np.random.permutation(len(labels)), device=images.device)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        y = labels[order]
        params.aux_container = {'label': y}
        logits = model(images[order], label=y, params=params)
        hard = torch.nn.functional.cross_entropy(logits, y)
        u, d, compensation, q, r = components(logits, y, teacher[order])
        direction = {'TPKD_direction': d, 'unprojected_conditional': u,
                     'confidence_compensation': compensation}[condition]
        surrogate = (direction*logits.float()).sum(1).mean()
        loss = hard + .5*surrogate
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        for opt in optimizers:
            opt.step()
        conditional = (q*(q.log()-r.log())).sum(1).mean()
        record.append(dict(step=step, hardCE=float(hard.detach()), surrogate=float(surrogate.detach()),
                           conditionalKL=float(conditional), loss=float(loss.detach()),
                           support_permutation=order.cpu().tolist(),
                           training_logits=logits.detach().float().cpu().tolist(),
                           u=u.cpu().tolist(), d=d.cpu().tolist(),
                           compensation=compensation.cpu().tolist()))
    actual = {n: int(optimizers[1].state[p].get('step', 0)) for n,p in model.named_parameters()
              if base.adaptation_group(n) == 'lora'}
    assert len(actual) == 144 and set(actual.values()) == {steps}
    params.aux_container = {}
    return dict(trajectory=record, actual_lora_optimizer_steps=actual, CoOp_update_steps=steps,
                conditional_direction_weight=.5, condition=condition)
