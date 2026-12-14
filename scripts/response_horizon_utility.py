"""Native horizon checkpoints; auxiliary conditions reuse the frozen trainer."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import compare_adaptation as base
from response_fixed_horizon import cpu_tree, rng_state, restore_rng, rng_digest
from run_atha_specificity import state_hash


def train_native(model, params, images, labels, steps, seed, out, header,
                 checkpoint_steps, prefix_expected=None, resume=None):
    base.set_seed(seed)
    model.train()
    optimizers = base.configure_trainable(model, 'joint', params)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(names) == 145 and len(optimizers) == 2
    initial = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in names}
    assert state_hash(initial, names) == header['initial_hash']
    records, checkpoints, start_step = [], {}, 0
    prefix_expected = prefix_expected or {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if resume is not None:
        cp = torch.load(resume, map_location='cpu', weights_only=True)
        assert cp['header'] == header and cp['names'] == names
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in names:
                    p.copy_(cp['trained'][n].to(device=p.device, dtype=p.dtype))
        assert state_hash({n: p.detach().cpu() for n, p in model.named_parameters() if n in names}, names) == cp['trained_hash']
        for opt, state in zip(optimizers, cp['optimizers']):
            opt.load_state_dict(state)
        records, start_step = cp['records'], cp['step']
        assert len(records) == start_step
        restore_rng(cp['RNG'])
        assert rng_digest(rng_state()) == cp['RNG_digest']
        del cp

    def save(completed):
        before = rng_state()
        trained = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in names}
        th = state_hash(trained, names)
        if completed in prefix_expected:
            assert th == prefix_expected[completed], 'Archived native prefix mismatch'
        cp = dict(step=completed, header=header, names=names, initial=initial,
                  trained=trained, trained_hash=th,
                  optimizers=cpu_tree([o.state_dict() for o in optimizers]),
                  RNG=before, RNG_digest=rng_digest(before), records=records)
        path = out / ('step%03d.pt' % completed)
        temp = path.with_suffix('.tmp')
        torch.save(cp, temp)
        temp.replace(path)
        assert rng_digest(rng_state()) == cp['RNG_digest']
        checkpoints[completed] = dict(path=str(path), sha256=base.sha256(path),
                                      trained_hash=th, RNG_digest=cp['RNG_digest'])
        path.with_suffix('.receipt.json').write_text(json.dumps(dict(step=completed, **checkpoints[completed]), indent=2) + '\n')

    for step in range(start_step, steps):
        order = torch.as_tensor(np.random.permutation(len(labels)), device=images.device)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        params.aux_container = {'label': labels[order]}
        logits = model(images[order], label=labels[order], params=params)
        loss = F.cross_entropy(logits, labels[order])
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        for optimizer in optimizers:
            optimizer.step()
        records.append(dict(step=step, hardCE=float(loss.detach()),
                            support_permutation=order.cpu().tolist(),
                            training_logits=logits.detach().float().cpu().numpy().tolist()))
        if step + 1 in checkpoint_steps:
            save(step + 1)
    params.aux_container = {}
    actual = {n: int(optimizers[1].state[p].get('step', 0))
              for n, p in model.named_parameters() if base.adaptation_group(n) == 'lora'}
    assert len(actual) == 144 and all(v == steps for v in actual.values())
    return dict(trajectory=records, checkpoints=checkpoints,
                actual_lora_optimizer_steps=actual, CoOp_update_steps=steps,
                resumed_from=str(resume) if resume else None, header=header)
