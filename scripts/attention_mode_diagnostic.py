"""Reversible, first-block-only attention scaling; all other eval behavior stays intact."""
from contextlib import contextmanager
import hashlib
import math
import numpy as np
import torch


def row_scales(x, mode, image_keys):
    """Use the imported half-precision entropy computation without reinterpretation."""
    length, batch, _ = x.shape
    assert length == 197 and batch == len(image_keys)
    p = torch.softmax(x, dim=-1)
    entropy = -torch.sum(p * torch.log(p + 1e-10), dim=-1)
    assert torch.isfinite(entropy).all()
    scale = torch.ones_like(entropy)
    count = 39
    if mode in ('high', 'low'):
        indices = torch.topk(entropy, k=count, dim=0, largest=mode == 'high')[1]
        scale.scatter_(0, indices, .5)
    elif mode == 'random':
        for i, key in enumerate(image_keys):
            seed = (2091 + int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)) % (2**63-1)
            indices = torch.randperm(length, generator=torch.Generator().manual_seed(seed))[:count]
            scale[indices.to(scale.device), i] = .5
    elif mode == 'uniform':
        scale.fill_(1 - .5 * count / length)
    else:
        assert mode == 'native'
    return scale, entropy


def attention(q, k, v, scale):
    logits = (q @ k.transpose(-2, -1)) * (1 / math.sqrt(q.size(-1)))
    # Native visual branch adds a zero attention bias before its row scaling.
    logits += torch.zeros(q.size(-2), k.size(-2), dtype=q.dtype, device=q.device)
    logits = logits * scale.transpose(0, 1).unsqueeze(1).unsqueeze(-1)
    probability = torch.softmax(logits, dim=-1)
    probability = probability / probability.sum(dim=-1, keepdim=True)
    return probability @ v, probability


@contextmanager
def intervention(module, mode, image_keys, traces):
    """Replace only scaled attention in the first visual MHA; restore even on failure."""
    assert not module.training and module.dropout == 0
    assert all(not child.training for child in module.modules())
    name = 'scaled_dot_product_attention'
    had_local = name in module.__dict__
    previous = module.__dict__.get(name)
    def forward(q, k, v, attn_mask=None, dropout_p=0., is_causal=False,
                scale=None, enable_gqa=False, params=None):
        assert attn_mask is None and not is_causal and not enable_gqa and scale is None
        assert dropout_p == 0 and params.visual_attn_drop_rate == 0
        assert params.aux_container['visual_block_id'] == 0 and not module.training
        scales, entropy = row_scales(params.aux_container['x_beforeattn'], mode, image_keys)
        out, probability = attention(q, k, v, scales)
        traces.append(dict(scales=scales.T.detach().float().cpu().numpy(),
                           entropy=entropy.T.detach().float().cpu().numpy(),
                           CLS_probability=probability[:, :, 0].detach().float().cpu().numpy()))
        return out
    setattr(module, name, forward)
    try:
        yield
    finally:
        if had_local:
            setattr(module, name, previous)
        else:
            delattr(module, name)


@torch.no_grad()
def capture(model, params, images, keys, mode, batch_size=10):
    model.eval()
    module = model.image_encoder.transformer.resblocks[0].attn
    scores, vectors, traces = [], [], []
    def hook(_m, _i, output):
        z = output.detach().float()
        vectors.append((z/z.norm(dim=-1, keepdim=True)).cpu().numpy())
    handle = model.image_encoder.register_forward_hook(hook)
    try:
        for start in range(0, len(keys), batch_size):
            batchkeys = keys[start:start+batch_size]
            params.aux_container = {}
            with intervention(module, mode, batchkeys, traces):
                scores.append(model(images[start:start+batch_size].cuda(), params=params).float().cpu().numpy())
    finally:
        handle.remove()
        params.aux_container = {}
    assert all(not child.training for child in model.modules())
    result = dict(logits=np.concatenate(scores), features=np.concatenate(vectors))
    for name in ('scales', 'entropy', 'CLS_probability'):
        result[name] = np.concatenate([t[name] for t in traces])
    assert all(np.isfinite(v).all() for v in result.values())
    return result
