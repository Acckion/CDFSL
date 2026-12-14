"""Factor train/eval graphs without weight merging or modifying imported source."""
import contextlib
import numpy as np
import torch
import torch.nn.functional as F


def set_flags(model, condition):
    # Set flags directly: .eval() would merge LoRA and detach the desired path.
    for module in model.modules():
        module.training = condition != 'eval_half'
    layers = [(n, m) for n, m in model.named_modules() if hasattr(m, 'w_lora_A')]
    assert len(layers) == 72 and all(not m.merged for _, m in layers)
    for name, module in layers:
        disabled = condition == 'dropout_off' or (condition == 'image_dropout_off' and name.startswith('image_encoder.')) or (condition == 'text_dropout_off' and not name.startswith('image_encoder.'))
        if disabled:
            module.dropout.training = False
    if condition == 'legacy_off':
        model.image_encoder.transformer.resblocks[0].attn.training = False


def logits(model, params, x, readout='half'):
    params.aux_container = {}
    context = torch.amp.autocast(device_type='cuda', dtype=torch.float16) if readout != 'full' else contextlib.nullcontext()
    with context:
        text = model.text_encoder(model.prompt_learner(), model.tokenized_prompts, params=params)
        params.aux_container['txt_feat'] = text
        image = model.image_encoder(x, params)
    if readout != 'half':
        image, text = image.float(), text.float()
    image = image / image.norm(dim=-1, keepdim=True)
    text = text / text.norm(dim=-1, keepdim=True)
    if readout == 'full':
        image, text = image.double(), text.double()
    return 4 * image @ text.T


def gradient(model, params, x, y, named, seed, readout='half', wrapper=False):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    params.aux_container = {'label': y}
    z = model(x, label=y, params=params) if wrapper else logits(model, params, x, readout)
    loss = F.cross_entropy(z, y)
    values = torch.autograd.grad(loss, [p for _, p in named], allow_unused=False)
    v = np.concatenate([g.detach().float().cpu().numpy().ravel() for g in values])
    assert np.isfinite(v).all() and np.linalg.norm(v) > 1e-12
    return v, z.detach().float().cpu().numpy(), float(loss.detach())


def cosine(a, b):
    a, b = a.astype('float64'), b.astype('float64')
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def quality(a, b, c):
    return .5 * (cosine(a, b) + cosine(a, c))
