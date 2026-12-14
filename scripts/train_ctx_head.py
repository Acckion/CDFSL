"""Independent learned 128-d CrossTransformers heads, support-only adaptation.

The original paper trains on source episodes. This small CLIP port freezes the
backbone and learns new heads on target SUPPORT episodes only. Target query
images/labels are not accepted by the trainer. No pretrained CLIP Q/V is copied.
"""
import hashlib

import torch
import torch.nn.functional as F


def parameter_hash(head):
    digest = hashlib.sha256()
    for name, tensor in head.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def support_episode(bank, shot, generator):
    """V,S,P,D bank, class-major S. Sample one training query per class.

    5-shot: exclude its original image from that class's entire training support.
    1-shot: necessarily reuse the sole image, but enforce different view IDs.
    These are support-derived training queries, NEVER target evaluation queries.
    """
    if bank.ndim != 4 or bank.shape[1] % shot or bank.shape[0] < 2:
        raise ValueError('Need >=2 views and class-major support feature bank')
    views, images = bank.shape[:2]
    ways = images // shot
    query_ids = [c * shot + int(torch.randint(shot, (), generator=generator)) for c in range(ways)]
    query_views = [int(torch.randint(views, (), generator=generator)) for _ in range(ways)]
    support_ids, support_views, support_labels = [], [], []
    for c in range(ways):
        for image in range(c * shot, (c + 1) * shot):
            if shot > 1 and image == query_ids[c]:
                continue
            view = int(torch.randint(views, (), generator=generator))
            if shot == 1:
                offset = int(torch.randint(1, views, (), generator=generator))
                view = (query_views[c] + offset) % views
            support_ids.append(image); support_views.append(view); support_labels.append(c)
    device = bank.device
    s = bank[torch.tensor(support_views, device=device), torch.tensor(support_ids, device=device)]
    q = bank[torch.tensor(query_views, device=device), torch.tensor(query_ids, device=device)]
    labels = torch.tensor(support_labels, device=device)
    target = torch.arange(ways, device=device)
    assignment = {'query_support_image_ids': query_ids, 'query_view_ids': query_views,
                  'support_image_ids': support_ids, 'support_view_ids': support_views,
                  'support_labels': support_labels}
    return s, q, labels, target, assignment


def train_head(head, support_bank, shot, steps, seed, learning_rate=1.21e-3,
               weight_decay=8.86e-5):
    if steps < 1 or support_bank.requires_grad:
        raise ValueError('Positive fixed steps and detached support features required')
    head.train()
    optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    # A fixed SUPPORT-only training probe measures optimization, never selects a checkpoint.
    probe = support_episode(support_bank, shot, torch.Generator().manual_seed(seed + 1))
    def probe_loss():
        with torch.no_grad():
            return float(F.cross_entropy(head(*probe[:3])['scores'], probe[3]))
    initial_hash = parameter_hash(head)
    initial = {name: value.detach().clone() for name, value in head.named_parameters()}
    before = probe_loss()
    trace, assignments = [], []
    first_grad_norms = None
    for step in range(steps):
        s, q, labels, target, assignment = support_episode(support_bank, shot, generator)
        optimizer.zero_grad(set_to_none=True)
        scores = head(s, q, labels)['scores']
        loss = F.cross_entropy(scores, target)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite CTX support loss')
        loss.backward()
        for name, value in head.named_parameters():
            if value.grad is None or not torch.isfinite(value.grad).all():
                raise RuntimeError(f'Missing/nonfinite CTX gradient: {name}')
        if first_grad_norms is None:
            first_grad_norms = {name: float(v.grad.norm()) for name, v in head.named_parameters()}
        optimizer.step()
        trace.append(float(loss.detach())); assignments.append(assignment)
    after = probe_loss()
    changes = {name: float((value.detach() - initial[name]).norm()) for name, value in head.named_parameters()}
    if changes['key.weight'] == 0 or changes['value.weight'] == 0:
        raise RuntimeError('Both independently learned CTX weight heads must update')
    head.eval()
    return {'steps': steps, 'seed': seed, 'optimizer': 'Adam', 'learning_rate': learning_rate,
            'weight_decay': weight_decay, 'trainable_parameters': sum(p.numel() for p in head.parameters()),
            'trainable_names': [name for name, _ in head.named_parameters()],
            'initial_parameter_sha256': initial_hash, 'final_parameter_sha256': parameter_hash(head),
            'parameter_update_norms': changes, 'first_gradient_norms': first_grad_norms,
            'fixed_support_probe_loss_before': before, 'fixed_support_probe_loss_after': after,
            'support_loss_trace': trace, 'training_assignments': assignments,
            'training_query_identity': 'support-derived only, not target evaluation query',
            'checkpoint_selection': 'none; fixed final step'}
