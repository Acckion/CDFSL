"""Support-only visual-unit discovery and matched-count feature exchange.

Units are latent clusters, not verified semantic parts. Contextual patch swaps
are model interventions, not pixel counterfactuals or causal class changes.
"""
import torch
import torch.nn.functional as F


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-8)


def fit_dictionary(tokens, k=12, seed=0, iterations=12):
    x = unit(tokens.flatten(0, 1))
    gen = torch.Generator().manual_seed(seed)
    centers = x[torch.randperm(len(x), generator=gen)[:k].to(x.device)].clone()
    for _ in range(iterations):
        assignment = (x @ centers.T).argmax(-1)
        updated = centers.clone()
        for c in range(k):
            selected = x[assignment == c]
            if len(selected):
                updated[c] = unit(selected.mean(0))
        centers = updated
    return centers


def assign(tokens, centers):
    return (unit(tokens) @ centers.T).argmax(-1)


def candidates(tokens, assignments, labels, a, b, k=12, count=3, min_tokens=4):
    # Each image contributes one pooled vector; patches are not independent samples.
    means = torch.zeros(len(tokens), k, tokens.shape[-1], device=tokens.device)
    present = torch.zeros(len(tokens), k, dtype=torch.bool, device=tokens.device)
    for i in range(len(tokens)):
        for c in range(k):
            chosen = tokens[i][assignments[i] == c]
            if len(chosen) >= min_tokens:
                present[i, c] = True
                means[i, c] = unit(chosen.mean(0))
    ranks = []
    for c in range(k):
        va = means[(labels == a) & present[:, c], c]
        vb = means[(labels == b) & present[:, c], c]
        if min(len(va), len(vb)) < 3:
            continue
        ma, mb = va.mean(0), vb.mean(0)
        between = (ma - mb).square().mean()
        within = ((va - ma).square().mean() + (vb - mb).square().mean()) / 2
        ranks.append((c, float(between / (within + 1e-6))))
    ranks.sort(key=lambda t: (-t[1], t[0]))
    return ranks[:count], ranks


def exchange(recipient, assignment, centers, cluster, donor_tokens,
             donor_assignments, donor_ids, count=4):
    target = torch.where(assignment == cluster)[0]
    if len(target) < count:
        return None
    similarity = unit(recipient[target]) @ centers[cluster]
    target = target[similarity.argsort(descending=True)[:count]]
    best = None
    for donor_id in donor_ids:
        slots = torch.where(donor_assignments[donor_id] == cluster)[0]
        if len(slots) < count:
            continue
        sims = unit(recipient[target]) @ unit(donor_tokens[donor_id, slots]).T
        values, nearest = sims.max(-1)
        score = float(values.mean())
        if best is None or score > best[0]:
            best = (score, int(donor_id), slots[nearest])
    if best is None:
        return None
    cosine, donor_id, slots = best
    replacement = donor_tokens[donor_id, slots]
    hybrid = recipient.clone()
    hybrid[target] = replacement
    displacement = (replacement.float() - recipient[target].float()).norm(dim=-1).mean()
    return hybrid, {'donor_id': donor_id, 'recipient_slots': target.tolist(),
                    'donor_slots': slots.tolist(), 'mean_cosine': cosine,
                    'mean_displacement': float(displacement),
                    'donor_unique_slots': len(slots.unique())}
