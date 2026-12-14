"""Fixed support-pair diagnostics; no query labels or fitted decision threshold."""
import torch
import torch.nn.functional as F


def pair_diagnostics(support, query, labels, old_class, new_class):
    """Describe the proposed class pair using support and unlabeled query only.

    LOO removes a descriptor from its prototype. The adapted backbone and PCA
    have seen all support images; this is conditional consistency, not an
    independent held-out performance estimate.
    """
    support = F.normalize(support.float(), dim=-1)
    query = F.normalize(query.float(), dim=-1)
    result = {name: [] for name in ['separation_over_dispersion', 'loo_pair_accuracy',
              'deletion_direction_consistency', 'query_pair_margin', 'query_vote_agreement']}
    for x, a, b in zip(query, old_class.tolist(), new_class.tolist()):
        sa, sb = support[labels == a], support[labels == b]
        if len(sa) < 2 or len(sb) < 2 or a == b:
            raise ValueError('Distinct classes with at least two instances required')
        ma, mb = sa.mean(0), sb.mean(0)
        delta = mb-ma
        dispersion = .5*((sa-ma).square().sum(-1).mean() + (sb-mb).square().sum(-1).mean())
        result['separation_over_dispersion'].append(delta.square().sum() / dispersion.clamp_min(1e-8))
        correct, consistency = [], []
        for own, other, direction_sign in [(sa, mb, -1), (sb, ma, 1)]:
            for i in range(len(own)):
                held = own[i]
                remaining = (own.sum(0)-held)/(len(own)-1)
                correct.append((held @ F.normalize(remaining, dim=0) > held @ F.normalize(other, dim=0)).float())
                new_delta = direction_sign*(remaining-other)
                consistency.append(F.cosine_similarity(delta, new_delta, dim=0))
        result['loo_pair_accuracy'].append(torch.stack(correct).mean())
        result['deletion_direction_consistency'].append(torch.stack(consistency).mean())
        result['query_pair_margin'].append(x @ (F.normalize(mb, dim=0)-F.normalize(ma, dim=0)))
        comparisons = (sb @ x)[:, None] - (sa @ x)[None, :]
        result['query_vote_agreement'].append((comparisons>0).float().mean() + .5*(comparisons==0).float().mean())
    return {name: torch.stack(values).tolist() if values else [] for name,values in result.items()}


def auc(positive, negative):
    """Exact rank AUC with half credit for ties; descriptive only."""
    if not positive or not negative:
        return None
    a, b = torch.tensor(positive, dtype=torch.float64), torch.tensor(negative, dtype=torch.float64)
    differences = a[:, None]-b[None, :]
    return float(((differences>0).double()+.5*(differences==0).double()).mean())
