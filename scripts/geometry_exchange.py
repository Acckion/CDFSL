"""Outcome-blind real-donor matching for contextual feature interventions."""
import torch
from content_exchange import unit

AMP_CALIPER = .10
COS_CALIPER = .02
PATCH_CALIPER = .20


def relative_gap(a, b):
    return abs(a-b) / max((a+b)/2, 1e-8)


def donor_pool(recipient, assignment, centers, cluster, tokens, assignments, ids, count=4):
    target = torch.where(assignment == cluster)[0]
    if len(target)<count: return []
    target = target[(unit(recipient[target]) @ centers[cluster]).argsort(descending=True)[:count]]
    result=[]
    for donor in ids:
        slots=torch.where(assignments[donor]==cluster)[0]
        if len(slots)<count: continue
        values, nearest=(unit(recipient[target]) @ unit(tokens[donor,slots]).T).max(-1)
        slots=slots[nearest]; replacement=tokens[donor,slots]
        lengths=(replacement.float()-recipient[target].float()).norm(dim=-1)
        details={'donor_id':int(donor),'recipient_slots':target.tolist(),'donor_slots':slots.tolist(),
                 'mean_cosine':float(values.mean()),'mean_displacement':float(lengths.mean()),
                 'rms_displacement':float(lengths.square().mean().sqrt()),
                 'patch_displacements':lengths.tolist(),'donor_unique_slots':len(slots.unique())}
        result.append((replacement,details))
    return result


def matched_pair(recipient, assignment, centers, cluster, tokens, assignments, same_ids, cross_ids):
    same=donor_pool(recipient,assignment,centers,cluster,tokens,assignments,same_ids)
    cross=donor_pool(recipient,assignment,centers,cluster,tokens,assignments,cross_ids)
    options=[]
    for si,(_,s) in enumerate(same):
        for ci,(_,c) in enumerate(cross):
            amplitude=relative_gap(s['rms_displacement'],c['rms_displacement'])
            cosine=abs(s['mean_cosine']-c['mean_cosine'])
            patch=max(relative_gap(a,b) for a,b in zip(s['patch_displacements'],c['patch_displacements']))
            if amplitude<=AMP_CALIPER and cosine<=COS_CALIPER and patch<=PATCH_CALIPER:
                cost=amplitude/AMP_CALIPER+cosine/COS_CALIPER
                options.append((cost,-(s['mean_cosine']+c['mean_cosine'])/2,si,ci,amplitude,cosine,patch))
    if not options:
        return None, {'same_donors':len(same),'cross_donors':len(cross),'eligible_pairs':0}
    cost,_,si,ci,amplitude,cosine,patch=min(options)
    swaps=[]
    for replacement,detail in [same[si],cross[ci]]:
        hybrid=recipient.clone(); hybrid[detail['recipient_slots']]=replacement
        swaps.append((hybrid,detail))
    return swaps, {'same_donors':len(same),'cross_donors':len(cross),'eligible_pairs':len(options),
                   'relative_rms_gap':amplitude,'cosine_gap':cosine,'max_patch_relative_gap':patch,
                   'matching_cost':cost}


def between_unit_match(selected, random):
    # Match the average intervention geometry across the two donor conditions.
    a=sum(selected[c]['rms_displacement'] for c in ['same','cross'])/2
    b=sum(random[c]['rms_displacement'] for c in ['same','cross'])/2
    ca=sum(selected[c]['mean_cosine'] for c in ['same','cross'])/2
    cb=sum(random[c]['mean_cosine'] for c in ['same','cross'])/2
    return relative_gap(a,b)<=AMP_CALIPER and abs(ca-cb)<=COS_CALIPER
