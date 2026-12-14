"""Support-only evaluation of frozen comparison slots; no target/query input."""
import torch
import itertools


def member_probabilities(probabilities):
    members=probabilities[...,:2]
    return members/members.sum(-1,keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def leave_one_out_losses(head,sa,sb):
    if min(len(sa),len(sb))<2:raise ValueError('LOO requires at least two images per class')
    losses=[]
    for side,images in enumerate([sa,sb]):
        for i in range(len(images)):
            remaining=torch.cat([images[:i],images[i+1:]])
            a,b=(remaining,sb) if side==0 else (sa,remaining)
            _,detail=head.pair(a,b,images[i:i+1])
            probabilities=member_probabilities(detail['slot_probabilities'])[0,:,side]
            losses.append(-probabilities.clamp_min(1e-12).log())
    return torch.stack(losses).mean(0)


def reliability_weights(losses,temperature=5.):
    return (-temperature*losses).softmax(-1)


def stability_weights(stability):
    return stability.clamp_min(1e-8)/stability.clamp_min(1e-8).sum()


@torch.no_grad()
def full_task_leave_one_out_scores(head,support):
    """Per-slot five-way prediction of every support image from other images."""
    ways,shot=support.shape[:2]
    if ways!=5 or shot<2:raise ValueError('Requires five ways and at least two shots')
    scores=torch.zeros(ways*shot,len(head.slots),ways,device=support.device)
    for a,b in itertools.combinations(range(ways),2):
        for side,c in enumerate([a,b]):
            for i in range(shot):
                remaining=torch.cat([support[c,:i],support[c,i+1:]])
                sa,sb=(remaining,support[b]) if side==0 else (support[a],remaining)
                _,d=head.pair(sa,sb,support[c,i:i+1])
                p=d['slot_probabilities'][0]
                scores[c*shot+i,:,a]+=p[:,0];scores[c*shot+i,:,b]+=p[:,1]
        others=[c for c in range(ways) if c not in [a,b]]
        # These query images are outside both reference classes already.
        query=support[others].flatten(0,1)
        _,d=head.pair(support[a],support[b],query)
        ids=torch.tensor([c*shot+i for c in others for i in range(shot)],device=support.device)
        scores[ids,:,a]+=d['slot_probabilities'][:,:,0]
        scores[ids,:,b]+=d['slot_probabilities'][:,:,1]
    return scores


def full_task_losses(scores,shot):
    probabilities=scores/scores.sum(-1,keepdim=True).clamp_min(1e-12)
    target=torch.arange(5,device=scores.device).repeat_interleave(shot)
    return -probabilities.gather(-1,target[:,None,None].expand(-1,scores.shape[1],1)).squeeze(-1).clamp_min(1e-12).log().mean(0)
