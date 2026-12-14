"""Predict held-out image utility using only support-derived difference descriptors."""
import itertools
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def support_descriptors(head,support):
    rows=[]
    for ca,cb in itertools.combinations(range(5),2):
        ak,bk=head.key(support[ca]),head.key(support[cb])
        questions=head.group_questions(ak,bk)
        av,bv=head.value(support[ca]),head.value(support[cb])
        a,ae=head.answer(ak,av,questions);b,be=head.answer(bk,bv,questions)
        am,bm=a.mean(0),b.mean(0)
        separation=(am-bm).square().sum(-1)
        dispersion=(a-am).square().sum(-1).mean(0)+(b-bm).square().sum(-1).mean(0)
        aa=torch.einsum('isd,jsd->sij',a,a);bb=torch.einsum('isd,jsd->sij',b,b)
        ab=torch.einsum('isd,jsd->sij',a,b)
        off=~torch.eye(len(a),device=a.device,dtype=torch.bool)
        within=(aa[:,off].mean(-1)+bb[:,off].mean(-1))/2
        cross=ab.mean((1,2))
        own_a=(aa.sum(-1)-aa.diagonal(dim1=-2,dim2=-1))/(len(a)-1)
        own_b=(bb.sum(-1)-bb.diagonal(dim1=-2,dim2=-1))/(len(b)-1)
        margins=torch.cat([own_a-ab.mean(-1),own_b-ab.mean(-2)],-1)
        entropy=torch.cat([ae,be])
        wa,_=head.attention(ak,questions);wb,_=head.attention(bk,questions)
        pooled_norm=torch.cat([(wa@av).norm(dim=-1),(wb@bv).norm(dim=-1)]).mean(0)
        rows.append(torch.stack([separation,dispersion,separation/(separation+dispersion+1e-6),within,cross,
                                 margins.mean(-1),margins.min(-1).values,entropy.mean(0),entropy.std(0,unbiased=False),pooled_norm],-1))
    pair_features=torch.stack(rows)
    # Symmetric pair statistics; no class-ID or query data enters the descriptor.
    return torch.cat([pair_features.mean(0),pair_features.std(0,unbiased=False)],-1)


@torch.no_grad()
def slot_query_scores(head,support,query):
    scores=torch.zeros(len(query),len(head.slots),5,device=query.device)
    for a,b in itertools.combinations(range(5),2):
        _,d=head.pair(support[a],support[b],query)
        scores[:,:,a]+=d['slot_probabilities'][:,:,0]
        scores[:,:,b]+=d['slot_probabilities'][:,:,1]
    return scores


class DifferencePredictor(nn.Module):
    def __init__(self,features=20,hidden=32):
        super().__init__()
        self.register_buffer('feature_mean',torch.zeros(features))
        self.register_buffer('feature_std',torch.ones(features))
        self.network=nn.Sequential(nn.Linear(features,hidden),nn.GELU(),nn.Linear(hidden,1))

    def fit_normalization(self,features):
        self.feature_mean.copy_(features.mean((0,1)))
        self.feature_std.copy_(features.std((0,1),unbiased=False).clamp_min(1e-3))

    def logits(self,features):
        scores=self.network((features-self.feature_mean)/self.feature_std).squeeze(-1)
        return scores-scores.mean(-1,keepdim=True)

    def forward(self,features):
        return self.logits(features).softmax(-1)
