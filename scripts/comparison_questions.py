"""Source-learned pair-conditioned slots retaining support-instance evidence."""
import itertools
import torch
from torch import nn
from torch.nn import functional as F


class ComparisonQuestions(nn.Module):
    def __init__(self, width=768, dim=128, slots=12):
        super().__init__()
        self.key=nn.Linear(width,dim,bias=False)
        self.value=nn.Linear(width,dim,bias=False)
        self.slots=nn.Parameter(torch.randn(slots,dim)*.02)
        self.condition=nn.MultiheadAttention(dim,4,batch_first=True)
        self.norm=nn.LayerNorm(dim)
        self.strength=nn.Parameter(torch.tensor([1.,1.]))
        self.reject=nn.Sequential(nn.Linear(6,32),nn.GELU(),nn.Linear(32,1))

    def questions(self, keys):
        # No query images, class-ID embeddings or positional ordering enter this fit.
        seeds=self.slots.unsqueeze(0)
        context,_=self.condition(seeds,keys.reshape(1,-1,keys.shape[-1]),
                                 keys.reshape(1,-1,keys.shape[-1]),need_weights=False)
        return F.normalize(self.norm(seeds+context)[0],dim=-1)

    @staticmethod
    def answer(keys,values,questions):
        attention=(10*F.normalize(keys,dim=-1)@questions.T).transpose(1,2).softmax(-1)
        values=F.normalize(attention@values,dim=-1)
        entropy=-(attention*attention.clamp_min(1e-8).log()).sum(-1)/__import__('math').log(keys.shape[1])
        return values,entropy

    def pair(self, sa, sb, query, mode='shared'):
        ak,bk,qk=self.key(sa),self.key(sb),self.key(query)
        av,bv,qv=self.value(sa),self.value(sb),self.value(query)
        if mode=='independent':
            qa,qb=self.questions(ak),self.questions(bk)
        else:
            qa=qb=self.questions(torch.cat([ak,bk]))
        a,ae=self.answer(ak,av,qa);b,be=self.answer(bk,bv,qb)
        xa,qe=self.answer(qk,qv,qa);xb,qeb=self.answer(qk,qv,qb)
        da=torch.einsum('qsd,isd->qsi',xa,a)
        db=torch.einsum('qsd,isd->qsi',xb,b)
        am,bm=a.mean(0),b.mean(0)
        dispersion=(a-am).square().sum(-1).mean(0)+(b-bm).square().sum(-1).mean(0)
        separation=(am-bm).square().sum(-1)
        stability=separation/(separation+dispersion+1e-6)
        if mode=='prototype':
            da=torch.einsum('qsd,sd->qs',xa,F.normalize(am,dim=-1))[...,None]
            db=torch.einsum('qsd,sd->qs',xb,F.normalize(bm,dim=-1))[...,None]
        mean_diff=da.mean(-1)-db.mean(-1)
        # Smooth maximum exposes per-instance evidence beyond a class mean.
        near_a=(5*da).logsumexp(-1)/5-__import__('math').log(da.shape[-1])/5
        near_b=(5*db).logsumexp(-1)/5-__import__('math').log(db.shape[-1])/5
        near_diff=near_a-near_b
        strength=F.softplus(self.strength)
        signed=strength[0]*mean_diff+strength[1]*near_diff
        symmetric=torch.stack([mean_diff.abs(),near_diff.abs(),(near_a+near_b)/2,
            (qe+qeb)/2,((ae.mean(0)+be.mean(0))/2).expand_as(qe),stability.expand_as(qe)],-1)
        rejection=self.reject(symmetric).squeeze(-1)
        if mode=='no_reject':rejection=torch.full_like(signed,-torch.inf)
        logits=torch.stack([signed,-signed,rejection],-1)
        probs=logits.softmax(-1).mean(1)
        return probs,{'slot_probabilities':logits.softmax(-1),
                      'support_stability':stability,'questions_a':qa,'questions_b':qb}

    def forward(self,support,query,labels,mode='shared'):
        scores=torch.zeros(len(query),5,device=query.device)
        pairs={}
        for a,b in itertools.combinations(range(5),2):
            p,_=self.pair(support[labels==a],support[labels==b],query,mode)
            scores[:,a]=scores[:,a]+p[:,0]
            scores[:,b]=scores[:,b]+p[:,1]
            pairs[(a,b)]=p
        return scores,pairs


def pair_loss(pairs,query_labels):
    losses=[]
    for (a,b),p in pairs.items():
        target=torch.full_like(query_labels,2)
        target[query_labels==a]=0;target[query_labels==b]=1
        losses.append(F.nll_loss(p.clamp_min(1e-8).log(),target))
    return torch.stack(losses).mean()
