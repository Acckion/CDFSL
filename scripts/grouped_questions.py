"""Class-group-conditioned comparison questions; unchanged classification equations."""
import torch
from torch import nn
from torch.nn import functional as F
from diverse_questions import DiverseQuestions


class GroupedQuestions(DiverseQuestions):
    def __init__(self,width=768,dim=128,slots=12,grouping='grouped'):
        super().__init__(width,dim,slots,variant='diverse')
        if grouping not in ['grouped','union']:raise ValueError('Unknown grouping')
        self.grouping=grouping
        self.relation=nn.Sequential(nn.Linear(3*dim,dim),nn.GELU(),nn.Linear(dim,dim,bias=False))

    def group_questions(self,ak,bk):
        initial=self.questions(torch.cat([ak,bk]))
        wa,_=self.attention(ak,initial);wb,_=self.attention(bk,initial)
        a=wa@F.normalize(ak,dim=-1);b=wb@F.normalize(bk,dim=-1)
        union=torch.cat([a,b]);mean=union.mean(0)
        if self.grouping=='grouped':
            ma,mb=a.mean(0),b.mean(0)
            between=(ma-mb).square()
            within=(a-ma).square().mean(0)+(b-mb).square().mean(0)
        else:
            # Same images and parameter count, but no class-group information.
            between=torch.zeros_like(mean)
            within=2*(union-mean).square().mean(0)
        denominator=between+within+1e-5
        descriptor=torch.cat([mean,between/denominator,within/denominator],-1)
        context=self.relation(descriptor)
        return F.normalize(self.norm(initial+.5*F.normalize(context,dim=-1)),dim=-1)

    def pair(self, sa, sb, query, mode='shared'):
        ak,bk,qk=self.key(sa),self.key(sb),self.key(query)
        av,bv,qv=self.value(sa),self.value(sb),self.value(query)
        if mode=='independent':
            qa,qb=self.questions(ak),self.questions(bk)
        elif mode=='regrouped':
            # Diagnostic only: same images, mixed grouping for question generation;
            # original class membership is retained for answering/scoring.
            mixed=torch.cat([ak,bk]).reshape(2,len(ak),*ak.shape[1:]).transpose(0,1).flatten(0,1)
            qa=qb=self.group_questions(mixed[:len(ak)],mixed[len(ak):])
        else:
            qa=qb=self.group_questions(ak,bk)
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
        detail={'slot_probabilities':logits.softmax(-1),
                      'support_stability':stability,'questions_a':qa,'questions_b':qb}

        wa,aa=self.attention(ak,qa);wb,ab=self.attention(bk,qb)
        maps=F.normalize(torch.cat([wa,wb]),dim=-1)
        off=~torch.eye(maps.shape[1],device=maps.device,dtype=torch.bool)
        overlap=(maps@maps.transpose(1,2))[:,off].mean()
        mass=torch.cat([aa,ab]).mean((0,2))
        balance=(mass*(mass.clamp_min(1e-8)*len(mass)).log()).sum()
        detail.update({'support_map_overlap':overlap,'support_balance':balance,
                       'regularizer':.1*overlap+.01*balance})
        return probs,detail
