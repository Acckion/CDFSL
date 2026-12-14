"""Controlled repairs for common-context domination and redundant evidence maps."""
import itertools
import math
import torch
from torch.nn import functional as F
from comparison_questions import ComparisonQuestions


class DiverseQuestions(ComparisonQuestions):
    def __init__(self,width=768,dim=128,slots=12,variant='diverse'):
        super().__init__(width,dim,slots)
        if variant not in ['residual','competitive','diverse']:raise ValueError('Unknown repair')
        self.variant=variant

    def questions(self,keys):
        # The original common context can overwhelm the small learned seed vectors.
        seeds=F.normalize(self.slots,dim=-1).unsqueeze(0)
        context,_=self.condition(seeds,keys.reshape(1,-1,keys.shape[-1]),
                                 keys.reshape(1,-1,keys.shape[-1]),need_weights=False)
        context=context-context.mean(1,keepdim=True)
        bounded=F.normalize(context,dim=-1)*.1
        return F.normalize(self.norm(seeds+bounded)[0],dim=-1)

    def attention(self,keys,questions):
        logits=(10*F.normalize(keys,dim=-1)@questions.T).transpose(1,2)
        if self.variant=='residual':
            weights=logits.softmax(-1)
            assignments=weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
        else:
            # Every patch distributes its responsibility across competing slots.
            assignments=logits.softmax(1)
            weights=assignments/assignments.sum(-1,keepdim=True).clamp_min(1e-8)
        return weights,assignments

    def answer(self,keys,values,questions):
        weights,_=self.attention(keys,questions)
        pooled=F.normalize(weights@values,dim=-1)
        entropy=-(weights*weights.clamp_min(1e-8).log()).sum(-1)/math.log(keys.shape[1])
        return pooled,entropy

    def pair(self,sa,sb,query,mode='shared'):
        p,d=super().pair(sa,sb,query,mode)
        wa,aa=self.attention(self.key(sa),d['questions_a'])
        wb,ab=self.attention(self.key(sb),d['questions_b'])
        maps=torch.cat([wa,wb])
        normalized=F.normalize(maps,dim=-1)
        gram=normalized@normalized.transpose(1,2)
        off=~torch.eye(maps.shape[1],device=maps.device,dtype=torch.bool)
        overlap=gram[:,off].mean()
        mass=torch.cat([aa,ab]).mean((0,2))
        balance=(mass*(mass.clamp_min(1e-8)*len(mass)).log()).sum()
        d.update({'support_map_overlap':overlap,'support_balance':balance,
                  'regularizer':.1*overlap+.01*balance if self.variant=='diverse' else overlap*0})
        return p,d

    def forward(self,support,query,labels,mode='shared',return_regularizer=False):
        scores=torch.zeros(len(query),5,device=query.device);pairs={};regularizers=[]
        for a,b in itertools.combinations(range(5),2):
            p,d=self.pair(support[labels==a],support[labels==b],query,mode)
            scores[:,a]=scores[:,a]+p[:,0];scores[:,b]=scores[:,b]+p[:,1]
            pairs[(a,b)]=p;regularizers.append(d['regularizer'])
        if return_regularizer:return scores,pairs,torch.stack(regularizers).mean()
        return scores,pairs
