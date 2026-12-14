"""Separate pre-LN scaling paths and intervene on delivered CLS contributions."""
import math
import numpy as np
import torch
from atha_specificity import apply_weights


def complete_block(block, residual, attention):
    x = residual+attention
    return x+block.mlp(block.ln_2(x))


def cls_contributions(attn, h):
    """Actual eval attention; projected per-patch contributions in float32."""
    length,batch,width = h.shape
    heads,dim = attn.num_heads,attn.head_dim
    def project(layer):
        return layer(h).view(length,batch*heads,dim).transpose(0,1).view(batch,heads,length,dim)
    q,k,v = project(attn.q_proj),project(attn.k_proj),project(attn.v_proj)
    # Native implementation multiplies by the reciprocal, rather than dividing.
    probability = torch.softmax((q@k.transpose(-2,-1))*(1/math.sqrt(dim)),dim=-1)
    # Imported visual attention renormalizes even when eval dropout is disabled.
    probability = probability/probability.sum(dim=-1,keepdim=True)
    weighted = probability@v
    joined = weighted.permute(2,0,1,3).contiguous().view(batch*length,width)
    output = attn.proj(joined).view(length,batch,width)
    with torch.amp.autocast('cuda',enabled=False):
        individual = (probability[:,:,0,1:,None].float()*v[:,:,1:,:].float())
        individual = individual.permute(0,2,1,3).reshape(batch,length-1,width)
        contributions = individual@attn.proj.weight.float().t()
    return output,contributions


def delivered_delta(contributions, mask, reference, fraction):
    direction = (contributions*mask.float().unsqueeze(-1)).sum(1)
    norms = direction.norm(dim=-1,keepdim=True)
    target = fraction*reference.float().norm(dim=-1,keepdim=True)
    valid = norms > 1e-12
    delta = torch.where(valid,direction/norms.clamp_min(1e-12)*target,torch.zeros_like(direction))
    return delta,target.squeeze(-1),valid.squeeze(-1)


@torch.no_grad()
def run_paths(model,params,captured,fraction=.05,batch_size=10):
    model.eval()
    b10,b11 = [model.image_encoder.transformer.resblocks[i] for i in [10,11]]
    prefix,total = captured['prefix'],captured['sum']
    full = captured['weights_full']
    base = np.where(total==1,1,full)
    group_masks = {'high':captured['high_mask'],'low':captured['low_mask'],'uniform':total==1}
    group_masks.update({f'random_{2091+i}':mask for i,mask in enumerate(captured['random_masks'])})
    text = torch.as_tensor(captured['text'],device='cuda')
    text = text/text.norm(dim=-1,keepdim=True)
    scores,trace = {},{}
    def save(name,value,dest):
        dest.setdefault(name,[]).append(value.detach().float().cpu().numpy())
    def finish(hidden):
        params.aux_container={'visual_block_id':11}
        x=b11(hidden,True,params)
        z=model.image_encoder.ln_post(x.permute(1,0,2)[:,0])@model.image_encoder.proj
        return z
    for start in range(0,prefix.shape[1],batch_size):
        stop=min(start+batch_size,prefix.shape[1])
        with torch.amp.autocast('cuda',dtype=torch.float16):
            raw=torch.as_tensor(prefix[:,start:stop],device='cuda')
            xb=apply_weights(raw,torch.as_tensor(base[start:stop],device='cuda'))
            xf=apply_weights(raw,torch.as_tensor(full[start:stop],device='cuda'))
            hb,hf=b10.ln_1(xb),b10.ln_1(xf)
            params.aux_container={'visual_block_id':10,'x_beforeattn':xb}
            ab=b10.attention(hb,params)
            params.aux_container={'visual_block_id':10,'x_beforeattn':xf}
            af=b10.attention(hf,params)
            reconstructed,c=cls_contributions(b10.attn,hb)
            torch.testing.assert_close(reconstructed,ab,atol=0,rtol=0)
            save('attention_reconstruction_error',torch.max(torch.abs(reconstructed-ab)),trace)
            hidden={'base':complete_block(b10,xb,ab),'full':complete_block(b10,xf,af),
                    'attention_only':complete_block(b10,xb,af),'residual_only':complete_block(b10,xf,ab),
                    'zero':complete_block(b10,xb,ab.float())}
            relative=(hf-hb).norm(dim=-1)/hb.norm(dim=-1).clamp_min(1e-12)
            save('LN_relative_per_image_mean',relative[1:].mean(0),trace)
            save('attention_CLS_relative_change',(af[0].float()-ab[0].float()).norm(dim=-1)/ab[0].float().norm(dim=-1),trace)
            save('block10_CLS_change',(hidden['full'][0]-hidden['base'][0]).norm(dim=-1),trace)
            for name,mask in group_masks.items():
                delta,target,valid=delivered_delta(c,torch.as_tensor(mask[start:stop],device='cuda'),ab[0],fraction)
                changed=ab.float().clone();changed[0]+=delta
                save('target_'+name,target,trace);save('valid_'+name,valid,trace)
                save('realized_'+name,(changed[0]-ab[0].float()).norm(dim=-1),trace)
                hidden['value_'+name]=complete_block(b10,xb,changed)
                if name=='high':
                    reverse=ab.float().clone();reverse[0]-=delta
                    hidden['value_reverse_high']=complete_block(b10,xb,reverse)
            # Native block replay is a separate reference for the manual split.
            for name,inp in [('native_base',xb),('native_full',xf)]:
                params.aux_container={'visual_block_id':10}
                hidden[name]=b10(inp,True,params)
            for name,hd in hidden.items():
                z=finish(hd)
                # Match CustomCLIP's normalization and classifier outside autocast.
                with torch.amp.autocast('cuda',enabled=False):
                    z=z/z.norm(dim=-1,keepdim=True)
                    s=(4*z@text.t()).float()
                save(name,s,scores)
    params.aux_container={}
    scores={k:np.concatenate(v) for k,v in scores.items()}
    trace={k:np.atleast_1d(np.concatenate([np.atleast_1d(x) for x in v])) for k,v in trace.items()}
    for a,b in [('base','native_base'),('full','native_full'),('zero','base')]:
        np.testing.assert_array_equal(scores[a],scores[b])
    return scores,trace
