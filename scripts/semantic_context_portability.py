"""Fixed text views and common-precision readout; no query labels or optimization."""
import numpy as np
import torch
import torch.nn.functional as F

VIEWS=('base','generic','domain','wrong_domain')
def prompt_strings(task,cfg):
    domains=list(cfg['datasets']);d=task['dataset'];nxt=domains[(domains.index(d)+1)%len(domains)]
    return {v:[cfg['prompts'][v].format(**{'class':c.replace('_',' '), 'domain':cfg['domain_words'][d], 'next_domain':cfg['domain_words'][nxt]}) for c in task['class_names']] for v in VIEWS}

def prompt_buffers(strings,embedding_weight,n_ctx):
    from clip import clip
    tokens=clip.tokenize(strings,truncate=False)
    assert tokens.shape==(5,77) and (tokens.argmax(-1)<76).all()
    embedding=F.embedding(tokens,embedding_weight).half()
    return tokens,embedding[:,:1],embedding[:,1+n_ctx:]

def install(model,buffers):
    tokens,prefix,suffix=buffers;p=model.prompt_learner
    assert p.class_token_position=='end' and p.n_ctx==4
    p.token_prefix=prefix.to(p.ctx.device);p.token_suffix=suffix.to(p.ctx.device)
    p.tokenized_prompts=tokens.to(p.ctx.device);model.tokenized_prompts=p.tokenized_prompts

@torch.no_grad()
def extract_text(model,params):
    assert not model.training
    params.aux_container={}
    with torch.amp.autocast('cuda',dtype=torch.float16):
        raw=model.text_encoder(model.prompt_learner(),model.tokenized_prompts,params=params)
    assert raw.shape==(5,512) and torch.isfinite(raw).all()
    out=raw.detach().cpu();params.aux_container={}
    return out

def unit(a):
    a=np.asarray(a,np.float64);return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

def readouts(features,texts):
    """Exactly the imported half normalization, scalar order and batch10 matmul."""
    out={}
    for f in ['F0','Ft']:
        image=torch.from_numpy(features[f]).cuda()
        assert image.dtype==torch.float16
        for t in ['T0','Tt']:
            for v in VIEWS:
                raw=torch.from_numpy(texts[t+'_'+v]).cuda()
                z=raw/raw.norm(dim=-1,keepdim=True)
                out[f+'_'+t+'_'+v]=torch.cat([(4*(x/x.norm(dim=-1,keepdim=True)))@z.T for x in image.split(10)]).float().cpu().numpy()
    return out

def gram_change(texts,state,view):
    def gram(raw):
        z=unit(raw);z=unit(z-z.mean(0,keepdims=True));return z@z.T
    a=gram(texts[state+'_base']);b=gram(texts[state+'_'+view]);m=~np.eye(5,dtype=bool)
    return float(np.sqrt(np.square(a-b)[m].mean()))

def ridge(features):
    """Primal free-intercept ridge, fitting only the first25 support rows."""
    from layer_information import linear_ridge
    return linear_ridge(features,np.repeat(np.arange(5),5),1.)

def summarize(rows,cfg):
    ds=list(cfg['datasets']);keys=list(rows[0]['accuracy']);by={d:[r for r in rows if r['dataset']==d] for d in ds}
    assert len(rows)==80 and all(len(x)==20 for x in by.values())
    rng=np.random.default_rng(cfg['statistics']['bootstrap_seed']);draws=rng.integers(0,20,(cfg['statistics']['bootstrap_resamples'],4,20))
    def stats(values):
        a=np.stack([[values(r) for r in by[d]] for d in ds]);boot=np.stack([a[i][draws[:,i,:]].mean(1) for i in range(4)],axis=1).mean(1)
        return dict(mean_pp=float(a.mean()),paired_CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].mean()) for i,d in enumerate(ds)})
    means={k:stats(lambda r:100*r['accuracy'][k]) for k in keys}
    primary='Ft_Tt_domain';controls=['Ft_Tt_base','native','Ft_Tt_generic','Ft_Tt_wrong_domain']
    deltas={k:stats(lambda r:100*(r['accuracy'][primary]-r['accuracy'][k])) for k in controls}
    g=cfg['utility_gates_all_required'];gates={}
    for k in controls:
        threshold=g['minimum_gain_over_base_and_native_pp'] if k in ['Ft_Tt_base','native'] else g['minimum_gain_over_generic_and_wrong_domain_pp']
        gates['gain_'+k]=deltas[k]['mean_pp']>=threshold
        gates['CI_'+k]=deltas[k]['paired_CI95_pp'][0]>0
    a=list(deltas['Ft_Tt_base']['by_dataset_pp'].values());gates['positive_domains']=sum(v>0 for v in a)>=g['positive_domains_vs_base_minimum'];gates['worst_domain']=min(a)>=g['worst_domain_vs_base_min_pp']
    fragile=stats(lambda r:100*((r['accuracy']['Ft_Tt_base']-r['accuracy']['Ft_Tt_generic'])-(r['accuracy']['F0_T0_base']-r['accuracy']['F0_T0_generic'])))
    fg=dict(mean=fragile['mean_pp']>=3,CI=fragile['paired_CI95_pp'][0]>0,positive_domains=sum(v>0 for v in fragile['by_dataset_pp'].values())>=3)
    return dict(accuracy=means,primary_deltas=deltas,utility_gates=gates,utility_gate_passed=all(gates.values()),secondary_excess_generic_penalty=fragile,secondary_fragility_gates=fg,secondary_interesting_portability_signal=all(fg.values()),secondary_is_not_method_winner=True,query_label_tuning=False)
