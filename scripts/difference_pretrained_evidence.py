"""Frozen official FGAesQ observer; no target fitting beyond fixed ridge readouts."""
import ast
import copy
import importlib.util
import math
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def models(reference,original_state,checkpoint):
    """Use inspected official sources; stub clip.load only to prevent implicit download."""
    clean=load_module(reference/'openai_clip_model.py','cdfsl_clean_openai_reference')
    prior=sys.modules.get('clip');stub=ModuleType('clip');sys.modules['clip']=stub
    try:
        module=load_module(reference/'FGAesQ_Inference/utils/FGAesQ.py','cdfsl_fgaesq_reference')
        out=[]
        for kind in ['Fine','OriginalPath']:
            backbone=clean.build_model(copy.copy(original_state)).float()
            stub.load=lambda *_args,**_kw:(backbone,None)
            model=module.FGAesQ(pretrained_path=None)
            model.load_state_dict(checkpoint,strict=True)
            if kind=='OriginalPath':
                visual={k[len('visual.'):]:v.float() for k,v in original_state.items() if k.startswith('visual.')}
                model.clip_model.visual.load_state_dict(visual,strict=True)
                for k,v in model.clip_model.visual.state_dict().items():torch.testing.assert_close(v,visual[k],atol=0,rtol=0)
            model.eval().requires_grad_(False);out.append(model)
        fine,control=out
        for key,value in fine.state_dict().items():
            if not (key.startswith(('clip_model.visual.','ln_pre.','ln_post.','transformer.')) or key=='proj'):
                torch.testing.assert_close(value,control.state_dict()[key],atol=0,rtol=0)
        assert fine.proj is fine.clip_model.visual.proj and control.proj is control.clip_model.visual.proj
        return {'Fine':fine,'OriginalPath':control}
    finally:
        if prior is None:sys.modules.pop('clip',None)
        else:sys.modules['clip']=prior

def pack(x,position,unpad=False):
    """224 crops, original row-major patches, common position interpolation and512padding."""
    assert x.shape[-3:]==(3,224,224) and x.ndim==4
    n=len(x);length=197 if unpad else 512
    a=x.unfold(2,16,16).unfold(3,16,16).permute(0,2,3,1,4,5).reshape(n,196,3,16,16)
    patches=torch.zeros(n,length,3,16,16,dtype=x.dtype,device=x.device);patches[:,1:197]=a
    position=position.float().to(x.device)
    if unpad:pos=position
    else:
        image=position[1:].reshape(1,14,14,768).permute(0,3,1,2)
        image=F.interpolate(image,scale_factor=(14.1/14,14.1/14),mode='bicubic',align_corners=False)
        pos=torch.cat([position[:1],image.permute(0,2,3,1).reshape(196,768)],0)
    positions=torch.zeros(length,768,dtype=torch.float32,device=x.device);positions[:197]=pos
    mask=torch.zeros(n,length,device=x.device);mask[:,197:]=9
    return patches,positions.unsqueeze(0).expand(n,-1,-1),mask

def original_pack_reference(reference,x,position):
    """Execute only inspected original pure-tensor packing functions; avoid image fallback/import effects."""
    path=reference/'FGAesQ_Inference/utils/data_utils.py';tree=ast.parse(path.read_text());names={'add_padding','image_to_patches','interpolate_positional_embedding','padding'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==4
    namespace={'torch':torch,'nn':nn,'math':math};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    path=reference/'FGAesQ_Inference/utils/DiffToken.py';tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DiffToken');method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='process_small_image')
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),namespace)
    obj=SimpleNamespace(patch_size=16,patch_stride=16,pos_embeds={},pos_embed=position.unsqueeze(0),interpolate_offset=.1,hidden_size=512)
    return namespace['process_small_image'](obj,x)

@torch.no_grad()
def observe(model,packed):
    patches,positions,masks=packed
    features,(logits,score)=model(patches,positions,masks.clone(),flag=True)
    assert features.shape==(len(patches),512) and logits.shape==(len(patches),10)
    assert all(torch.isfinite(v).all() for v in [features,logits,score])
    probabilities=logits.softmax(-1)
    torch.testing.assert_close(score,(probabilities*torch.arange(1,11,device=logits.device)).sum(-1,keepdim=True),atol=1e-6,rtol=1e-6)
    return F.normalize(features.float(),dim=-1).cpu().numpy(),F.normalize(probabilities.float(),dim=-1).cpu().numpy()

def readouts(j,f0,fine,control,iqa):
    from layer_information import linear_ridge
    d=dict(J=np.asarray(j,np.float64),F0=np.asarray(f0,np.float64),Fine=np.asarray(fine,np.float64),OriginalPath=np.asarray(control,np.float64))
    d['J_copy']=np.concatenate([d['J'],d['J']],1)/np.sqrt(2)
    for name,branch in [('J_F0',d['F0']),('J_Fine',d['Fine']),('J_OriginalPath',d['OriginalPath']),('J_IQA',iqa)]:d[name]=np.concatenate([d['J'],branch],1)/np.sqrt(2)
    scores={name:linear_ridge(v,np.repeat(np.arange(5),5),1) for name,v in d.items()}
    scores['J_lambda2']=linear_ridge(d['J'],np.repeat(np.arange(5),5),2)
    np.testing.assert_allclose(scores['J'],scores['J_copy'],atol=2e-12,rtol=0)
    return scores

def summarize(rows,cfg):
    ds=list(cfg['datasets']);groups={d:[r for r in rows if r['dataset']==d] for d in ds};assert len(rows)==80 and all(len(v)==20 for v in groups.values())
    rng=np.random.default_rng(cfg['statistics']['bootstrap_seed']);draws=rng.integers(0,20,(cfg['statistics']['bootstrap_resamples'],4,20))
    def stats(fn):
        a=np.array([[fn(r) for r in groups[d]] for d in ds]);boot=np.stack([a[i][draws[:,i,:]].mean(1) for i in range(4)],1).mean(1)
        return dict(mean_pp=float(a.mean()),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].mean()) for i,d in enumerate(ds)})
    acc={k:stats(lambda r:100*r['accuracy'][k]) for k in cfg['conditions']}
    delta={k:stats(lambda r:100*(r['accuracy']['J_Fine']-r['accuracy'][k])) for k in cfg['gate']['controls']};gates={}
    for k,v in delta.items():gates['gain_'+k]=v['mean_pp']>=(cfg['gate']['IQA_gain_pp'] if k=='J_IQA' else cfg['gate']['gain_pp']);gates['CI_'+k]=v['CI95_pp'][0]>0
    vals=list(delta['native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>0 for v in vals)>=cfg['gate']['positive_domains_min'];gates['worst_domain']=min(vals)>=cfg['gate']['worst_domain_min_pp']
    return dict(accuracy=acc,primary_deltas=delta,gates=gates,continue_gate_passed=all(gates.values()),secondary_winner_promoted=False,objective_causality_not_established=True)
