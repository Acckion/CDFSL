"""Same-field-of-view pixel controls and reversible CLIP position interpolation."""
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as VF,InterpolationMode

MEAN=[.48145466,.4578275,.40821073]
STD=[.26862954,.26130258,.27577711]


def image_views(image):
    image=image.convert('RGB')
    low=VF.center_crop(VF.resize(image,[257,257],InterpolationMode.BILINEAR),[224,224])
    high=VF.resize(image,[514,514],InterpolationMode.BILINEAR).crop((32,32,480,480))
    up=VF.resize(low,[448,448],InterpolationMode.BILINEAR)
    return {k:VF.normalize(VF.to_tensor(v),MEAN,STD) for k,v in [('native',low),('real448',high),('up448',up)]}


@contextmanager
def position_size(encoder,side):
    original=encoder.positional_embedding
    count=side//16
    if count*count+1==len(original):
        yield
        return
    patch=original[1:].float().reshape(14,14,-1).permute(2,0,1).unsqueeze(0)
    patch=F.interpolate(patch,size=(count,count),mode='bicubic',align_corners=False)
    patch=patch.squeeze(0).permute(1,2,0).reshape(count*count,-1)
    position=torch.cat([original[:1].float(),patch]).to(original.dtype)
    encoder.positional_embedding=torch.nn.Parameter(position,requires_grad=False)
    try:yield
    finally:encoder.positional_embedding=original


@torch.no_grad()
def capture(model,params,images,side,batch_size):
    model.eval();vectors=[];scores=[]
    def hook(_m,_args,out):vectors.append(F.normalize(out.detach().float(),dim=-1).cpu().numpy())
    handle=model.image_encoder.register_forward_hook(hook)
    try:
        with position_size(model.image_encoder,side):
            for b in images.split(batch_size):
                params.aux_container={}
                scores.append(model(b.cuda(),params=params).float().cpu().numpy())
    finally:
        handle.remove();params.aux_container={}
    return np.concatenate(scores),np.concatenate(vectors)
