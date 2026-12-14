"""Read-only, label-free audit of positive token scaling before LayerNorm."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'experiments/runs/20261018T052831_406772Z_atha_specificity'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    started = time.monotonic();torch.set_num_threads(2)
    meta = json.loads((SOURCE/'metadata.json').read_text())
    assert json.loads((SOURCE/'stage_A_audit.json').read_text())['status'] == 'passed'
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_atha_ln_transport')
    run.mkdir(exist_ok=False)
    cfg = {'study':'positive_scaling_before_pre_LN_transport','status':'post_hoc_label_free_mechanism_audit',
           'source':str(SOURCE),'script_sha256':sha(Path(__file__)),
           'imported_source_sha256':sha(ROOT/'clip_baseline/clip/model.py'),
           'CPU_seconds_limit':60,'CPU_threads':2,'GPU_seconds':0,'new_fits':0,
           'block_index':10,'tokens':'All Sum1 patches on all saved100-row episodes; CLS untouched',
           'contrast':'LN(x) versus LN(2*x), actual frozen ln_1 weight/bias and eps1e-5',
           'measurements':['relative L2 change before and after LN','exact fp16 input-cast identity',
                           'independent float64 normalization formula'],
           'labels_read':False,'decision':'No new token ranking or classifier. Original StageB stop unchanged.',
           'limits':['Tests immediate attention input only, not the residual path or later layers',
                     'Does not prove LayerNorm causes the accuracy results',
                     'Known positive-scaling invariance is not a novelty claim']}
    (run/'plan.json').write_text(json.dumps(cfg,indent=2)+'\n')
    state = torch.jit.load(str(ROOT/meta['config']['weights']),map_location='cpu').state_dict()
    key='visual.transformer.resblocks.10.ln_1.'
    gamma,beta = state[key+'weight'].float(),state[key+'bias'].float()
    assert not torch.cuda.is_initialized()
    del state
    rows = [json.loads(l) for l in (SOURCE/'A_conditions.jsonl').read_text().splitlines()]
    details=[];all_change=[];count=0;equal_cast=0;max_reference_error=0.
    for row in rows:
        if row['condition'] != 'full':continue
        p=SOURCE/row['prefix'];assert sha(p)==row['prefix_sha256']
        with np.load(p) as d:
            total=d['sum'];x=d['prefix'][1:].transpose(1,0,2)[total==1].copy()
        z=torch.from_numpy(x)
        before=F.layer_norm(z,(768,),gamma,beta,1e-5)
        after=F.layer_norm(2*z,(768,),gamma,beta,1e-5)
        delta=torch.linalg.vector_norm(after-before,dim=-1)/torch.linalg.vector_norm(before,dim=-1)
        identical=(before.half()==after.half()).all(-1)
        # Reconstruct the mean/variance formula without the torch LN helper.
        zd=x.astype(np.float64);centered=zd-zd.mean(-1,keepdims=True)
        var=(centered**2).mean(-1,keepdims=True)
        for scale,actual in [(1.,before),(2.,after)]:
            ref=scale*centered/np.sqrt(scale*scale*var+1e-5)
            ref=ref*gamma.numpy()+beta.numpy()
            error=float(np.max(np.abs(actual.numpy()-ref)))
            assert error<1e-5;max_reference_error=max(max_reference_error,error)
        values=delta.numpy();all_change.append(values);count+=len(x);equal_cast+=int(identical.sum())
        details.append({'task_id':row['task_id'],'dataset':row['dataset'],'prefix_sha256':row['prefix_sha256'],
                        'Sum1_tokens':len(x),'relative_raw_token_change':1.,
                        'mean_relative_LN_output_change':float(values.mean()),
                        'max_relative_LN_output_change':float(values.max()),
                        'identical_fp16_cast_token_fraction':float(identical.float().mean())})
    values=np.concatenate(all_change)
    result={**cfg,'per_episode':details,'Sum1_tokens':count,
            'mean_relative_LN_output_change':float(values.mean()),
            'median_relative_LN_output_change':float(np.median(values)),
            'max_relative_LN_output_change':float(values.max()),
            'identical_fp16_cast_token_fraction':equal_cast/count,
            'independent_float64_max_absolute_error':max_reference_error,
            'CPU_elapsed_seconds':time.monotonic()-started}
    assert result['CPU_elapsed_seconds']<60 and not torch.cuda.is_initialized()
    (run/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'run':str(run),**{k:v for k,v in result.items() if k in ['Sum1_tokens',
        'mean_relative_LN_output_change','max_relative_LN_output_change','identical_fp16_cast_token_fraction',
        'independent_float64_max_absolute_error','CPU_elapsed_seconds']}},ensure_ascii=False))


if __name__=='__main__':main()
