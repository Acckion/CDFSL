"""Bounded source-only comparator training on audited miniImageNet arrays."""
import argparse
import atexit
import copy
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import compare_adaptation as base
from comparison_questions import ComparisonQuestions,pair_loss
from diagnose_content_exchange import prefix,suffix,cpu_float_reference
from types import SimpleNamespace


def reduce_tokens(tokens):
    n,p,d=tokens.shape
    if p!=196:raise ValueError('Expected 14x14 token grid')
    return F.avg_pool2d(tokens.transpose(1,2).reshape(n,d,14,14),2).flatten(2).transpose(1,2)


def sample(cache,generator,shot=5,query=5):
    classes=torch.randperm(len(cache['class_names']),generator=generator)[:5]
    support_ids=[];query_ids=[]
    for c in classes:
        pool=torch.where(cache['labels']==c)[0]
        ids=pool[torch.randperm(len(pool),generator=generator)[:shot+query]]
        support_ids.extend(ids[:shot].tolist());query_ids.extend(ids[shot:].tolist())
    assert not set(support_ids)&set(query_ids)
    return support_ids,query_ids,classes.tolist()


@torch.no_grad()
def make_cache(model,reference,params,transform,split,per_class,smoke,out,started,budget):
    ip=base.ROOT/'datasets/miniImageNet_source'/(split+'_dedup_v1.json')
    index=json.loads(ip.read_text());array=np.load(index['array_path'],mmap_mode='r')
    names=index['class_names'][:5] if smoke else index['class_names']
    generator=torch.Generator().manual_seed(410)
    ids=[];labels=[]
    for c,name in enumerate(names):
        pool=index['class_indices'][name]
        chosen=[pool[j] for j in torch.randperm(len(pool),generator=generator)[:per_class].tolist()]
        ids.extend(chosen);labels.extend([c]*len(chosen))
    tokens=[];features=[]
    for offset in range(0,len(ids),8):
        if time.monotonic()-started>budget-30:raise TimeoutError('Source time bound')
        images=torch.stack([transform(Image.fromarray(array[i])) for i in ids[offset:offset+8]]).cuda()
        states=prefix(model.visual,images,params);f=suffix(model.visual,states,params)
        if offset==0:
            expected=F.normalize(reference(images[:2].cpu().float()),dim=-1).cuda()
            torch.testing.assert_close(f[:2],expected,rtol=1e-4,atol=2e-5)
        tokens.append(reduce_tokens(states[:,1:]).half().cpu());features.append(f.half().cpu())
    cache={'tokens':torch.cat(tokens),'features':torch.cat(features),'labels':torch.tensor(labels),
           'class_names':names,'array_ids':ids,'index_sha256':base.sha256(ip),
           'array_sha256':index['array_sha256'],'pretrained_split_forward_parity':'passed'}
    torch.save(cache,out/(split+'_features.pt'))
    return cache


@torch.no_grad()
def validate(head,cache,count):
    generator=torch.Generator().manual_seed(920)
    records=[]
    for eid in range(count):
        s,q,classes=sample(cache,generator)
        support=cache['tokens'][s].float().cuda();query=cache['tokens'][q].float().cuda()
        labels=torch.arange(5,device='cuda').repeat_interleave(5)
        target=torch.arange(5).repeat_interleave(5)
        scores,_=head(support,query,labels)
        full=cache['features'].float()
        protos=F.normalize(full[s].reshape(5,5,-1).mean(1),dim=-1)
        native=full[q]@protos.T
        records.append({'episode_id':eid,'classes':classes,'support_cache_ids':s,'query_cache_ids':q,
            'head_accuracy':float((scores.cpu().argmax(-1)==target).float().mean()*100),
            'global_accuracy':float((native.argmax(-1)==target).float().mean()*100)})
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--real-smoke',action='store_true')
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--budget-seconds',type=int,default=2700)
    args=p.parse_args()
    if not 1<=args.steps<=600 or not 60<=args.budget_seconds<=2700:p.error('Bounded single-configuration pilot')
    if args.real_smoke and args.steps>2:p.error('Smoke <=2 steps')
    if not torch.cuda.is_available():raise RuntimeError('GPU execution environment required')
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    audit_path=base.ROOT/'datasets/miniImageNet_source/audit_dedup_v1.json'
    audit=json.loads(audit_path.read_text())
    if audit['status']!='verified' or not audit['class_splits_disjoint']:raise ValueError('Source audit failed')
    for split in ['train','validation']:
        ip=base.ROOT/'datasets/miniImageNet_source'/(split+'_dedup_v1.json');idx=json.loads(ip.read_text())
        if base.sha256(ip)!=audit['splits'][split]['index_sha256'] or base.sha256(idx['array_path'])!=idx['array_sha256']:raise ValueError('Source hashes changed')
    from clip.model import build_model
    from data.datamgr import TransformLoader
    weights=base.ROOT/'experiments/weights/ViT-B-16.pt'
    if base.sha256(weights)!=base.OFFICIAL_SHA256:raise ValueError('CLIP hash mismatch')
    started=time.monotonic()
    out=base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_comparison_questions_source');out.mkdir()
    metadata={'status':'running','smoke_only':args.real_smoke,'settings':vars(args),'command':sys.argv,
        'source_audit_sha256':base.sha256(audit_path),'weights_sha256':base.sha256(weights),
        'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),
        'python':sys.version,'torch':torch.__version__,'cuda_build':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'completed_steps':0,'failures':[],'source_subset':'32 images/train class;16 images/validation class, fixed seed410; smoke 10 images each of first5 classes',
        'checkpoint_selection':'fixed final step, no selection on target or source validation',
        'target_data_used_for_training':False,'test_split_used':False,
        'loss':'source 5-way CE + mean pair 3-way NLL; rejection supervision is out-of-pair membership, not visibility annotation'}
    config_path=base.ROOT/'experiments/configs/comparison_questions_pilot.json'
    metadata['declared_protocol']=json.loads(config_path.read_text())
    (out/config_path.name).write_bytes(config_path.read_bytes())
    def save():
        metadata['elapsed_seconds']=time.monotonic()-started
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    def finalize():
        if metadata['status']=='running':metadata['status']='incomplete';save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM,lambda s,f:(_ for _ in ()).throw(KeyboardInterrupt('Time bound')))
    sources=[Path(__file__),Path(__file__).with_name('comparison_questions.py'),Path(__file__).with_name('diagnose_content_exchange.py'),Path(__file__).with_name('content_exchange.py'),Path(base.__file__)]
    for src in sources:(out/src.name).write_bytes(src.read_bytes())
    metadata['source_sha256']={str(s.relative_to(base.ROOT)):base.sha256(s) for s in sources}
    metadata['imported_python_sha256']={str(s.relative_to(base.ROOT)):base.sha256(s) for s in (base.ROOT/'clip_baseline').rglob('*.py')}
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    print(out,flush=True);save()
    try:
        loaded=torch.jit.load(str(weights),map_location='cpu')
        model=build_model(loaded.state_dict()).float().eval().cuda();model.requires_grad_(False)
        reference=cpu_float_reference(loaded.visual);del loaded
        transform=TransformLoader(224).get_composed_transform(aug=False);metadata['preprocessing']=repr(transform)
        params=SimpleNamespace(aux_container={})
        train=make_cache(model,reference,params,transform,'train',10 if args.real_smoke else 32,args.real_smoke,out,started,args.budget_seconds)
        val=make_cache(model,reference,params,transform,'validation',10 if args.real_smoke else 16,args.real_smoke,out,started,args.budget_seconds)
        metadata['cache_sha256']={split:base.sha256(out/(split+'_features.pt')) for split in ['train','validation']}
        del model,reference,params;gc.collect();torch.cuda.empty_cache()
        base.set_seed(510);head=ComparisonQuestions().cuda()
        optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
        metadata['optimizer']={'name':'AdamW','lr':1e-3,'weight_decay':1e-4}
        metadata['trainable_parameters']=sum(v.numel() for v in head.parameters())
        generator=torch.Generator().manual_seed(710);steps=[]
        for step in range(args.steps):
            if time.monotonic()-started>args.budget_seconds-30:raise TimeoutError('Source time bound')
            s,q,classes=sample(train,generator)
            labels=torch.arange(5,device='cuda').repeat_interleave(5)
            head.train();optimizer.zero_grad(set_to_none=True)
            scores,pairs=head(train['tokens'][s].float().cuda(),train['tokens'][q].float().cuda(),labels)
            loss=F.cross_entropy(4*scores,labels)+pair_loss(pairs,labels)
            if not torch.isfinite(loss):raise ValueError('Nonfinite source loss')
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()):raise ValueError('Missing/nonfinite source gradient')
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.)
            optimizer.step();steps.append({'step':step,'loss':float(loss),'classes':classes,'support_cache_ids':s,'query_cache_ids':q})
            metadata['completed_steps']=step+1
        head.eval()
        torch.save({'state_dict':{n:v.cpu() for n,v in head.state_dict().items()},'architecture':{'width':768,'dim':128,'slots':12},
                    'training_steps':args.steps,'source_audit_sha256':metadata['source_audit_sha256'],'smoke_only':args.real_smoke},out/'head_final.pt')
        metadata['checkpoint_sha256']=base.sha256(out/'head_final.pt')
        validation=validate(head,val,2 if args.real_smoke else 40)
        (out/'training_episodes.json').write_text(json.dumps(steps)+'\n')
        (out/'source_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
        metadata['source_validation_head_mean']=sum(r['head_accuracy'] for r in validation)/len(validation)
        metadata['source_validation_global_mean']=sum(r['global_accuracy'] for r in validation)/len(validation)
        metadata['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated()
        metadata['status']='completed';save();print('completed',flush=True)
    except BaseException as exc:
        metadata['status']='incomplete' if isinstance(exc,(TimeoutError,KeyboardInterrupt)) else 'failed'
        metadata['failures'].append({'type':type(exc).__name__,'message':str(exc)});save();raise


if __name__=='__main__':main()
