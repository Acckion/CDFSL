"""Bounded paired relation pilot; target query labels enter evaluation only."""
import argparse
import atexit
import copy
import gc
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
import compare_adaptation as base
from relation_features import (fit_support_pca, project, edges, descriptors,
                               prototype_scores, standardize_scores)


@torch.no_grad()
def extract(model, params, images, batch_size):
    model.eval()
    block = model.image_encoder.transformer.resblocks[-1]
    logits, features = [], []
    for batch in images.split(batch_size):
        captured = []
        hook = block.register_forward_hook(lambda m, i, o: captured.append(o.detach()))
        try:
            params.aux_container = {}
            scores = model(batch, params=params)
            x = captured[0].transpose(0, 1)[:, 1:].float()
            ln = model.image_encoder.ln_post
            x = F.layer_norm(x, ln.normalized_shape, ln.weight.float(), ln.bias.float(), ln.eps)
            logits.append(scores.float().cpu()); features.append(x)
        finally:
            hook.remove()
    params.aux_container = {}
    result = torch.cat(logits), torch.cat(features)
    if not all(torch.isfinite(t).all() for t in result):
        raise ValueError('Nonfinite feature or score')
    return result


@torch.no_grad()
def diagnose(model, params, support, query, shot, batch_size, seed, verify=False):
    _, sf = extract(model, params, support, batch_size)
    native, qf = extract(model, params, query, batch_size)
    if verify:
        torch.testing.assert_close(native, base.predict(model, params, query, batch_size), rtol=0, atol=0)
    fit = fit_support_pca(sf)
    sz, qz = project(sf, fit), project(qf, fit)
    graph = edges(sf.shape[1])
    sd = descriptors(sz, graph, seed)
    qd = descriptors(qz, graph, seed+1)
    labels = torch.arange(5, device=sf.device).repeat_interleave(shot)
    scores = {'B0_baseline': native}
    for name in sd:
        raw = prototype_scores(sd[name], qd[name], labels).cpu()
        scores[name] = raw
        scores['fused_'+name] = standardize_scores(native) + standardize_scores(raw)
    diagnostics = {'baseline_logits_unchanged_check': 'passed' if verify else 'checked in first episode and smoke',
                   'pca_basis_sha256': __import__('hashlib').sha256(fit[1].numpy().tobytes()).hexdigest(),
                   'pca_fit_support_patches': len(sf)*sf.shape[1],
                   'descriptor_dimensions': {n: x.shape[-1] for n,x in sd.items()},
                   'query_B3_B4_mean_cosine': float((qd['B3_organization']*qd['B4_shuffled']).sum(-1).mean()),
                   'near_edge_count': len(graph[0]), 'far_edge_count': len(graph[1])}
    return scores, diagnostics


def evaluate(scores, target):
    result = {}
    baseline = scores['B0_baseline'].argmax(-1)
    for name, value in scores.items():
        pred = value.argmax(-1)
        result[name] = {'accuracy_pct': float((pred==target).float().mean()*100),
                        'corrected_baseline_errors': int(((baseline!=target)&(pred==target)).sum()),
                        'harmed_baseline_correct': int(((baseline==target)&(pred!=target)).sum()),
                        'predictions': pred.tolist(), 'scores': value.tolist()}
    return result


def summarize(out, metadata):
    result = {'status': metadata['status'], 'smoke_only': metadata['smoke_only'],
              'run': str(out.relative_to(base.ROOT)), 'settings': metadata['settings'],
              'ci_definition': '1.96 * population episode std / sqrt(N); paired differences use episodes, not images',
              'conditions': []}
    for dataset in base.DATASETS.values():
        for shot in [1,5]:
            records = [json.loads((out/r['file']).read_text()) for r in metadata['completed']
                       if r['dataset']==dataset and r['shot']==shot]
            if not records: continue
            for stage in ['initial','adapted']:
                methods = {}
                for name in records[0][stage]['evaluation']:
                    entries = [r[stage]['evaluation'][name] for r in records]
                    methods[name] = {'accuracy': base.mean_ci([r['accuracy_pct'] for r in entries]),
                                     'corrected': sum(r['corrected_baseline_errors'] for r in entries),
                                     'harmed': sum(r['harmed_baseline_correct'] for r in entries)}
                pairs = [('B2_covariance','B1_attribute'),('B3_organization','B1_attribute'),
                         ('B3_organization','B4_shuffled'),('B3_organization','B5_random_graph')]
                pairs += [('fused_'+n,'B0_baseline') for n in ['B1_attribute','B2_covariance','B3_organization','B4_shuffled','B5_random_graph']]
                diffs = {a+'_minus_'+b:base.mean_ci([r[stage]['evaluation'][a]['accuracy_pct']-r[stage]['evaluation'][b]['accuracy_pct'] for r in records]) for a,b in pairs}
                result['conditions'].append({'dataset':dataset,'shot':shot,'stage':stage,'episodes':len(records),
                                             'methods':methods,'paired_differences_pp':diffs})
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cpu','cuda'],default='cuda')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--real-smoke',action='store_true')
    p.add_argument('--episodes',type=int,default=10)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--datasets',nargs='+',choices=base.DATASETS,default=list(base.DATASETS))
    p.add_argument('--shots',nargs='+',type=int,choices=[1,5],default=[1,5])
    args=p.parse_args()
    if not 1<=args.episodes<=10 or not 1<=args.steps<=100: p.error('Budget bounds exceeded')
    if args.smoke and (args.steps>3 or args.episodes>1): p.error('Random smoke <=3 steps, one episode')
    torch.set_num_threads(2)
    if args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    from clip.model import CLIP, build_model
    from coop_lora_trainer import CustomCLIP
    from data.datamgr import TransformLoader
    from loralib.utils import apply_lora
    config_path=base.ROOT/'experiments/configs/relation_diagnostic_pilot.json'
    config=json.loads(config_path.read_text())
    weights=base.ROOT/'experiments/weights/ViT-B-16.pt'
    weight_hash=None if args.smoke else base.sha256(weights)
    if not args.smoke and weight_hash!=base.OFFICIAL_SHA256: raise ValueError('CLIP hash mismatch')
    state=None if args.smoke else torch.jit.load(str(weights),map_location='cpu').state_dict()
    transform=TransformLoader(224).get_composed_transform(aug=False)
    out=base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_relations')
    out.mkdir()
    started=time.monotonic()
    metadata={'status':'running','smoke_only':args.smoke or args.real_smoke,'command':sys.argv,
              'settings':dict(config, **vars(args)), 'weights_sha256':weight_hash,
              'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),
              'torch':torch.__version__,'python':sys.version,'cuda_build':torch.version.cuda,
              'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
              'gpu':torch.cuda.get_device_name() if args.device=='cuda' else None,
              'completed':[],'failures':[]}
    metadata['imported_python_sha256'] = {
        str(path.relative_to(base.ROOT)): base.sha256(path)
        for path in sorted((base.ROOT/'clip_baseline').rglob('*.py'))}
    def save():
        metadata['elapsed_seconds']=time.monotonic()-started
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        summarize(out,metadata)
    def finalize():
        if metadata['status']=='running': metadata['status']='incomplete'; save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM,lambda s,f: (_ for _ in ()).throw(KeyboardInterrupt('Time budget or SIGTERM')))
    for source in [Path(__file__),Path(__file__).with_name('relation_features.py'),Path(base.__file__),config_path]:
        (out/source.name).write_bytes(source.read_bytes())
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    if args.device=='cuda': (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    print(out,flush=True); save()
    try:
        for dataset in args.datasets:
            for shot in args.shots:
                ip=base.ROOT/'datasets'/dataset/'novel.json'
                mp=ip.with_name(f'episodes_{shot}shot_seed0.json')
                index,manifest=base.load_manifest(ip,mp)
                audit=json.loads(ip.with_name('audit.json').read_text())
                if not audit.get('image_decode_verified') or audit['index_sha256']!=base.sha256(ip): raise ValueError('Data audit mismatch')
                phrases=base.EUROSAT_PROMPTS if dataset=='EuroSAT' else base.ISIC_PROMPTS if dataset=='ISIC' else index['label_names']
                for eid in range(args.episodes):
                    if time.monotonic()-started>=3600: raise TimeoutError('60 minute budget reached')
                    epstart=time.monotonic()
                    if args.device=='cuda': torch.cuda.reset_peak_memory_stats()
                    episode=manifest['episodes'][eid]
                    selected=copy.deepcopy(episode)
                    if args.smoke or args.real_smoke: selected['query']=[row[:1] for row in episode['query']]
                    params=base.baseline_options(shot); params.total_epoch=args.steps
                    if args.smoke: params.r=2
                    base.set_seed(eid)
                    backbone=CLIP(32,224,12,64,16,77,49408,64,1,12) if args.smoke else build_model(copy.deepcopy(state))
                    apply_lora(params,backbone)
                    model=CustomCLIP(params,[phrases[c] for c in episode['class_ids']],backbone,params)
                    if args.device=='cpu': model.float(); model.dtype=model.text_encoder.dtype=torch.float32
                    model.to(args.device)
                    support=base.read_images(index,selected,transform,'support').to(args.device)
                    query=base.read_images(index,selected,transform,'query').to(args.device)
                    ids=[i for rows in [selected['support'],selected['query']] for row in rows for i in row]
                    record={'dataset':base.DATASETS[dataset],'shot':shot,'episode_id':eid,
                            'initialization_seed':eid,'adaptation_seed':100000000+eid,
                            'assignments':selected,'manifest_sha256':base.sha256(mp),'index_sha256':base.sha256(ip),
                            'audit':audit,'selected_image_sha256':{index['image_names'][i]:base.sha256(index['image_names'][i]) for i in ids},
                            'class_phrases':[phrases[c] for c in episode['class_ids']],
                            'baseline_options':{k:v for k,v in vars(params).items() if k!='aux_container'}}
                    for stage in ['initial','adapted']:
                        if stage=='adapted':
                            record['training']=base.train_support(model,params,support,torch.arange(5,device=args.device).repeat_interleave(shot),'joint',args.steps,100000000+eid)
                            record['trainable_names']=[n for n,v in model.named_parameters() if v.requires_grad]
                        scores,diag=diagnose(model,params,support,query,shot,8,200000000+eid,verify=eid==0)
                        target=torch.arange(5).repeat_interleave(len(selected['query'][0]))
                        record[stage]={'diagnostics':diag,'evaluation':evaluate(scores,target)}
                    record['elapsed_seconds']=time.monotonic()-epstart
                    record['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated() if args.device=='cuda' else None
                    file=f'{dataset}_{shot}shot_episode{eid}.json'
                    (out/file).write_text(json.dumps(record,indent=2)+'\n')
                    metadata['completed'].append({k:record[k] for k in ['dataset','shot','episode_id','elapsed_seconds','peak_gpu_memory_bytes']} | {'file':file})
                    save()
                    print(json.dumps({'dataset':record['dataset'],'shot':shot,'episode':eid,'seconds':record['elapsed_seconds'],'completed':len(metadata['completed'])}),flush=True)
                    del model,backbone,support,query,params,scores
                    gc.collect()
                    if args.device=='cuda': torch.cuda.empty_cache()
        metadata['status']='completed'; save(); print('completed',flush=True)
    except BaseException as exc:
        metadata['status']='incomplete' if isinstance(exc,(KeyboardInterrupt,TimeoutError)) else 'failed'
        metadata['failures'].append({'type':type(exc).__name__,'message':str(exc)})
        save(); raise


if __name__=='__main__': main()
