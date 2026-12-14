"""Bounded joint CoOp+LoRA replication with strict 3/1/1 support isolation."""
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
from datetime import datetime, timezone
import torch
import compare_adaptation as base
from content_exchange import unit
from predictive_units import split_ids, fold_predict, METHODS
from relation_features import standardize_scores


def adapt_discovery(model, params, support, fold, eid, steps):
    discovery, validation, held = split_ids(fold)
    assert not set(discovery.tolist()) & set(torch.cat([validation, held]).tolist())
    training = base.train_support(model, params, support[discovery.to(support.device)],
                                  (discovery//5).to(support.device), 'joint', steps,
                                  100000000+eid)
    return training


@torch.no_grad()
def extract(model, params, images, verify=False):
    model.eval()
    patches, features, logits = [], [], []
    for batch in images.split(8):
        captured = {}
        h1 = model.image_encoder.transformer.resblocks[7].register_forward_hook(
            lambda m, i, o: captured.update(patches=o.detach().transpose(0, 1)[:, 1:]))
        h2 = model.image_encoder.register_forward_hook(
            lambda m, i, o: captured.update(features=o.detach()))
        try:
            params.aux_container = {}
            logits.append(model(batch, params=params).float().cpu())
            patches.append(captured['patches'].float().cpu())
            features.append(unit(captured['features'].float()).cpu())
        finally:
            h1.remove(); h2.remove()
    params.aux_container = {}
    result = torch.cat(patches), torch.cat(features), torch.cat(logits)
    if not all(torch.isfinite(x).all() for x in result):
        raise ValueError('Nonfinite extraction')
    if verify:
        torch.testing.assert_close(result[2], base.predict(model, params, images, 8), rtol=0, atol=0)
    return result


def readouts(fold, native):
    scores = {'Joint3': native}
    for name in METHODS:
        row = fold['methods'][name]
        votes, globals_ = row.pop('all_votes'), row.pop('all_global_scores')
        # Borda votes in [0,4]; only exact vote ties receive a tiny global tie-break.
        # Predictions are verified against the original lexicographic implementation.
        pred = globals_.masked_fill(votes != votes.max(-1, keepdim=True).values, -torch.inf).argmax(-1)
        scores[name] = (votes, globals_, pred)
        scores['Fused_'+name] = standardize_scores(native) + standardize_scores(votes)
    return scores


def evaluate_folds(folds, qcount):
    evaluations = {}
    labels = torch.arange(5).repeat_interleave(qcount)
    for name in folds[0]['readouts']:
        values = [f['readouts'][name] for f in folds]
        if isinstance(values[0], tuple):
            votes = torch.stack([v[0][5:] for v in values]).mean(0)
            global_scores = torch.stack([v[1][5:] for v in values]).mean(0)
            pred = global_scores.masked_fill(votes != votes.max(-1, keepdim=True).values, -torch.inf).argmax(-1)
            outer = torch.cat([v[2][:5] for v in values])
            query_scores = votes
        else:
            query_scores = torch.stack([v[5:] for v in values]).mean(0)
            pred = query_scores.argmax(-1)
            outer = torch.cat([v[:5].argmax(-1) for v in values])
        evaluations[name] = {'query_predictions': pred.tolist(), 'query_scores': query_scores.tolist(),
                             'query_accuracy': float((pred==labels).float().mean()*100),
                             'outer_predictions': outer.tolist(),
                             'outer_accuracy': float((outer==torch.arange(5).repeat(len(folds))).float().mean()*100)}
    return evaluations


def summarize(records):
    result = {'conditions': [], 'ci_definition': '1.96 * population episode std / sqrt(N); exploratory episode-paired intervals'}
    for dataset in base.DATASETS.values():
        rows = [r for r in records if r['dataset']==dataset]
        if not rows: continue
        methods = {name: {metric: base.mean_ci([r['evaluation'][name][metric] for r in rows])
                         for metric in ['query_accuracy', 'outer_accuracy'] if metric in rows[0]['evaluation'][name]}
                   for name in rows[0]['evaluation']}
        pairs = [('Validation1','Global4'),('AllMean','Global4'),('Validation1','AllMean')]
        pairs += [('Fused_'+n,b) for n in METHODS for b in ['Joint3','Joint5_reference']]
        result['conditions'].append({'dataset': dataset, 'episodes': len(rows), 'methods': methods,
            'paired_query_differences_pp': {a+'_minus_'+b:base.mean_ci([
                r['evaluation'][a]['query_accuracy']-r['evaluation'][b]['query_accuracy'] for r in rows]) for a,b in pairs}})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--real-smoke', action='store_true')
    p.add_argument('--datasets', nargs='+', choices=base.DATASETS, default=list(base.DATASETS))
    p.add_argument('--episodes', type=int, default=2)
    p.add_argument('--steps', type=int, default=100)
    args = p.parse_args()
    if not 1<=args.episodes<=2 or not 1<=args.steps<=100: p.error('Pilot budget exceeded')
    if args.real_smoke and (args.episodes!=1 or args.steps>2): p.error('Smoke requires one episode, <=2 steps')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: no training launched. Restore GPU access before real-weight smoke/full run.')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory)
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    from data.datamgr import TransformLoader
    config_path = base.ROOT/'experiments/configs/adapted_units_pilot.json'
    weights = base.ROOT/'experiments/weights/ViT-B-16.pt'
    if base.sha256(weights)!=base.OFFICIAL_SHA256: raise ValueError('Weight hash mismatch')
    state = torch.jit.load(str(weights), map_location='cpu').state_dict()
    transform = TransformLoader(224).get_composed_transform(aug=False)
    out = base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_adapted_units')
    out.mkdir(); started=time.monotonic(); records=[]
    metadata = {'status':'running','smoke_only':args.real_smoke,'command':sys.argv,
                'settings':dict(json.loads(config_path.read_text()),**vars(args)),
                'weights_sha256':base.sha256(weights),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),
                'python':sys.version,'torch':torch.__version__,'cuda_build':torch.version.cuda,
                'gpu':torch.cuda.get_device_name(),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                'preprocessing':repr(transform),'completed':[],'failures':[]}
    metadata['imported_python_sha256']={str(x.relative_to(base.ROOT)):base.sha256(x) for x in sorted((base.ROOT/'clip_baseline').rglob('*.py'))}
    for source in [Path(__file__), Path(base.__file__), config_path, *[Path(__file__).with_name(n) for n in ['predictive_units.py','content_exchange.py','relation_features.py']]]:
        (out/source.name).write_bytes(source.read_bytes())
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    def save():
        metadata['elapsed_seconds']=time.monotonic()-started
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        (out/'summary.json').write_text(json.dumps(summarize(records),indent=2)+'\n')
    def finalize():
        if metadata['status']=='running': metadata['status']='incomplete'; save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM,lambda s,f: (_ for _ in ()).throw(KeyboardInterrupt('Time bound/SIGTERM')))
    print(out,flush=True); save()
    try:
        for dataset in args.datasets:
            ip=base.ROOT/'datasets'/dataset/'novel.json'; mp=ip.with_name('episodes_5shot_seed0.json')
            index,manifest=base.load_manifest(ip,mp)
            audit=json.loads(ip.with_name('audit.json').read_text())
            if not audit.get('image_decode_verified') or audit['index_sha256']!=base.sha256(ip): raise ValueError('Data audit mismatch')
            phrases=base.EUROSAT_PROMPTS if dataset=='EuroSAT' else base.ISIC_PROMPTS if dataset=='ISIC' else index['label_names']
            for eid in range(args.episodes):
                ep=copy.deepcopy(manifest['episodes'][eid])
                if args.real_smoke: ep['query']=[r[:1] for r in ep['query']]
                support=base.read_images(index,ep,transform,'support').cuda()
                query=base.read_images(index,ep,transform,'query').cuda()
                folds=[]; trainings=[]; checks=[]; epstart=time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                for fold in [*(range(1 if args.real_smoke else 5)),None]:
                    if time.monotonic()-started>3570: raise TimeoutError('60 minute budget reached')
                    # Fresh construction resets both merged LoRA state and prompt context.
                    base.set_seed(eid)
                    params=base.baseline_options(5); params.total_epoch=args.steps
                    backbone=build_model(copy.deepcopy(state)); apply_lora(params,backbone)
                    model=CustomCLIP(params,[phrases[c] for c in ep['class_ids']],backbone,params).cuda()
                    if fold is None:
                        training=base.train_support(model,params,support,torch.arange(5,device='cuda').repeat_interleave(5),'joint',args.steps,100000000+eid)
                        _,_,native=extract(model,params,query,verify=True)
                        reference={'query_predictions':native.argmax(-1).tolist(),'query_scores':native.tolist(),
                                   'query_accuracy':float((native.argmax(-1)==torch.arange(5).repeat_interleave(len(ep['query'][0]))).float().mean()*100)}
                    else:
                        training=adapt_discovery(model,params,support,fold,eid,args.steps)
                        st,sf,sl=extract(model,params,support,verify=True)
                        qt,qf,ql=extract(model,params,query,verify=True)
                        result=fold_predict(st,sf,qt,qf,fold,eid,retain_readouts=True)
                        _,_,held=split_ids(fold)
                        result['readouts']=readouts(result,torch.cat([sl[held],ql]))
                        folds.append(result)
                    trainings.append({'fold':fold,'training':training,'trainable_names':[n for n,v in model.named_parameters() if v.requires_grad]})
                    checks.append({'fold':fold,'native_hook_vs_original':'exact match'})
                    options={k:v for k,v in vars(params).items() if k!='aux_container'}
                    del model,backbone,params; gc.collect(); torch.cuda.empty_cache()
                evaluation=evaluate_folds(folds,len(ep['query'][0])); evaluation['Joint5_reference']=reference
                for f in folds:
                    del f['readouts']
                    for v in f['methods'].values(): del v['query_votes'],v['query_global_scores']
                ids=[i for split in ['support','query'] for row in ep[split] for i in row]
                record={'dataset':base.DATASETS[dataset],'episode_id':eid,'assignments':ep,'folds':folds,
                        'training':trainings,'evaluation':evaluation,'checks':checks,'baseline_options':options,
                        'initialization_seed':eid,'adaptation_seed':100000000+eid,
                        'class_phrases':[phrases[c] for c in ep['class_ids']],
                        'index_sha256':base.sha256(ip),'manifest_sha256':base.sha256(mp),'audit':audit,
                        'selected_image_sha256':{index['image_names'][i]:base.sha256(index['image_names'][i]) for i in ids},
                        'elapsed_seconds':time.monotonic()-epstart,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated()}
                file=f'{dataset}_5shot_episode{eid}.json'; (out/file).write_text(json.dumps(record,indent=2)+'\n')
                records.append(record); metadata['completed'].append({'dataset':record['dataset'],'episode_id':eid,'file':file})
                save(); print(json.dumps({'completed':len(records),'dataset':record['dataset'],'episode':eid}),flush=True)
                del support,query; gc.collect(); torch.cuda.empty_cache()
        metadata['status']='completed'; save()
    except BaseException as exc:
        metadata['status']='incomplete' if isinstance(exc,(TimeoutError,KeyboardInterrupt)) else 'failed'
        metadata['failures'].append({'type':type(exc).__name__,'message':str(exc)}); save(); raise


if __name__=='__main__': main()
