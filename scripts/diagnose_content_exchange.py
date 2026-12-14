"""Bounded frozen-CLIP content-exchange diagnostic with true image holdout."""
import argparse
import atexit
import gc
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import compare_adaptation as base
from content_exchange import unit, fit_dictionary, assign, candidates, exchange


def visual_block(block, x):
    # The imported block assumes a CoOp/LoRA attention wrapper. This frozen
    # diagnostic uses its unchanged standard CLIP weights and plain attention.
    y = block.ln_1(x)
    x = x + block.attn(y, y, y, need_weights=False)[0]
    return x + block.mlp(block.ln_2(x))


def cpu_float_reference(model):
    # Same traced-constant repair as CLIP's loader, using current PyTorch Node
    # accessors; the imported loader uses the removed node['value'] API.
    for module in model.modules():
        try:
            graph = module.graph
        except (AttributeError, RuntimeError):
            continue
        for node in graph.findAllNodes('prim::Constant'):
            if node.hasAttribute('value') and node.kindOf('value') == 's':
                if node.s('value').startswith('cuda'):
                    node.s_('value', 'cpu')
        for node in graph.findAllNodes('aten::to'):
            inputs = list(node.inputs())
            for i in [1,2]:
                if i >= len(inputs): continue
                constant = inputs[i].node()
                if constant.hasAttribute('value') and constant.kindOf('value') == 'i' and constant.i('value') == 5:
                    constant.i_('value', 6)
    return model.float().eval()


@torch.no_grad()
def prefix(visual, images, params):
    x = visual.conv1(images.to(visual.conv1.weight.dtype))
    x = x.flatten(2).transpose(1, 2)
    cls = visual.class_embedding.to(x.dtype).expand(len(x), 1, -1)
    x = visual.ln_pre(torch.cat([cls, x], 1) + visual.positional_embedding.to(x.dtype))
    x = x.transpose(0, 1)
    for i in range(8):
        params.aux_container = {'visual_block_id': i}
        x = visual_block(visual.transformer.resblocks[i], x)
    params.aux_container = {}
    return x.transpose(0, 1)


@torch.no_grad()
def suffix(visual, states, params, batch=16):
    features = []
    for chunk in states.split(batch):
        x = chunk.transpose(0, 1)
        for i in range(8, 12):
            params.aux_container = {'visual_block_id': i}
            x = visual_block(visual.transformer.resblocks[i], x)
        features.append(unit(visual.ln_post(x[0]) @ visual.proj))
    params.aux_container = {}
    result = torch.cat(features)
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite replay features')
    return result


def stats(values):
    if not values:
        return {'n': 0, 'mean': None, 'positive_fraction': None}
    x = torch.tensor(values, dtype=torch.float64)
    return {'n': len(values), 'mean': float(x.mean()),
            'positive_fraction': float((x > 0).double().mean())}


def summarize(records):
    result = {'unit_of_uncertainty': 'episode; folded interventions are correlated',
              'conditions': []}
    for dataset in base.DATASETS.values():
        group = [r for r in records if r['dataset'] == dataset]
        if not group:
            continue
        selected, control, paired, spread = [], [], [], []
        for record in group:
            effects = record['effects']
            selected.append(stats([x['contrast'] for x in effects if x['kind']=='selected'])['mean'])
            control.append(stats([x['contrast'] for x in effects if x['kind']=='random'])['mean'])
            lookup = {}
            for x in effects:
                lookup.setdefault((x['fold'],tuple(x['pair']),x['recipient']), {'selected':[], 'random':[]})[x['kind']].append(x['contrast'])
            paired_effects = [sum(v['selected'])/len(v['selected'])-sum(v['random'])/len(v['random'])
                              for v in lookup.values() if v['selected'] and v['random']]
            paired.append(stats(paired_effects)['mean'])
            for x in effects:
                spread.append(x['cross']['mean_displacement'] - x['same']['mean_displacement'])
        def ci(xs):
            return base.mean_ci([x for x in xs if x is not None]) if any(x is not None for x in xs) else None
        result['conditions'].append({
            'dataset':dataset, 'episodes':len(group),
            'selected_contrast_episode_mean_ci':ci(selected),
            'random_contrast_episode_mean_ci':ci(control),
            'selected_minus_random_paired_episode_mean_ci':ci(paired),
            'selected_interventions':sum(x['kind']=='selected' for r in group for x in r['effects']),
            'random_interventions':sum(x['kind']=='random' for r in group for x in r['effects']),
            'selection_slots':sum(r['selection_slots'] for r in group),
            'selected_slots_available':sum(r['selected_slots_available'] for r in group),
            'skipped_recipient_unit_comparisons':sum(r['skipped'] for r in group),
            'cross_minus_same_displacement':stats(spread),
            'query_frozen_visual_prototype_accuracy':ci([r['query_reference_accuracy'] for r in group]),
            'held_support_full_fold_accuracy':ci([r['held_support_accuracy'] for r in group]),
            'episodes_positive_selected_contrast':sum(x is not None and x>0 for x in selected),
            'episodes_positive_selected_minus_random':sum(x is not None and x>0 for x in paired)})
    return result


@torch.no_grad()
def episode_diagnostic(visual, params, states, image_features, query_features, eid, smoke, matched=False):
    # Small variable-size selections on CUDA cause many host synchronizations,
    # especially on a shared GPU. Only dense visual suffix replay needs CUDA.
    replay_device = states.device
    states, image_features, query_features = states.cpu(), image_features.cpu(), query_features.cpu()
    labels = torch.arange(5, device=states.device).repeat_interleave(5)
    all_tokens = states[:, 1:]
    effects, held_predictions, match_attempts = [], [], []
    selected_slots, skipped, available = 0, 0, 0
    for fold in range(1 if smoke else 5):
        held = torch.arange(5, device=states.device)*5+fold
        mask = torch.ones(25, dtype=torch.bool, device=states.device); mask[held] = False
        training_ids = torch.where(mask)[0]
        tokens, train_labels = all_tokens[mask], labels[mask]
        centers = fit_dictionary(tokens, seed=1729+eid*5+fold)
        train_assign, held_assign = assign(tokens, centers), assign(all_tokens[held], centers)
        protos = unit(torch.stack([image_features[mask][train_labels==c].mean(0) for c in range(5)]))
        original_scores = image_features[held] @ protos.T
        held_predictions.extend((original_scores.argmax(-1)==torch.arange(5,device=states.device)).tolist())
        pairs = [(0,1)] if smoke else list(itertools.combinations(range(5),2))
        hybrids, entries = [], []
        for a,b in pairs:
            selected, eligible = candidates(tokens, train_assign, train_labels, a, b)
            selected_slots += 3; available += len(selected)
            pool = [c for c,_ in eligible if c not in {c for c,_ in selected}]
            generator = torch.Generator().manual_seed(1729+eid*10000+fold*100+a*5+b)
            random = pool[int(torch.randint(len(pool),(1,),generator=generator))] if pool else None
            chosen = [(c,'selected',score) for c,score in selected]
            if random is not None:
                chosen.append((random,'random',dict(eligible)[random]))
            for c,kind,ranking in chosen:
                for recipient, other in [(a,b),(b,a)]:
                    source = all_tokens[held[recipient]]
                    same_ids = torch.where(train_labels==recipient)[0].tolist()
                    cross_ids = torch.where(train_labels==other)[0].tolist()
                    matching = None
                    if matched:
                        from geometry_exchange import matched_pair
                        swaps, matching = matched_pair(source,held_assign[recipient],centers,c,
                                                       tokens,train_assign,same_ids,cross_ids)
                        match_attempts.append({'fold':fold,'pair':[a,b],'recipient':int(held[recipient]),
                                               'unit':c,'kind':kind,'accepted':swaps is not None,**matching})
                        same,cross=swaps if swaps is not None else (None,None)
                    else:
                        same = exchange(source,held_assign[recipient],centers,c,tokens,train_assign,same_ids)
                        cross = exchange(source,held_assign[recipient],centers,c,tokens,train_assign,cross_ids)
                    if same is None or cross is None:
                        skipped += 1; continue
                    entry = {'fold':fold,'pair':[a,b],'recipient':int(held[recipient]),
                             'recipient_class':recipient,'other_class':other,'unit':c,
                             'kind':kind,'selection_score':ranking,
                             'original_margin':float(original_scores[recipient,recipient]-original_scores[recipient,other])}
                    if matched: entry['geometry_match']=matching
                    for condition, intervention in [('same',same),('cross',cross)]:
                        swapped, details = intervention
                        details['donor_id'] = int(training_ids[details['donor_id']])
                        assert details['donor_id'] not in held.tolist()
                        # CLS and all unselected contextual patches remain unchanged.
                        hybrid = states[held[recipient]].clone(); hybrid[1:] = swapped
                        hybrids.append(hybrid); entry[condition] = details
                    entries.append(entry)
        if hybrids:
            embeddings = suffix(visual,torch.stack(hybrids).to(replay_device),params).cpu()
            predictions = embeddings @ protos.T
            for j,entry in enumerate(entries):
                a,b = entry['recipient_class'], entry['other_class']
                for offset,condition in enumerate(['same','cross']):
                    margin = float(predictions[2*j+offset,a]-predictions[2*j+offset,b])
                    entry[condition]['margin'] = margin
                    entry[condition]['margin_drop'] = entry['original_margin']-margin
                    entry[condition]['prediction'] = int(predictions[2*j+offset].argmax())
                entry['contrast'] = entry['cross']['margin_drop']-entry['same']['margin_drop']
                effects.append(entry)
    full_protos = unit(torch.stack([image_features[labels==c].mean(0) for c in range(5)]))
    qpred = (query_features @ full_protos.T).argmax(-1)
    qlabels = torch.arange(5,device=states.device).repeat_interleave(len(qpred)//5)
    return {'effects':effects,'match_attempts':match_attempts,'selection_slots':selected_slots,'selected_slots_available':available,
            'skipped':skipped,'held_support_accuracy':100*sum(held_predictions)/len(held_predictions),
            'query_reference_accuracy':float((qpred==qlabels).float().mean()*100),
            'query_reference_predictions':qpred.tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--matched',action='store_true')
    parser.add_argument('--predictive',action='store_true')
    parser.add_argument('--episodes',type=int,default=10)
    parser.add_argument('--budget-seconds',type=int,default=2700)
    parser.add_argument('--datasets',nargs='+',choices=base.DATASETS,default=list(base.DATASETS))
    args=parser.parse_args()
    if args.matched and args.predictive: parser.error('Choose one diagnostic')
    if not 1<=args.episodes<=10: parser.error('Pilot budget is at most 10 episodes/domain')
    if not 60<=args.budget_seconds<=3600: parser.error('Time budget must be 60-3600 seconds')
    torch.set_num_threads(2)
    config_path=base.ROOT/'experiments/configs'/('predictive_units_pilot.json' if args.predictive else 'geometry_exchange_pilot.json' if args.matched else 'content_exchange_pilot.json')
    config=json.loads(config_path.read_text())
    if args.device=='cuda':
        torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    weights=base.ROOT/'experiments/weights/ViT-B-16.pt'
    if base.sha256(weights)!=base.OFFICIAL_SHA256: raise ValueError('Weight hash mismatch')
    from clip.model import build_model
    from data.datamgr import TransformLoader
    loaded=torch.jit.load(str(weights),map_location='cpu')
    model=build_model(loaded.state_dict()).float().eval().to(args.device)
    reference_visual=cpu_float_reference(loaded.visual)
    del loaded
    model.requires_grad_(False)
    if args.device=='cpu': model.float()
    visual=model.visual
    params=SimpleNamespace(aux_container={})
    transform=TransformLoader(224).get_composed_transform(aug=False)
    out=base.ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+('_predictive_units' if args.predictive else '_geometry_exchange' if args.matched else '_content_exchange'))
    out.mkdir(); started=time.monotonic(); records=[]
    metadata={'status':'running','smoke_only':args.smoke,'command':sys.argv,'settings':dict(config,**vars(args)),
              'weights_sha256':base.sha256(weights),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),
              'python':sys.version,'torch':torch.__version__,'cuda_build':torch.version.cuda,
              'gpu':torch.cuda.get_device_name() if args.device=='cuda' else None,
              'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'pid':os.getpid(),'completed':[],'failures':[]}
    metadata['imported_python_sha256']={str(p.relative_to(base.ROOT)):base.sha256(p) for p in sorted((base.ROOT/'clip_baseline').rglob('*.py'))}
    for p in [Path(__file__),Path(__file__).with_name('content_exchange.py'),Path(base.__file__),config_path]:
        (out/p.name).write_bytes(p.read_bytes())
    if args.matched:
        p=Path(__file__).with_name('geometry_exchange.py'); (out/p.name).write_bytes(p.read_bytes())
    if args.predictive:
        p=Path(__file__).with_name('predictive_units.py'); (out/p.name).write_bytes(p.read_bytes())
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    if args.device=='cuda': (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    def save():
        metadata['elapsed_seconds']=time.monotonic()-started
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        if args.predictive:
            from predictive_units import summarize as predictive_summary
            summary=predictive_summary(records)
        else: summary=summarize(records)
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    def finalize():
        if metadata['status']=='running': metadata['status']='incomplete'; save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM,lambda s,f: (_ for _ in ()).throw(KeyboardInterrupt('Time budget/SIGTERM')))
    print(out,flush=True); save()
    try:
        for dataset in args.datasets:
            ip=base.ROOT/'datasets'/dataset/'novel.json'; mp=ip.with_name('episodes_5shot_seed0.json')
            index,manifest=base.load_manifest(ip,mp)
            audit=json.loads(ip.with_name('audit.json').read_text())
            if not audit.get('image_decode_verified') or audit['index_sha256']!=base.sha256(ip): raise ValueError('Audit mismatch')
            for eid in range(args.episodes):
                if time.monotonic()-started>args.budget_seconds-30: raise TimeoutError('Pilot time bound reached')
                epstart=time.monotonic(); base.set_seed(1729+eid)
                if args.device=='cuda': torch.cuda.reset_peak_memory_stats()
                ep=manifest['episodes'][eid]
                if args.smoke:
                    ep=json.loads(json.dumps(ep)); ep['query']=[row[:1] for row in ep['query']]
                images=base.read_images(index,ep,transform,'support').to(args.device)
                queries=base.read_images(index,ep,transform,'query').to(args.device)
                with torch.no_grad():
                    states=torch.cat([prefix(visual,x,params) for x in images.split(8)])
                    features=suffix(visual,states,params)
                    if eid==0:
                        params.aux_container={}
                        reference=unit(reference_visual(images[:2].cpu().float())).to(args.device)
                        torch.testing.assert_close(features[:2],reference,rtol=1e-4,atol=2e-5)
                        replay_max_error=float((features[:2]-reference).abs().max())
                        identity=suffix(visual,states[:2].clone(),params)
                        torch.testing.assert_close(identity,features[:2],rtol=1e-4,atol=2e-5)
                    if args.predictive:
                        from predictive_units import diagnose as predictive_diagnose
                        qstates=[prefix(visual,x,params) for x in queries.split(8)]
                        qfeatures=torch.cat([suffix(visual,x,params) for x in qstates])
                        result=predictive_diagnose(states[:,1:],features,torch.cat(qstates)[:,1:],qfeatures,eid,args.smoke)
                        del qstates
                    else:
                        qfeatures=torch.cat([suffix(visual,prefix(visual,x,params),params) for x in queries.split(8)])
                        result=episode_diagnostic(visual,params,states,features,qfeatures,eid,args.smoke,args.matched)
                ids=[i for split in ['support','query'] for row in ep[split] for i in row]
                result.update({'dataset':base.DATASETS[dataset],'episode_id':eid,'assignments':ep,
                               'index_sha256':base.sha256(ip),'manifest_sha256':base.sha256(mp),'audit':audit,
                               'selected_image_sha256':{index['image_names'][i]:base.sha256(index['image_names'][i]) for i in ids},
                               'replay_max_abs_error':replay_max_error if eid==0 else None,
                               'elapsed_seconds':time.monotonic()-epstart,
                               'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else None})
                file=f'{dataset}_5shot_episode{eid}.json'
                (out/file).write_text(json.dumps(result,indent=2)+'\n'); records.append(result)
                metadata['completed'].append({'dataset':base.DATASETS[dataset],'episode_id':eid,'file':file,
                                              'elapsed_seconds':result['elapsed_seconds'],
                                              'peak_gpu_memory_bytes':result['peak_gpu_memory_bytes']})
                save(); print(json.dumps({'completed':len(records),'dataset':base.DATASETS[dataset],'episode':eid,'seconds':result['elapsed_seconds']}),flush=True)
                del images,queries,states,features,qfeatures; gc.collect()
                if args.device=='cuda': torch.cuda.empty_cache()
        metadata['status']='completed'; save(); print('completed',flush=True)
    except BaseException as exc:
        metadata['status']='incomplete' if isinstance(exc,(KeyboardInterrupt,TimeoutError)) else 'failed'
        metadata['failures'].append({'type':type(exc).__name__,'message':str(exc)}); save(); raise


if __name__=='__main__': main()
