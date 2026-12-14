"""Bounded source-only support utility prediction with shuffled supervision control."""
import argparse
import atexit
import json
import random
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone
import torch
from grouped_questions import GroupedQuestions
from transferable_differences import support_descriptors,slot_query_scores,DifferencePredictor
from summarize_diverse_questions import digest,mean_ci

ROOT=Path(__file__).resolve().parents[1]


@torch.no_grad()
def extract(head,cache,episodes,started,budget,query_cache=None):
    query_cache=cache if query_cache is None else query_cache
    features=[];scores=[];target=torch.arange(5).repeat_interleave(5)
    for ep in episodes:
        if time.monotonic()-started>budget-30:raise TimeoutError('Feature extraction source budget')
        assert not {cache['array_ids'][i] for i in ep['support_cache_ids']}&{query_cache['array_ids'][i] for i in ep['query_cache_ids']}
        s=cache['tokens'][ep['support_cache_ids']].float().reshape(5,5,49,768)
        q=query_cache['tokens'][ep['query_cache_ids']].float()
        # Features are generated without query images or labels.
        features.append(support_descriptors(head,s))
        scores.append(slot_query_scores(head,s,q))
    features=torch.stack(features);scores=torch.stack(scores)
    slot_accuracy=(scores.argmax(-1)==target[None,:,None]).float().mean(1)
    utility=10*(slot_accuracy-slot_accuracy.mean(-1,keepdim=True))
    return {'features':features,'scores':scores,'slot_accuracy':slot_accuracy,'utility':utility}


@torch.no_grad()
def evaluate(model,data):
    target=torch.arange(5).repeat_interleave(5)
    features=data['features'];weights=model(features);logits=model.logits(features)
    scores=(data['scores']*weights[:,None,:,None]).sum(2);selected=logits.argmax(-1)
    rows=[]
    for eid in range(len(features)):
        p=scores[eid].argmax(-1);single=data['scores'][eid,:,selected[eid]].argmax(-1)
        uniform=data['scores'][eid].mean(1).argmax(-1)
        x=logits[eid]-logits[eid].mean();y=data['utility'][eid]-data['utility'][eid].mean()
        rows.append({'episode_id':eid,'accuracy':100*int((p==target).sum())/25,
                     'single_slot_accuracy':100*int((single==target).sum())/25,
                     'uniform_accuracy':100*int((uniform==target).sum())/25,
                     'selected_slot':int(selected[eid]),'predicted_utility':logits[eid].tolist(),
                     'actual_utility':data['utility'][eid].tolist(),'weights':weights[eid].tolist(),
                     'scores':scores[eid].tolist(),'predictions':p.tolist(),
                     'single_slot_predictions':single.tolist(),
                     'utility_correlation':float((x@y)/(x.norm()*y.norm()).clamp_min(1e-12)),
                     'weight_entropy_fraction':float(-(weights[eid]*weights[eid].clamp_min(1e-12).log()).sum()/torch.log(torch.tensor(12.)))})
    return {'accuracy_percent':mean_ci([r['accuracy'] for r in rows]),
            'single_slot_accuracy_percent':mean_ci([r['single_slot_accuracy'] for r in rows]),
            'paired_minus_uniform_pp':mean_ci([r['accuracy']-r['uniform_accuracy'] for r in rows]),
            'mean_utility_correlation':sum(r['utility_correlation'] for r in rows)/len(rows),
            'mean_weight_entropy_fraction':sum(r['weight_entropy_fraction'] for r in rows)/len(rows),'episodes':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--real-smoke',action='store_true');args=p.parse_args()
    torch.set_num_threads(2);config_path=ROOT/'experiments/configs/transferable_differences_pilot.json';config=json.loads(config_path.read_text())
    source=ROOT/config['source_reference'];checkpoint=ROOT/config['frozen_checkpoint']
    sm=json.loads((source/'metadata.json').read_text());receipt=json.loads(checkpoint.with_name('metadata.json').read_text())
    assert receipt['status']=='completed' and not receipt['smoke_only'] and receipt['completed_steps']==600 and digest(checkpoint)==receipt['checkpoint_sha256']
    caches={}
    for split in ['train','validation']:
        cp=source/(split+'_features.pt');assert digest(cp)==sm['cache_sha256'][split]
        cache=torch.load(cp,map_location='cpu',weights_only=True)
        assert digest(ROOT/'datasets/miniImageNet_source'/(split+'_dedup_v1.json'))==cache['index_sha256']
        caches[split]=cache
    assert not set(caches['train']['class_names'])&set(caches['validation']['class_names'])
    fresh_run=ROOT/config['fresh_query_run'];fresh_meta=json.loads((fresh_run/'metadata.json').read_text())
    assert fresh_meta['status']=='completed' and not fresh_meta['smoke_only'] and fresh_meta['split_forward_parity']=='passed'
    fresh_path=fresh_run/'fresh_query_features.pt';assert digest(fresh_path)==fresh_meta['cache_sha256']
    fresh=torch.load(fresh_path,map_location='cpu',weights_only=True)
    assert fresh['class_names']==caches['train']['class_names']
    assert not set(fresh['array_ids'])&set(caches['train']['array_ids'])
    source_index=json.loads((ROOT/'datasets/miniImageNet_source/train_dedup_v1.json').read_text())
    assert not set(fresh['image_sha256'])&{source_index['image_sha256'][i] for i in caches['train']['array_ids']}
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    head=GroupedQuestions(**payload['architecture']);head.load_state_dict(payload['state_dict']);head.eval();head.requires_grad_(False)
    before={k:v.clone() for k,v in head.state_dict().items()}
    manifests={'train':json.loads((source/'training_episodes.json').read_text()),'validation':json.loads((source/'source_validation.json').read_text())}
    query_generator=torch.Generator().manual_seed(1220)
    for ep in manifests['train']:
        ep['old_query_cache_ids']=ep['query_cache_ids'];new_ids=[]
        for c in ep['classes']:
            pool=torch.where(fresh['labels']==c)[0]
            new_ids.extend(pool[torch.randperm(len(pool),generator=query_generator)[:5]].tolist())
        ep['query_cache_ids']=new_ids
    if args.real_smoke:manifests={k:v[:3 if k=='train' else 1] for k,v in manifests.items()}
    prior_val=json.loads(checkpoint.with_name('validation.json').read_text())
    out=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_transferable_differences');out.mkdir()
    m={'status':'running','smoke_only':args.real_smoke,'command':sys.argv,'config':config,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       'python':sys.version,'torch':torch.__version__,'device':'CPU','threads':2,'source_cache_sha256':sm['cache_sha256'],
       'source_manifest_sha256':{k:digest(source/('training_episodes.json' if k=='train' else 'source_validation.json')) for k in manifests},
       'source_audit_sha256':sm['source_audit_sha256'],'clip_weights_sha256':sm['weights_sha256'],'frozen_checkpoint_sha256':digest(checkpoint),
       'fresh_query_run':str(fresh_run),'fresh_query_cache_sha256':digest(fresh_path),'fresh_query_metadata_sha256':digest(fresh_run/'metadata.json'),
       'target_data_used':False,'variants':[],'failures':[]}
    for name in ['train_transferable_differences.py','transferable_differences.py','grouped_questions.py','diverse_questions.py','comparison_questions.py']:
        (out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out/config_path.name).write_bytes(config_path.read_bytes());(out/'source_metadata.json').write_bytes((source/'metadata.json').read_bytes())
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']));(out/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--porcelain']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    started=time.monotonic();budget=110 if args.real_smoke else 580
    def save():
        m['elapsed_seconds']=time.monotonic()-started;(out/'metadata.json').write_text(json.dumps(m,indent=2)+'\n')
    def finalize():
        if m['status']=='running':m['status']='incomplete';save()
    atexit.register(finalize);signal.signal(signal.SIGTERM,lambda s,f:(_ for _ in ()).throw(KeyboardInterrupt('External bound')))
    print(out,flush=True);save()
    try:
        data={}
        for split in ['train','validation']:
            data[split]=extract(head,caches[split],manifests[split],started,budget,fresh if split=='train' else None)
            torch.save(data[split],out/(split+'_derived.pt'))
            (out/(split+'_episodes.json')).write_text(json.dumps(manifests[split],indent=2)+'\n')
        for eid,s in enumerate(data['validation']['scores']):
            pred=s.mean(1).argmax(-1);target=torch.arange(5).repeat_interleave(5)
            assert abs(100*int((pred==target).sum())/25-prior_val[eid]['head_accuracy'])<1e-4
        m['derived_cache_sha256']={split:digest(out/(split+'_derived.pt')) for split in data};save()
        generator=torch.Generator().manual_seed(1810);permutation=torch.randperm(len(data['train']['features']),generator=generator)
        (out/'shuffled_teacher_permutation.json').write_text(json.dumps(permutation.tolist())+'\n')
        for variant in ['true','shuffled']:
            torch.manual_seed(1010);random.seed(1010)
            model=DifferencePredictor();model.fit_normalization(data['train']['features'])
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
            batch_generator=torch.Generator().manual_seed(1017);losses=[]
            teacher=data['train']['utility'] if variant=='true' else data['train']['utility'][permutation]
            for step in range(2 if args.real_smoke else 600):
                if time.monotonic()-started>budget:raise TimeoutError('CPU support utility training bound')
                ids=torch.randint(len(teacher),(32,),generator=batch_generator);optimizer.zero_grad(set_to_none=True)
                loss=(model.logits(data['train']['features'][ids])-teacher[ids]).square().mean()
                assert torch.isfinite(loss);loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss))
            model.eval();validation=evaluate(model,data['validation']);train_eval=evaluate(model,data['train'])
            directory=out/variant;directory.mkdir()
            torch.save({'state_dict':model.state_dict(),'architecture':{'features':20,'hidden':32},'model_class':'DifferencePredictor',
                        'training_steps':len(losses),'smoke_only':args.real_smoke,'frozen_checkpoint_sha256':digest(checkpoint)},directory/'predictor_final.pt')
            (directory/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
            (directory/'training_losses.json').write_text(json.dumps(losses)+'\n')
            record={'variant':variant,'checkpoint_sha256':digest(directory/'predictor_final.pt'),'steps':len(losses),'first_last_training_loss':[losses[0],losses[-1]],
                    'source_validation':{k:v for k,v in validation.items() if k!='episodes'},'source_train':{k:v for k,v in train_eval.items() if k!='episodes'}}
            m['variants'].append(record);save();print(variant+' completed',flush=True)
        for k,v in head.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        m['frozen_state_check']='all comparator tensors unchanged';primary=m['variants'][0]['source_validation']['accuracy_percent']['mean'];control=m['variants'][1]['source_validation']['accuracy_percent']['mean']
        m['source_gate_passed']=not args.real_smoke and primary>=88.6 and primary>87.2 and primary>control
        m['status']='completed';save();print(json.dumps(m['variants'],indent=2),flush=True)
    except BaseException as error:
        m['status']='incomplete' if isinstance(error,(TimeoutError,KeyboardInterrupt)) else 'failed';m['failures'].append({'type':type(error).__name__,'message':str(error)});save();raise


if __name__=='__main__':main()
