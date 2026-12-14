"""Frozen source slot/reliability diagnostic, with explicit hindsight references."""
import argparse
import atexit
import itertools
import json
from pathlib import Path
import subprocess
import signal
import sys
import time
from datetime import datetime,timezone
import torch
from grouped_questions import GroupedQuestions
from slot_reliability import leave_one_out_losses,reliability_weights,stability_weights,member_probabilities
from summarize_diverse_questions import digest,mean_ci

ROOT=Path(__file__).resolve().parents[1]
METHODS=['uniform','stability','loo_soft','loo_top1']


def accuracy(pred,target):
    return 100*int((pred==target).sum())/len(target)


def summarize(records):
    result={'episodes':len(records),'methods':{},'ci_definition':'1.96 * population episode std / sqrt(N); source development pool reused'}
    names=METHODS+['source_hindsight_best_global_slot','source_hindsight_any_slot_correct']
    for name in names:
        result['methods'][name]=mean_ci([r['evaluation'][name]['accuracy'] for r in records])
        if name in METHODS:
            result['methods'][name]['paired_minus_uniform_pp']=mean_ci([r['evaluation'][name]['accuracy']-r['evaluation']['uniform']['accuracy'] for r in records])
            result['methods'][name]['true_minus_regrouped_pp']=mean_ci([r['evaluation'][name]['accuracy']-r['mixed_evaluation'][name]['accuracy'] for r in records])
    pairs=[p for r in records for p in r['pairs']]
    result['pair_diagnostics']={k:sum(p[k] for p in pairs)/len(pairs) for k in ['loo_member_query_loss_correlation','loo_weight_entropy_fraction','member_query_slot_prediction_disagreement_fraction']}
    result['global_slot_agreement_with_uniform_fraction']=sum(r['global_slot_agreement_with_uniform_fraction'] for r in records)/len(records)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--real-smoke',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2)
    config_path=ROOT/'experiments/configs/slot_information_pilot.json';config=json.loads(config_path.read_text())
    checkpoint=ROOT/config['checkpoint'];source=ROOT/config['source_reference']
    receipt=json.loads(checkpoint.with_name('metadata.json').read_text());assert receipt['status']=='completed' and receipt['completed_steps']==600 and not receipt['smoke_only']
    assert digest(checkpoint)==receipt['checkpoint_sha256']
    source_meta=json.loads((source/'metadata.json').read_text());cache_path=source/'validation_features.pt'
    assert digest(cache_path)==source_meta['cache_sha256']['validation']
    cache=torch.load(cache_path,map_location='cpu',weights_only=True)
    index=ROOT/'datasets/miniImageNet_source/validation_dedup_v1.json';assert digest(index)==cache['index_sha256']
    train_index=json.loads((ROOT/'datasets/miniImageNet_source/train_dedup_v1.json').read_text())
    assert not set(cache['class_names'])&set(train_index['class_names'])
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True);assert payload['model_class']=='GroupedQuestions'
    head=GroupedQuestions(**payload['architecture']);head.load_state_dict(payload['state_dict']);head.eval();head.requires_grad_(False)
    before={k:v.clone() for k,v in head.state_dict().items()}
    episodes=json.loads((source/'source_validation.json').read_text())[:1 if args.real_smoke else 40]
    original=json.loads(checkpoint.with_name('validation.json').read_text())
    target=torch.arange(5).repeat_interleave(5)
    out=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_slot_information');out.mkdir()
    metadata={'status':'running','smoke_only':args.real_smoke,'command':sys.argv,'config':config,'checkpoint_sha256':digest(checkpoint),
              'source_validation_cache_sha256':digest(cache_path),'source_index_sha256':digest(index),'source_audit_sha256':source_meta['source_audit_sha256'],
              'clip_weights_sha256':source_meta['weights_sha256'],'source_validation_manifest_sha256':digest(source/'source_validation.json'),
              'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'python':sys.version,'torch':torch.__version__,
              'device':'CPU','threads':2,'head_fitted':False,'target_data_used':False,'failures':[],'completed_episodes':[]}
    (out/config_path.name).write_bytes(config_path.read_bytes())
    for name in ['diagnose_slot_information.py','slot_reliability.py','grouped_questions.py','diverse_questions.py','comparison_questions.py']:
        (out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out/'source_metadata.json').write_bytes((source/'metadata.json').read_bytes())
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--porcelain']))
    records=[];started=time.monotonic()
    def save():
        metadata['elapsed_seconds']=time.monotonic()-started
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        if records:(out/'summary.json').write_text(json.dumps(summarize(records),indent=2)+'\n')
    def finalize():
        if metadata['status']=='running':metadata['status']='incomplete';save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM,lambda s,f:(_ for _ in ()).throw(KeyboardInterrupt('External time bound')))
    print(out,flush=True);save()
    try:
        with torch.no_grad():
            for ep in episodes:
                support=cache['tokens'][ep['support_cache_ids']].float().reshape(5,5,49,768)
                query=cache['tokens'][ep['query_cache_ids']].float()
                assert not set(ep['support_cache_ids'])&set(ep['query_cache_ids'])
                scores={m:torch.zeros(25,5) for m in METHODS};mixed_scores={m:torch.zeros(25,5) for m in METHODS}
                slot_scores=torch.zeros(25,12,5);pair_rows=[]
                for a,b in itertools.combinations(range(5),2):
                    if time.monotonic()-started>(110 if args.real_smoke else 280):raise TimeoutError('CPU forward-only budget')
                    # These weights are generated before looking at query images.
                    loo=leave_one_out_losses(head,support[a],support[b]);loo_w=reliability_weights(loo)
                    p,d=head.pair(support[a],support[b],query)
                    pm,dm=head.pair(support[a],support[b],query,'regrouped')
                    weights={'uniform':torch.ones(12)/12,'stability':stability_weights(d['support_stability']),
                             'loo_soft':loo_w,'loo_top1':torch.nn.functional.one_hot(loo.argmin(),12).float()}
                    for mode,w in weights.items():
                        torch.testing.assert_close(w.sum(),torch.tensor(1.))
                        prob=p if mode=='uniform' else (d['slot_probabilities']*w[None,:,None]).sum(1)
                        # Keep the true-group support-derived weights fixed to isolate generation.
                        mixed_prob=pm if mode=='uniform' else (dm['slot_probabilities']*w[None,:,None]).sum(1)
                        scores[mode][:,a]+=prob[:,0];scores[mode][:,b]+=prob[:,1]
                        mixed_scores[mode][:,a]+=mixed_prob[:,0];mixed_scores[mode][:,b]+=mixed_prob[:,1]
                    slot_scores[:,:,a]+=d['slot_probabilities'][:,:,0];slot_scores[:,:,b]+=d['slot_probabilities'][:,:,1]
                    member=(target==a)|(target==b);binary=(target[member]==b).long()
                    cond=member_probabilities(d['slot_probabilities'][member])
                    qloss=-cond.gather(-1,binary[:,None,None].expand(-1,12,1)).squeeze(-1).clamp_min(1e-12).log().mean(0)
                    x,y=loo-loo.mean(),qloss-qloss.mean()
                    correlation=float((x@y)/(x.norm()*y.norm()).clamp_min(1e-12))
                    pred=cond.argmax(-1);mean_pred=cond.mean(1).argmax(-1)
                    pair_rows.append({'pair':[a,b],'loo_losses':loo.tolist(),'member_query_losses':qloss.tolist(),
                                      'loo_weights':loo_w.tolist(),'stability_weights':weights['stability'].tolist(),
                                      'loo_member_query_loss_correlation':correlation,
                                      'loo_weight_entropy_fraction':float(-(loo_w*loo_w.clamp_min(1e-12).log()).sum()/torch.log(torch.tensor(12.))),
                                      'member_query_slot_prediction_disagreement_fraction':float((pred!=mean_pred[:,None]).float().mean())})
                evaluation={m:{'accuracy':accuracy(s.argmax(-1),target),'predictions':s.argmax(-1).tolist(),'scores':s.tolist()} for m,s in scores.items()}
                mixed_evaluation={m:{'accuracy':accuracy(s.argmax(-1),target),'predictions':s.argmax(-1).tolist(),'scores':s.tolist()} for m,s in mixed_scores.items()}
                assert abs(evaluation['uniform']['accuracy']-original[ep['episode_id']]['head_accuracy'])<1e-4
                individual_predictions=slot_scores.argmax(-1)
                individual_accuracies=(individual_predictions==target[:,None]).float().mean(0)*100
                best=int(individual_accuracies.argmax())
                evaluation['source_hindsight_best_global_slot']={'accuracy':accuracy(individual_predictions[:,best],target),'slot':best}
                evaluation['source_hindsight_any_slot_correct']={'accuracy':100*int((individual_predictions==target[:,None]).any(1).sum())/len(target)}
                r={'episode_id':ep['episode_id'],'assignments':ep,'evaluation':evaluation,'mixed_evaluation':mixed_evaluation,
                   'individual_slot_predictions':individual_predictions.tolist(),'individual_slot_accuracies':individual_accuracies.tolist(),
                   'global_slot_agreement_with_uniform_fraction':float((individual_predictions==scores['uniform'].argmax(-1)[:,None]).float().mean()),'pairs':pair_rows}
                (out/f'episode{ep["episode_id"]}.json').write_text(json.dumps(r,indent=2)+'\n')
                records.append(r);metadata['completed_episodes'].append(ep['episode_id']);save()
            for k,v in head.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        result=summarize(records);metadata['frozen_state_check']='all tensors unchanged'
        metadata['source_gate_passed']=not args.real_smoke and result['methods']['loo_soft']['mean']>=88.6 and result['methods']['loo_soft']['mean']>result['methods']['uniform']['mean']
        metadata['status']='completed';save();print(json.dumps(result,indent=2),flush=True)
    except BaseException as error:
        metadata['status']='incomplete' if isinstance(error,(TimeoutError,KeyboardInterrupt)) else 'failed'
        metadata['failures'].append({'type':type(error).__name__,'message':str(error)});save();raise


if __name__=='__main__':main()
