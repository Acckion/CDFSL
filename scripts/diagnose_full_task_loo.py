"""Frozen source full five-way LOO, following a declared binary/full-task mismatch."""
import argparse
import atexit
import itertools
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone
import torch
from grouped_questions import GroupedQuestions
from slot_reliability import full_task_leave_one_out_scores,full_task_losses,reliability_weights
from summarize_diverse_questions import digest,mean_ci

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--real-smoke',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2)
    config_path=ROOT/'experiments/configs/full_task_loo_pilot.json';config=json.loads(config_path.read_text())
    reference=ROOT/config['reference_diagnostic'];rm=json.loads((reference/'metadata.json').read_text())
    assert rm['status']=='completed' and not rm['smoke_only'] and not rm['target_data_used']
    original_config=rm['config'];checkpoint=ROOT/original_config['checkpoint'];source=ROOT/original_config['source_reference']
    assert digest(checkpoint)==rm['checkpoint_sha256']
    cache_path=source/'validation_features.pt';assert digest(cache_path)==rm['source_validation_cache_sha256']
    assert digest(source/'source_validation.json')==rm['source_validation_manifest_sha256']
    assert digest(ROOT/'datasets/miniImageNet_source/validation_dedup_v1.json')==rm['source_index_sha256']
    cache=torch.load(cache_path,map_location='cpu',weights_only=True)
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    head=GroupedQuestions(**payload['architecture']);head.load_state_dict(payload['state_dict']);head.eval();head.requires_grad_(False)
    before={k:v.clone() for k,v in head.state_dict().items()}
    episodes=json.loads((source/'source_validation.json').read_text())[:1 if args.real_smoke else 40]
    out=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_full_task_loo');out.mkdir()
    metadata={'status':'running','smoke_only':args.real_smoke,'command':sys.argv,'config':config,'reference_metadata_sha256':digest(reference/'metadata.json'),
              'reference_provenance':rm,'head_fitted':False,'target_data_used':False,'device':'CPU','threads':2,
              'python':sys.version,'torch':torch.__version__,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'failures':[],'completed_episodes':[]}
    for name in ['diagnose_full_task_loo.py','slot_reliability.py','grouped_questions.py','diverse_questions.py','comparison_questions.py']:
        (out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out/config_path.name).write_bytes(config_path.read_bytes())
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--porcelain']))
    started=time.monotonic();records=[];target=torch.arange(5).repeat_interleave(5)
    def summary():
        return {'episodes':len(records),'methods':{m:{'accuracy_percent':mean_ci([r['evaluation'][m]['accuracy'] for r in records]),
                 'paired_minus_uniform_pp':mean_ci([r['evaluation'][m]['accuracy']-r['uniform_accuracy'] for r in records])} for m in ['full_LOO_soft','full_LOO_top1']},
                'mean_full_LOO_query_loss_correlation':sum(r['loo_query_loss_correlation'] for r in records)/len(records),
                'mean_weight_entropy_fraction':sum(r['weight_entropy_fraction'] for r in records)/len(records)}
    def save():
        metadata['elapsed_seconds']=time.monotonic()-started;(out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        if records:(out/'summary.json').write_text(json.dumps(summary(),indent=2)+'\n')
    def finalize():
        if metadata['status']=='running':metadata['status']='incomplete';save()
    atexit.register(finalize);signal.signal(signal.SIGTERM,lambda s,f:(_ for _ in ()).throw(KeyboardInterrupt('External bound')))
    print(out,flush=True);save()
    try:
        with torch.no_grad():
            for episode in episodes:
                if time.monotonic()-started>(110 if args.real_smoke else 280):raise TimeoutError('Full-task LOO CPU bound')
                s=cache['tokens'][episode['support_cache_ids']].float().reshape(5,5,49,768)
                q=cache['tokens'][episode['query_cache_ids']].float()
                # No actual query enters support LOO evaluation or weights.
                support_scores=full_task_leave_one_out_scores(head,s);losses=full_task_losses(support_scores,5)
                weights={'full_LOO_soft':reliability_weights(losses),'full_LOO_top1':torch.nn.functional.one_hot(losses.argmin(),12).float()}
                slot_scores=torch.zeros(25,12,5)
                for a,b in itertools.combinations(range(5),2):
                    _,d=head.pair(s[a],s[b],q);slot_scores[:,:,a]+=d['slot_probabilities'][:,:,0];slot_scores[:,:,b]+=d['slot_probabilities'][:,:,1]
                evaluation={}
                for name,w in weights.items():
                    scores=(slot_scores*w[None,:,None]).sum(1);pred=scores.argmax(-1)
                    evaluation[name]={'accuracy':100*int((pred==target).sum())/25,'predictions':pred.tolist(),'scores':scores.tolist()}
                previous=json.loads((reference/f'episode{episode["episode_id"]}.json').read_text())
                uniform_accuracy=100*int((slot_scores.mean(1).argmax(-1)==target).sum())/25
                assert uniform_accuracy==previous['evaluation']['uniform']['accuracy']
                query_losses=full_task_losses(slot_scores,5)
                x,y=losses-losses.mean(),query_losses-query_losses.mean()
                row={'episode_id':episode['episode_id'],'assignments':episode,'uniform_accuracy':uniform_accuracy,'evaluation':evaluation,
                     'support_LOO_losses':losses.tolist(),'support_LOO_slot_predictions':support_scores.argmax(-1).tolist(),
                     'support_LOO_scores':support_scores.tolist(),'query_slot_scores':slot_scores.tolist(),
                     'support_LOO_slot_accuracies':(100*(support_scores.argmax(-1)==target[:,None]).float().mean(0)).tolist(),
                     'query_slot_predictions':slot_scores.argmax(-1).tolist(),'query_slot_losses':query_losses.tolist(),
                     'weights':{k:v.tolist() for k,v in weights.items()},'loo_query_loss_correlation':float((x@y)/(x.norm()*y.norm()).clamp_min(1e-12)),
                     'weight_entropy_fraction':float(-(weights['full_LOO_soft']*weights['full_LOO_soft'].clamp_min(1e-12).log()).sum()/torch.log(torch.tensor(12.)))}
                (out/f'episode{episode["episode_id"]}.json').write_text(json.dumps(row,indent=2)+'\n')
                records.append(row);metadata['completed_episodes'].append(episode['episode_id']);save()
            for k,v in head.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        metadata['frozen_state_check']='all tensors unchanged';metadata['status']='completed'
        metadata['source_gate_passed']=not args.real_smoke and summary()['methods']['full_LOO_soft']['accuracy_percent']['mean']>=88.6
        save();print(json.dumps(summary(),indent=2),flush=True)
    except BaseException as error:
        metadata['status']='incomplete' if isinstance(error,(TimeoutError,KeyboardInterrupt)) else 'failed'
        metadata['failures'].append({'type':type(error).__name__,'message':str(error)});save();raise


if __name__=='__main__':main()
