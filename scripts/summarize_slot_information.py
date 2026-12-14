"""Audit frozen slot information and full-task LOO results."""
import argparse
import json
from pathlib import Path
import torch
from slot_reliability import full_task_losses,reliability_weights
from summarize_diverse_questions import digest,mean_ci


def check_eval(e,target):
    scores=torch.tensor(e['scores']);pred=scores.argmax(-1)
    assert scores.shape==(25,5) and torch.isfinite(scores).all()
    assert pred.tolist()==e['predictions']
    assert e['accuracy']==100*int((pred==target).sum())/25


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('first',type=Path);parser.add_argument('full',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();first=args.first.resolve();full=args.full.resolve()
    fm=json.loads((first/'metadata.json').read_text());gm=json.loads((full/'metadata.json').read_text())
    for meta in [fm,gm]:
        assert meta['status']=='completed' and not meta['smoke_only'] and not meta['failures']
        assert not meta['target_data_used'] and not meta['head_fitted']
        assert meta['frozen_state_check']=='all tensors unchanged' and meta['completed_episodes']==list(range(40))
    assert gm['reference_metadata_sha256']==digest(first/'metadata.json')
    root=Path(__file__).resolve().parents[1];source=root/fm['config']['source_reference'];checkpoint=root/fm['config']['checkpoint']
    assert digest(checkpoint)==fm['checkpoint_sha256'] and digest(source/'validation_features.pt')==fm['source_validation_cache_sha256']
    manifest_path=source/'source_validation.json';assert digest(manifest_path)==fm['source_validation_manifest_sha256']
    manifest=json.loads(manifest_path.read_text());target=torch.arange(5).repeat_interleave(5)
    first_records=[];full_records=[]
    for eid in range(40):
        a=json.loads((first/f'episode{eid}.json').read_text());b=json.loads((full/f'episode{eid}.json').read_text())
        assert a['assignments']==b['assignments']==manifest[eid]
        assert not set(manifest[eid]['support_cache_ids'])&set(manifest[eid]['query_cache_ids'])
        for stage in ['evaluation','mixed_evaluation']:
            for name in ['uniform','stability','loo_soft','loo_top1']:check_eval(a[stage][name],target)
        predictions=torch.tensor(a['individual_slot_predictions']);assert predictions.shape==(25,12)
        hindsight=a['evaluation']['source_hindsight_best_global_slot']
        counts=(predictions==target[:,None]).sum(0)
        assert hindsight['slot']==int(counts.argmax()) and hindsight['accuracy']==100*int(counts.max())/25
        assert a['evaluation']['source_hindsight_any_slot_correct']['accuracy']==100*int((predictions==target[:,None]).any(1).sum())/25
        for pair in a['pairs']:
            losses=torch.tensor(pair['loo_losses']);weights=torch.tensor(pair['loo_weights'])
            torch.testing.assert_close(weights,reliability_weights(losses),rtol=1e-5,atol=1e-6)
            assert torch.isfinite(torch.tensor(pair['member_query_losses'])).all()
        query_scores=torch.tensor(b['query_slot_scores']);support_scores=torch.tensor(b['support_LOO_scores'])
        assert query_scores.shape==support_scores.shape==(25,12,5)
        losses=full_task_losses(support_scores,5);torch.testing.assert_close(losses,torch.tensor(b['support_LOO_losses']),rtol=1e-5,atol=1e-6)
        assert support_scores.argmax(-1).tolist()==b['support_LOO_slot_predictions']
        assert query_scores.argmax(-1).tolist()==b['query_slot_predictions']
        assert b['uniform_accuracy']==a['evaluation']['uniform']['accuracy']
        for name,w in b['weights'].items():
            w=torch.tensor(w);torch.testing.assert_close(w.sum(),torch.tensor(1.))
            if name=='full_LOO_soft':torch.testing.assert_close(w,reliability_weights(losses),rtol=1e-5,atol=1e-6)
            else:assert int(w.argmax())==int(losses.argmin()) and int((w!=0).sum())==1
            check_eval(b['evaluation'][name],target)
            torch.testing.assert_close(torch.tensor(b['evaluation'][name]['scores']),(query_scores*w[None,:,None]).sum(1),rtol=1e-5,atol=1e-6)
        first_records.append(a);full_records.append(b)
    summary=json.loads((first/'summary.json').read_text());full_summary=json.loads((full/'summary.json').read_text())
    for name,metrics in summary['methods'].items():assert mean_ci([r['evaluation'][name]['accuracy'] for r in first_records])['mean']==metrics['mean']
    for name,metrics in full_summary['methods'].items():assert mean_ci([r['evaluation'][name]['accuracy'] for r in full_records])['mean']==metrics['accuracy_percent']['mean']
    result={'status':'audited','first_run':str(first),'full_task_run':str(full),'source_only':True,'target_data_used':False,
            'first_diagnostic':summary,'full_task_diagnostic':full_summary,'source_gate_passed':gm['source_gate_passed'],
            'first_elapsed_seconds':fm['elapsed_seconds'],'full_elapsed_seconds':gm['elapsed_seconds'],
            'checkpoint_sha256':fm['checkpoint_sha256'],'source_cache_sha256':fm['source_validation_cache_sha256'],
            'first_config':fm['config'],'full_config':gm['config'],'git_commit':fm['git_commit'],
            'audit':'frozen-state receipts; source checkpoint/cache/manifest hashes; all40 shared assignments and disjoint support/query; all method correct counts and hindsight references; LOO weights and full-task probabilities/scores reconstructed',
            'per_episode':[{'episode_id':a['episode_id'],'accuracies':{**{k:e['accuracy'] for k,e in a['evaluation'].items()},**{k:e['accuracy'] for k,e in b['evaluation'].items()}}} for a,b in zip(first_records,full_records)],
            'postprocessor_sha256':digest(Path(__file__))}
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'audit':'passed','full_task_diagnostic':full_summary},indent=2))


if __name__=='__main__':main()
