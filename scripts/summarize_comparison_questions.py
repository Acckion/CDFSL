"""Audit source/target transfer records and inspect slot diversity on source validation."""
import argparse
import json
import sys
from pathlib import Path
import itertools
import torch
import compare_adaptation as base
from comparison_questions import ComparisonQuestions
from diagnose_comparison_questions import summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();run=args.run.resolve();m=json.loads((run/'metadata.json').read_text())
    assert m['status']=='completed' and not m['smoke_only'] and not m['failures']
    assert m['frozen_head_state_check']=='all tensors unchanged'
    checkpoint=Path(m['source_checkpoint']);assert base.sha256(checkpoint)==m['source_checkpoint_sha256']
    sm=json.loads(checkpoint.with_name('metadata.json').read_text())
    assert sm['status']=='completed' and sm['completed_steps']==600 and not sm['smoke_only']
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    caches={split:torch.load(checkpoint.with_name(split+'_features.pt'),map_location='cpu',weights_only=True) for split in ['train','validation']}
    assert not set(caches['train']['class_names'])&set(caches['validation']['class_names'])
    for split,cache in caches.items():
        ip=base.ROOT/'datasets/miniImageNet_source'/(split+'_dedup_v1.json')
        assert cache['index_sha256']==base.sha256(ip)
        assert sm['cache_sha256'][split]==base.sha256(checkpoint.with_name(split+'_features.pt'))
    training=json.loads(checkpoint.with_name('training_episodes.json').read_text());assert len(training)==600
    for t in training:assert not set(t['support_cache_ids'])&set(t['query_cache_ids'])
    records=[]
    for item in m['completed']:
        r=json.loads((run/item['file']).read_text());key=next(k for k,v in base.DATASETS.items() if v==r['dataset'])
        ip=base.ROOT/'datasets'/key/'novel.json';mp=ip.with_name('episodes_5shot_seed0.json');_,manifest=base.load_manifest(ip,mp)
        assert r['assignments']==manifest['episodes'][r['episode_id']]
        assert r['manifest_sha256']==base.sha256(mp) and r['index_sha256']==base.sha256(ip)
        assert all(base.sha256(path)==h for path,h in r['selected_image_sha256'].items())
        previous=json.loads((base.ROOT/'experiments/runs/20261006T171421_082857Z_adapted_units'/item['file']).read_text())
        assert r['adapted']['evaluation']['native']['scores']==previous['evaluation']['Joint5_reference']['query_scores']
        target=torch.arange(5).repeat_interleave(15)
        for stage in ['initial','adapted']:
            for e in r[stage]['evaluation'].values():
                scores=torch.tensor(e['scores']);pred=torch.tensor(e['predictions'])
                assert scores.shape==(75,5) and torch.isfinite(scores).all()
                assert pred.tolist()==scores.argmax(-1).tolist()
                assert abs(float((pred==target).float().mean()*100)-e['accuracy'])<1e-4
            for mode,rows in r[stage]['pair_probabilities'].items():
                for values in rows.values():
                    probs=torch.tensor(values);assert probs.shape==(75,3) and torch.all(probs>=0)
                    torch.testing.assert_close(probs.sum(-1),torch.ones(75),rtol=1e-5,atol=1e-6)
        records.append(r)
    output=summarize(records)
    for c in output['conditions']:
        rows=[r for r in records if r['dataset']==c['dataset']];stage=c['stage']
        c['shared_independent_prediction_disagreements']=sum(sum(a!=b for a,b in zip(r[stage]['evaluation']['shared']['predictions'],r[stage]['evaluation']['independent']['predictions'])) for r in rows)
        c['corrected_harmed_vs_native']={name:{k:sum(r[stage]['evaluation'][name][k] for r in rows) for k in ['corrected_native','harmed_native']} for name in rows[0][stage]['evaluation']}
    torch.set_num_threads(2);head=ComparisonQuestions(**payload['architecture']);head.load_state_dict(payload['state_dict']);head.eval()
    val=json.loads(checkpoint.with_name('source_validation.json').read_text());cosines=[];entropies=[]
    with torch.no_grad():
        for r in val:
            s=caches['validation']['tokens'][r['support_cache_ids']].float().reshape(5,5,49,768)
            for a,b in itertools.combinations(range(5),2):
                features=torch.cat([s[a],s[b]]);keys=head.key(features);questions=head.questions(keys)
                sim=questions@questions.T;off=~torch.eye(len(questions),dtype=torch.bool)
                cosines.append(float(sim[off].mean()))
                _,entropy=head.answer(keys,head.value(features),questions);entropies.append(float(entropy.mean()))
    output.update({'status':'audited','run':str(run.relative_to(base.ROOT)),'source_run':str(checkpoint.parent.relative_to(base.ROOT)),
        'source_validation_head_accuracy':sm['source_validation_head_mean'],'source_validation_global_accuracy':sm['source_validation_global_mean'],
        'source_first_last_train_loss':[training[0]['loss'],training[-1]['loss']],
        'source_slot_diagnostic':{'cases':len(cosines),'scope':'40 fixed source validation episodes x10 pairs; CPU, not target correspondence ground truth',
            'mean_off_diagonal_slot_cosine':sum(cosines)/len(cosines),'min_pair_mean_slot_cosine':min(cosines),
            'fraction_pair_mean_cosine_over_099':sum(c>.99 for c in cosines)/len(cosines),
            'mean_normalized_support_attention_entropy':sum(entropies)/len(entropies)},
        'source_elapsed_seconds':sm['elapsed_seconds'],'target_elapsed_seconds':m['elapsed_seconds'],
        'peak_target_memory_bytes':max(r['peak_gpu_memory_bytes'] for r in records),
        'settings':m['declared_protocol'],'git_commit':m['git_commit'],'checkpoint_sha256':m['source_checkpoint_sha256'],
        'audit':'source cache/index/checkpoint hashes, class separation and support/query roles; target data hashes, exact earlier baseline score reproduction, all accuracies/probability sums verified; head frozen-state receipt checked',
        'postprocessor_command':sys.argv,'postprocessor_sha256':base.sha256(__file__),
        'per_episode':[{'dataset':r['dataset'],'episode_id':r['episode_id'],
            'accuracies':{stage:{name:e['accuracy'] for name,e in r[stage]['evaluation'].items()} for stage in ['initial','adapted']}} for r in records]})
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({'audit':'passed','target_episodes':len(records),'source_slot_diagnostic':output['source_slot_diagnostic']},indent=2))


if __name__=='__main__':main()
