"""Verify completed adapted-unit records and curate all fixed comparisons."""
import argparse
import json
import sys
from pathlib import Path
import torch
import compare_adaptation as base
from predictive_units import split_ids
from diagnose_adapted_units import summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); run=args.run.resolve()
    metadata=json.loads((run/'metadata.json').read_text())
    assert metadata['status']=='completed' and not metadata['smoke_only'] and not metadata['failures']
    records=[]
    for item in metadata['completed']:
        row=json.loads((run/item['file']).read_text())
        key=next(k for k,v in base.DATASETS.items() if v==row['dataset'])
        ip=base.ROOT/'datasets'/key/'novel.json';mp=ip.with_name('episodes_5shot_seed0.json')
        index,manifest=base.load_manifest(ip,mp)
        assert row['assignments']==manifest['episodes'][row['episode_id']]
        assert row['index_sha256']==base.sha256(ip) and row['manifest_sha256']==base.sha256(mp)
        assert all(base.sha256(p)==h for p,h in row['selected_image_sha256'].items())
        assert len(row['folds'])==5 and len(row['training'])==6
        assert all(t['training']['steps']==100 for t in row['training'])
        assert all(c['native_hook_vs_original']=='exact match' for c in row['checks'])
        for fold_id,fold in enumerate(row['folds']):
            for name,ids in zip(['discovery_ids','validation_ids','outer_ids'],split_ids(fold_id)):
                assert fold[name]==ids.tolist()
            for c in fold['choices']:
                if c['selected_unit'] is None:
                    assert not c['methods']['Validation1']['units'];continue
                winner=max(c['validation']['candidate_scores'],key=lambda x:(x['pair_correct_fraction'],x['worst_oriented_margin'],x['mean_oriented_margin'],-x['discovery_rank']))
                assert c['selected_unit']==winner['unit']
                assert c['methods']['Validation1']['units']==[winner['unit']]
        target=torch.arange(5).repeat_interleave(15)
        for name,e in row['evaluation'].items():
            pred=torch.tensor(e['query_predictions']);scores=torch.tensor(e['query_scores'])
            assert pred.shape==(75,) and scores.shape==(75,5) and torch.isfinite(scores).all()
            assert abs(float((pred==target).float().mean()*100)-e['query_accuracy'])<1e-4
            assert torch.all(scores[torch.arange(75),pred]==scores.max(-1).values)
            if 'outer_accuracy' in e:
                assert abs(float((torch.tensor(e['outer_predictions'])==torch.arange(5).repeat(5)).float().mean()*100)-e['outer_accuracy'])<1e-4
        records.append(row)
    output=summarize(records)
    for condition in output['conditions']:
        rows=[r for r in records if r['dataset']==condition['dataset']]
        condition['corrected_harmed_vs_Joint5']={}
        for method in rows[0]['evaluation']:
            corrected=harmed=0
            for r in rows:
                old=r['evaluation']['Joint5_reference']['query_predictions'];new=r['evaluation'][method]['query_predictions']
                target=[c for c in range(5) for _ in range(15)]
                corrected+=sum(a!=t and b==t for a,b,t in zip(old,new,target))
                harmed+=sum(a==t and b!=t for a,b,t in zip(old,new,target))
            condition['corrected_harmed_vs_Joint5'][method]={'corrected':corrected,'harmed':harmed,'net':corrected-harmed}
        choices=[c for r in rows for f in r['folds'] for c in f['choices'] if c['selected_unit'] is not None]
        condition['selected_validation_pair_accuracy']=100*sum(c['validation']['validation_pair_correct_fraction'] for c in choices)/len(choices) if choices else None
        condition['selected_outer_pair_accuracy']=100*sum(c['methods']['Validation1']['outer_pair_correct'] for c in choices)/(2*len(choices)) if choices else None
    output.update({'status':'completed','run':str(run.relative_to(base.ROOT)),
                   'git_commit':metadata['git_commit'],'settings':metadata['settings'],
                   'weights_sha256':metadata['weights_sha256'],'elapsed_seconds':metadata['elapsed_seconds'],
                   'peak_gpu_memory_bytes':max(r['peak_gpu_memory_bytes'] for r in records),
                   'audit':'actual image/index/manifest hashes, fold roles, recorded selection winners, steps, hook checks, query/outer accuracy and query maximum-score membership verified',
                   'postprocessor_command':sys.argv,'postprocessor_sha256':base.sha256(__file__),
                   'per_episode':[{'dataset':r['dataset'],'episode_id':r['episode_id'],'evaluation':r['evaluation']} for r in records],
                   'limitations':['two episodes/domain, one seed; exploratory intervals unreliable',
                                  'Joint3 ensemble and Joint5 reference differ in per-model support size and ensemble structure',
                                  'fixed vote fusion is one integration rule, not all possible uses of local evidence',
                                  'units are contextual clusters, not established semantic parts']})
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({'status':'audited','episodes':len(records),'minutes':metadata['elapsed_seconds']/60,
                      'peak_gib':output['peak_gpu_memory_bytes']/1024**3,
                      'pair_validation_outer':[(c['dataset'],c['selected_validation_pair_accuracy'],c['selected_outer_pair_accuracy']) for c in output['conditions']]},ensure_ascii=False))


if __name__=='__main__':main()
