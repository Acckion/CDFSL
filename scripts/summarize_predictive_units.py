"""Audit nested support roles and curate paired classification results."""
import argparse
import json
import sys
from pathlib import Path
import compare_adaptation as base
from predictive_units import summarize, split_ids


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run=args.run.resolve()
    metadata=json.loads((run/'metadata.json').read_text())
    if metadata['status']!='completed' or metadata['smoke_only']: raise ValueError('Completed nonsmoke run required')
    records=[]
    reference=base.ROOT/metadata['settings']['reference_run']
    for item in metadata['completed']:
        row=json.loads((run/item['file']).read_text())
        before=json.loads((reference/item['file']).read_text())
        assert row['assignments']==before['assignments'] and row['manifest_sha256']==before['manifest_sha256']
        assert row['selected_image_sha256']==before['selected_image_sha256']
        assert row['evaluation']['Global5_reference']['query_predictions']==before['query_reference_predictions']
        assert len(row['folds'])==5
        for fold_id,fold in enumerate(row['folds']):
            expected=split_ids(fold_id)
            for name,ids in zip(['discovery_ids','validation_ids','outer_ids'],expected):
                assert fold[name]==ids.tolist()
            for choice in fold['choices']:
                if choice['selected_unit'] is None:
                    assert not choice['methods']['Validation1']['units']
                    continue
                scores=choice['validation']['candidate_scores']
                winner=max(scores,key=lambda x:(x['pair_correct_fraction'],x['worst_oriented_margin'],
                                                x['mean_oriented_margin'],-x['discovery_rank']))
                assert winner['unit']==choice['selected_unit']
                assert choice['selected_unit'] in [x[0] for x in choice['top_candidates']]
                assert choice['methods']['Validation1']['units']==[choice['selected_unit']]
        records.append(row)
    output=summarize(records)
    for condition in output['conditions']:
        group=[r for r in records if r['dataset']==condition['dataset']]
        condition['all_methods_minus_Global5_query_pp']={
            m:base.mean_ci([r['evaluation'][m]['query_accuracy']-r['evaluation']['Global5_reference']['query_accuracy'] for r in group])
            for m in group[0]['evaluation'] if m!='Global5_reference'}
        condition['query_corrected_harmed_vs_Global5']={}
        for method in group[0]['evaluation']:
            if method=='Global5_reference': continue
            corrected=harmed=0
            for r in group:
                target=[c for c in range(5) for _ in range(15)]
                old=r['evaluation']['Global5_reference']['query_predictions']
                new=r['evaluation'][method]['query_predictions']
                corrected+=sum(a!=t and b==t for a,b,t in zip(old,new,target))
                harmed+=sum(a==t and b!=t for a,b,t in zip(old,new,target))
            condition['query_corrected_harmed_vs_Global5'][method]={'corrected':corrected,'harmed':harmed,'net':corrected-harmed}
    output.update({'status':metadata['status'],'run':str(run.relative_to(base.ROOT)),
                   'settings':metadata['settings'],'git_commit':metadata['git_commit'],
                   'weights_sha256':metadata['weights_sha256'],'elapsed_seconds':metadata['elapsed_seconds'],
                   'peak_gpu_memory_bytes':max(r['peak_gpu_memory_bytes'] for r in records),
                   'failures':metadata['failures'],'postprocessor_command':sys.argv,
                   'postprocessor_sha256':base.sha256(__file__),
                   'audit':'same data/episode hashes and full-support query reference predictions; all role partitions and validation winners verified',
                   'per_episode':[{'dataset':r['dataset'],'episode_id':r['episode_id'],'evaluation':r['evaluation']} for r in records],
                   'limitations':['few-shot unit validation uses only one image/class',
                                  'local units are contextual latent clusters; global fallback used for missing evidence',
                                  'this frozen-model diagnostic does not evaluate the imported joint adaptation baseline',
                                  'query classifier uses a fixed five-fold ensemble; no query label tuning']})
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ['per_episode','settings']},indent=2))


if __name__=='__main__':main()
