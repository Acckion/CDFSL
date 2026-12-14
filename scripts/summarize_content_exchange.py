"""Audit and curate a completed exchange pilot without fitting query labels."""
import argparse
import json
import sys
from pathlib import Path
import torch
import compare_adaptation as base
from diagnose_content_exchange import summarize, stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.run=args.run.resolve()
    metadata=json.loads((args.run/'metadata.json').read_text())
    if metadata['status']!='completed' or metadata['smoke_only']:
        raise ValueError('Only completed nonsmoke runs can be curated')
    records=[json.loads((args.run/entry['file']).read_text()) for entry in metadata['completed']]
    for record in records:
        for effect in record['effects']:
            held={c*5+effect['fold'] for c in range(5)}
            assert effect['recipient'] in held
            for condition,expected in [('same',effect['recipient_class']),('cross',effect['other_class'])]:
                detail=effect[condition]
                assert detail['donor_id'] not in held
                assert detail['donor_id']//5==expected
                assert len(detail['recipient_slots'])==4
                assert len(detail['donor_slots'])==4
            predicted=effect['cross']['margin_drop']-effect['same']['margin_drop']
            assert abs(predicted-effect['contrast'])<1e-12
    output=summarize(records)
    for condition in output['conditions']:
        group=[r for r in records if r['dataset']==condition['dataset']]
        effects=[e for r in group for e in r['effects'] if e['kind']=='selected']
        x=torch.tensor([e['cross']['mean_displacement']-e['same']['mean_displacement'] for e in effects])
        y=torch.tensor([e['contrast'] for e in effects])
        correlation=float(torch.corrcoef(torch.stack([x,y]))[0,1]) if len(x)>1 and x.std()>0 and y.std()>0 else None
        pair_folds=[]
        for record in group:
            pairs={tuple(e['pair']) for e in record['effects']}
            for pair in pairs:
                means=[]
                for fold in range(5):
                    rows=[e['contrast'] for e in record['effects'] if tuple(e['pair'])==pair and e['fold']==fold and e['kind']=='selected']
                    if rows: means.append(sum(rows)/len(rows))
                if len(means)>=4:
                    pair_folds.append({'episode':record['episode_id'],'pair':pair,
                                       'folds':len(means),'positive_folds':sum(v>0 for v in means)})
        condition['selected_effect_displacement_pearson']=correlation
        condition['eligible_pair_procedure_fold_consistency']={
            'pairs_with_at_least_4_evaluated_folds':len(pair_folds),
            'pairs_positive_in_at_least_4_folds':sum(r['positive_folds']>=4 for r in pair_folds),
            'semantic_unit_recurrence_claimed':False}
        condition['selected_positive_intervention_fraction']=stats([e['contrast'] for e in effects])['positive_fraction']
        condition['selected_original_absolute_margin']=stats([abs(e['original_margin']) for e in effects])
        condition['selected_contrast_when_pair_originally_correct']=stats([e['contrast'] for e in effects if e['original_margin']>0])
        condition['selected_contrast_when_pair_originally_wrong']=stats([e['contrast'] for e in effects if e['original_margin']<=0])
        condition['selected_donor_matching']={c:{
            'cosine':stats([e[c]['mean_cosine'] for e in effects]),
            'displacement':stats([e[c]['mean_displacement'] for e in effects]),
            'mean_unique_donor_slots':stats([e[c]['donor_unique_slots'] for e in effects])['mean']}
            for c in ['same','cross']}
    output.update({'status':metadata['status'],'run':str(args.run.relative_to(base.ROOT)),
                   'settings':metadata['settings'],'git_commit':metadata['git_commit'],
                   'weights_sha256':metadata['weights_sha256'],
                   'elapsed_seconds':metadata['elapsed_seconds'],
                   'peak_gpu_memory_bytes':max(r['peak_gpu_memory_bytes'] or 0 for r in records),
                   'failures':metadata['failures'],
                   'audit':'all evaluated donors exclude held images; classes, patch counts and contrasts verified',
                   'postprocessor_sha256':base.sha256(__file__),
                   'postprocessor_command':sys.argv,
                   'limitations':['latent units not verified semantic parts', 'count matched; displacement not matched',
                                  'contextual patch exchanges retain original CLS',
                                  'query accuracy is a reference, not exchange classifier accuracy']})
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__': main()
