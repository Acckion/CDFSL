"""Predeclared cached-path diagnostics; classification labels used only here."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from atha_specificity import TRAIN,AUDIT,ALL_LABELS,metrics


def summarize(run):
    started=time.monotonic();meta=json.loads((run/'metadata.json').read_text());cfg=meta['config']
    assert meta['stages']['full']['status']=='completed'
    rows=[json.loads(l) for l in (run/'full_tasks.jsonl').read_text().splitlines()]
    episodes=[]
    for r in rows:
        with np.load(run/r['output']) as a:s={k:a[k] for k in a.files}
        s['value_random_mean']=np.mean([s[f'value_random_{seed}'] for seed in range(2091,2111)],axis=0)
        stats={name:{split:metrics(v[ids],ALL_LABELS[ids]) for split,ids in [('train',TRAIN),('audit',AUDIT),('query',np.arange(25,100))]} for name,v in s.items()}
        stats['mean_individual_random']={split:{metric:float(np.mean([stats[f'value_random_{seed}'][split][metric] for seed in range(2091,2111)])) for metric in ['accuracy_pct','nll','mean_margin']} for split in ['train','audit','query']}
        delta=s['full']-s['base'];denom=max(np.linalg.norm(delta),1e-12)
        path={'direct_attention_to_total_ratio':float(np.linalg.norm(s['attention_only']-s['base'])/denom),
              'residual_only_full_error_ratio':float(np.linalg.norm(s['residual_only']-s['full'])/denom),
              'total_full_base_logit_L2':float(denom)}
        with np.load(run/r['trace']) as t:
            path.update(attention_CLS_relative_change_mean=float(t['attention_CLS_relative_change'].mean()),
                        block10_CLS_change_mean=float(t['block10_CLS_change'].mean()),
                        value_high_coverage=float(t['valid_high'].mean()))
        episodes.append({'task_id':r['task_id'],'dataset':r['dataset'],'metrics':stats,'path':path})
    assert len(episodes)==8
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(episodes) if e['dataset']==d]);assert len(ids)==2
        groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    def stat(v):
        x=np.array(v,float)
        return {d:{'mean':round(float(x[ids].mean()),12),'paired_95':np.round(np.quantile(x[draws[d]].mean(1),[.025,.975]),12).tolist()} for d,ids in groups.items()}
    primary=['base','full','attention_only','residual_only','value_high','value_low','value_uniform','mean_individual_random','value_random_mean','value_reverse_high']
    methods={name:{split:{m:stat([e['metrics'][name][split][m] for e in episodes]) for m in ['accuracy_pct','nll']} for split in ['train','audit','query']} for name in primary}
    comparisons={}
    for ref in ['base','full','value_uniform','mean_individual_random','value_low','value_reverse_high']:
        comparisons['value_high_minus_'+ref]={split:{metric:stat([e['metrics']['value_high'][split][metric]-e['metrics'][ref][split][metric] for e in episodes]) for metric in ['accuracy_pct','nll']} for split in ['train','audit','query']}
    mechanism={d:{k:float(np.mean([episodes[i]['path'][k] for i in ids])) for k in ['direct_attention_to_total_ratio','residual_only_full_error_ratio','attention_CLS_relative_change_mean']} for d,ids in groups.items()}
    mechanism_passed=sum(mechanism[d]['direct_attention_to_total_ratio']<=.05 and mechanism[d]['residual_only_full_error_ratio']<=.05 for d in cfg['datasets'])>=3
    selector_conditions={}
    for ref in ['value_uniform','mean_individual_random']:
        c=comparisons['value_high_minus_'+ref]
        q=c['query']['accuracy_pct'];selector_conditions['beats_'+ref]=q['macro']['mean']>=.5 and q['macro']['paired_95'][0]>0
        selector_conditions['audit_favors_high_vs_'+ref]=c['audit']['nll']['macro']['mean']<0
        selector_conditions['domains_vs_'+ref]=sum(q[d]['mean']>0 for d in cfg['datasets'])>=2 and min(q[d]['mean'] for d in cfg['datasets'])>=-1
    result={'status':'summarized','run':str(run),'config':cfg,'episodes':episodes,'statistics':methods,'comparisons':comparisons,
            'path_mechanism':mechanism,'residual_mediation_gate_met':bool(mechanism_passed),
            'selector_gate_components':{k:bool(v) for k,v in selector_conditions.items()},
            'selector_continue_gate_met':bool(all(selector_conditions.values())),
            'query_label_tuning':False,'new_fits':0,'CPU_summary_seconds':time.monotonic()-started}
    (run/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    names=primary
    table=['| 数据集 | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
    for d in [*cfg['datasets'],'macro']:
        table.append('| '+d+' | '+' | '.join(f"{methods[n]['query']['accuracy_pct'][d]['mean']:.2f}" for n in names)+' |')
    (run/'table.md').write_text('\n'.join(table)+'\n')
    print(json.dumps({'mechanism_gate':result['residual_mediation_gate_met'],'selector_gate':result['selector_continue_gate_met'],
                      'macro_accuracy':{n:methods[n]['query']['accuracy_pct']['macro'] for n in names},'path':mechanism,
                      'CPU_summary_seconds':result['CPU_summary_seconds']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();summarize(a.run.resolve())
