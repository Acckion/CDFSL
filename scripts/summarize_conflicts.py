"""Curate completed support conflict measurements, without choosing thresholds."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from diagnose_conflicts import summary
from conflict_metrics import auc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    metadata=json.loads((args.run/'metadata.json').read_text())
    records=[json.loads((args.run/r['file']).read_text()) for r in metadata['completed']]
    result=summary(records)
    for condition in result['conditions']:
        selected=[r for r in records if r['dataset']==condition['dataset']]
        rows=[q for r in selected for q in r['conflicts']]
        pairs=defaultdict(Counter)
        for r in selected:
            for q in r['conflicts']:
                pair=(r['episode_id'],*sorted([q['old_class'],q['new_class']]))
                pairs[pair][q['outcome']]+=1
        mixed=[counts for counts in pairs.values() if counts['corrected'] and counts['harmed']]
        condition['mixed_episode_class_pairs']=len(mixed)
        condition['corrected_or_harmed_queries_in_mixed_pairs']=sum(c['corrected']+c['harmed'] for c in mixed)
        condition['oracle_accept_by_episode_unordered_pair_upper_bound_pp']=100*sum(max(0,c['corrected']-c['harmed']) for c in pairs.values())/(75*len(selected))
        condition['oracle_accept_by_query_upper_bound_pp']=100*condition['outcomes']['corrected']/(75*len(selected))
        condition['oracle_note']='Query-label diagnostic upper bounds only, not deployed or fitted classifiers.'
        for name,metric in condition['metrics'].items():
            positives=[q[name] for q in rows if q['outcome']=='corrected']
            wrong=[q[name] for q in rows if q['outcome']=='both_wrong']
            others=[q[name] for q in rows if q['outcome']!='corrected']
            metric['both_wrong_mean']=sum(wrong)/len(wrong) if wrong else None
            metric['corrected_vs_all_other_descriptive_auc']=auc(positives,others)
    result.update(status=metadata['status'],smoke_only=metadata['smoke_only'],
                  run=str(args.run),settings=metadata['settings'],
                  elapsed_seconds=metadata['elapsed_seconds'],
                  peak_gpu_memory_gib=max(r['peak_gpu_memory_bytes'] for r in records)/1024**3,
                  git_commit=metadata['git_commit'],completed_episodes=len(records),failures=metadata['failures'],
                  replay_max_abs_score_difference=max(v['max_abs'] for r in records for v in r['replay_drift'].values()),
                  replay_prediction_disagreements=sum(v['prediction_disagreements'] for r in records for v in r['replay_drift'].values()))
    output=Path(__file__).resolve().parents[1]/'experiments/results/conflict_support_diagnostic_20261006.json'
    result['postprocess_command']=__import__('sys').argv
    result['postprocess_source_sha256']=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','completed_episodes','elapsed_seconds','peak_gpu_memory_gib','replay_max_abs_score_difference','replay_prediction_disagreements']},indent=2))


if __name__=='__main__':main()
