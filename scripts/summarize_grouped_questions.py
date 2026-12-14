"""Audit source group-conditioning experiment without target data."""
import argparse
import json
import math
from pathlib import Path
import statistics
from summarize_diverse_questions import digest,mean_ci


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run=args.run.resolve()
    meta=json.loads((run/'metadata.json').read_text())
    assert meta['status']=='completed' and not meta['smoke_only'] and not meta['failures']
    assert not meta['target_labels_or_features_used']
    source=Path(meta['source_reference'])
    assert digest(source/'metadata.json')==meta['source_reference_metadata_sha256']
    assert digest(run/'source_reference_metadata.json')==meta['source_reference_metadata_sha256']
    old=json.loads((source/'source_validation.json').read_text())
    assert json.loads((run/'training_episodes.json').read_text())==json.loads((source/'training_episodes.json').read_text())
    for split,h in meta['source_cache_sha256'].items():assert digest(source/(split+'_features.pt'))==h
    old_group=json.loads((run/'original_grouping.json').read_text())
    assert old_group['cases']==len(old_group['cases_raw'])==400
    assert abs(statistics.mean(r['mean_l2'] for r in old_group['cases_raw'])-old_group['mean_l2'])<1e-10
    rows=[];validation_sets={}
    for variant in ['union','grouped']:
        directory=run/variant;receipt=json.loads((directory/'metadata.json').read_text())
        assert receipt['status']=='completed' and receipt['completed_steps']==600
        assert not receipt['smoke_only'] and not receipt['failures']
        assert digest(directory/'head_final.pt')==receipt['checkpoint_sha256']
        val=json.loads((directory/'validation.json').read_text());mixed=json.loads((directory/'mixed_validation.json').read_text())
        training=json.loads((directory/'training.json').read_text())
        assert len(val)==len(mixed)==len(old)==40 and len(training)==600
        assert [t['step'] for t in training]==list(range(600))
        assert all(math.isfinite(t[k]) for t in training for k in ['loss','task_loss','regularizer'])
        for v,s,o in zip(val,mixed,old):
            for k in ['episode_id','classes','support_cache_ids','query_cache_ids']:assert v[k]==s[k]==o[k]
            assert v['global_accuracy']==o['global_accuracy']
            assert not set(v['support_cache_ids'])&set(v['query_cache_ids'])
        diagnostic=json.loads((directory/'diagnostic.json').read_text())
        grouping=json.loads((directory/'grouping.json').read_text())
        assert diagnostic['cases']==grouping['cases']==len(diagnostic['cases_raw'])==len(grouping['cases_raw'])==400
        for k,v in diagnostic['means'].items():assert abs(statistics.mean(r[k] for r in diagnostic['cases_raw'])-v)<1e-10
        assert abs(statistics.mean(r['mean_l2'] for r in grouping['cases_raw'])-grouping['mean_l2'])<1e-10
        assert abs(statistics.mean(e['head_accuracy'] for e in val)-receipt['source_validation_head_mean'])<1e-9
        # Each episode has25 queries: canonicalize accuracy to exact integer
        # correct counts to avoid CPU/GPU float32 rounding creating false gaps.
        for collection in [val,mixed]:
            for e in collection:
                canonical=round(e['head_accuracy']/4)*4.
                assert abs(canonical-e['head_accuracy'])<1e-4
                e['head_accuracy']=canonical
        row={'variant':variant,'accuracy_percent':mean_ci([e['head_accuracy'] for e in val]),
             'paired_minus_original_pp':mean_ci([e['head_accuracy']-o['head_accuracy'] for e,o in zip(val,old)]),
             'mixed_generation_accuracy_percent':mean_ci([e['head_accuracy'] for e in mixed]),
             'paired_true_minus_mixed_pp':mean_ci([v['head_accuracy']-s['head_accuracy'] for v,s in zip(val,mixed)]),
             'partition_question_mean_l2':grouping['mean_l2'],'partition_question_max_change':grouping['max_absolute_change'],
             'diagnostic_means':diagnostic['means'],'checkpoint_sha256':receipt['checkpoint_sha256'],
             'per_episode':[{'episode_id':v['episode_id'],'true':v['head_accuracy'],'mixed':s['head_accuracy']} for v,s in zip(val,mixed)]}
        validation_sets[variant]=val;rows.append(row)
    gate=rows[1]['accuracy_percent']['mean']>=statistics.mean(v['head_accuracy'] for v in old) and rows[1]['accuracy_percent']['mean']>rows[0]['accuracy_percent']['mean'] and rows[1]['accuracy_percent']['mean']>rows[1]['mixed_generation_accuracy_percent']['mean'] and rows[1]['partition_question_mean_l2']>.001
    raw_gate=meta['source_gate_passed']
    # The runner uses raw float32 percentages. Report any rounding-only gate
    # discrepancy rather than accepting a spurious strictly-positive difference.
    if gate!=raw_gate:
        assert rows[1]['accuracy_percent']['mean']==rows[1]['mixed_generation_accuracy_percent']['mean'] or rows[1]['accuracy_percent']['mean']==rows[0]['accuracy_percent']['mean']
    result={'status':'audited','run':str(run),'source_run':str(source),'original_accuracy_percent':mean_ci([v['head_accuracy'] for v in old]),
            'original_partition_question_mean_l2':old_group['mean_l2'],'variants':rows,
            'paired_grouped_minus_union_pp':mean_ci([g['head_accuracy']-u['head_accuracy'] for g,u in zip(validation_sets['grouped'],validation_sets['union'])]),
            'primary':'grouped, predeclared','source_gate_passed':gate,'raw_runner_gate_passed':raw_gate,'target_data_used':False,
            'elapsed_seconds':meta['elapsed_seconds'],'peak_gpu_memory_bytes':meta['peak_gpu_memory_bytes'],
            'settings':meta['settings'],'git_commit':meta['git_commit'],'source_cache_sha256':meta['source_cache_sha256'],
            'source_audit_sha256':meta['source_audit_sha256'],'clip_weights_sha256':meta['clip_weights_sha256'],
            'ci_definition':'1.96 * population episode std / sqrt(40); reused small source validation image pool, exploratory',
            'audit':'source cache/checkpoint/source metadata hashes; all600 training manifests and identical40 validation assignments; source support/query disjointness; finite losses;400-case metric means recomputed',
            'accuracy_rounding':'verified all episode accuracies within1e-4pp of exact25-query counts; use integer counts for strict comparisons','postprocessor_sha256':digest(Path(__file__))}
    response_path=run/'source_response_audit.json'
    if response_path.exists():
        response=json.loads(response_path.read_text())
        assert response['source_only'] and not response['target_data_used'] and not response['fit_performed']
        totals=[]
        for variant in response['variants']:
            assert variant['queries']==1000 and len(variant['episodes'])==40
            summary={'variant':variant['variant'],'queries':variant['queries'],'totals':variant['totals'],
                     'mean_absolute_score_change':variant['mean_absolute_score_change']}
            correct=[i for i in range(5) for _ in range(5)]
            for ep in variant['episodes']:
                true=ep['true_predictions'];mixed=ep['mixed_predictions']
                assert ep['prediction_disagreements']==sum(a!=b for a,b in zip(true,mixed))
                assert ep['true_correct_mixed_wrong']==sum(a==c and b!=c for a,b,c in zip(true,mixed,correct))
                assert ep['true_wrong_mixed_correct']==sum(a!=c and b==c for a,b,c in zip(true,mixed,correct))
            for k,v in variant['totals'].items():assert sum(e[k] for e in variant['episodes'])==v
            totals.append(summary)
        result['source_response_audit']={'variants':totals,'elapsed_seconds':response['elapsed_seconds'],
                                       'raw_sha256':digest(response_path),'script_sha256':response['script_sha256']}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','original_partition_question_mean_l2','paired_grouped_minus_union_pp','source_gate_passed']},indent=2))
    for r in rows:print(json.dumps({k:v for k,v in r.items() if k!='per_episode'},indent=2))


if __name__=='__main__':main()
