"""Bounded CPU source response audit; no fitting or target access."""
import argparse
import json
from pathlib import Path
import time
import torch
from grouped_questions import GroupedQuestions
from summarize_diverse_questions import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);args=parser.parse_args()
    run=args.run.resolve();meta=json.loads((run/'metadata.json').read_text())
    assert meta['status']=='completed' and not meta['smoke_only']
    source=Path(meta['source_reference']);cp=source/'validation_features.pt'
    assert digest(cp)==meta['source_cache_sha256']['validation']
    cache=torch.load(cp,map_location='cpu',weights_only=True)
    episodes=json.loads((source/'source_validation.json').read_text())
    torch.set_num_threads(2);target=torch.arange(5).repeat_interleave(5)
    started=time.monotonic();result={'source_only':True,'target_data_used':False,'fit_performed':False,'variants':[]}
    with torch.no_grad():
        for variant in ['union','grouped']:
            checkpoint=run/variant/'head_final.pt';receipt=json.loads((run/variant/'metadata.json').read_text())
            assert digest(checkpoint)==receipt['checkpoint_sha256']
            payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
            head=GroupedQuestions(**payload['architecture']);head.load_state_dict(payload['state_dict']);head.eval()
            rows=[]
            val=json.loads((run/variant/'validation.json').read_text())
            mixed=json.loads((run/variant/'mixed_validation.json').read_text())
            for ep,v,m in zip(episodes,val,mixed):
                if time.monotonic()-started>110:raise TimeoutError('CPU source response audit limit')
                support=cache['tokens'][ep['support_cache_ids']].float();query=cache['tokens'][ep['query_cache_ids']].float()
                true,_=head(support,query,target);altered,_=head(support,query,target,'regrouped')
                p=true.argmax(-1);q=altered.argmax(-1)
                assert abs(float((p==target).sum())*4-v['head_accuracy'])<1e-4
                assert abs(float((q==target).sum())*4-m['head_accuracy'])<1e-4
                rows.append({'episode_id':ep['episode_id'],'true_predictions':p.tolist(),'mixed_predictions':q.tolist(),
                             'prediction_disagreements':int((p!=q).sum()),
                             'true_correct_mixed_wrong':int(((p==target)&(q!=target)).sum()),
                             'true_wrong_mixed_correct':int(((p!=target)&(q==target)).sum()),
                             'mean_absolute_score_change':float((true-altered).abs().mean()),
                             'true_scores':true.tolist(),'mixed_scores':altered.tolist()})
            result['variants'].append({'variant':variant,'queries':len(rows)*25,
                                      'totals':{k:sum(r[k] for r in rows) for k in ['prediction_disagreements','true_correct_mixed_wrong','true_wrong_mixed_correct']},
                                      'mean_absolute_score_change':sum(r['mean_absolute_score_change'] for r in rows)/len(rows),
                                      'episodes':rows})
    result['elapsed_seconds']=time.monotonic()-started;result['script_sha256']=digest(Path(__file__))
    (run/'source_response_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for v in result['variants']:print(json.dumps({k:x for k,x in v.items() if k!='episodes'},indent=2))


if __name__=='__main__':main()
