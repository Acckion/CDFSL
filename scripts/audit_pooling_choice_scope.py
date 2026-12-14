"""Replay the three explicitly posthoc oracle accounts without choosing a method."""
import argparse
import sys
import time
from pathlib import Path
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha
from teacher_reference_span import unit_logit


def main(run):
    begin=time.monotonic();z=np.load(run/'scores.npz');tasks=read(run/'tasks.json')
    named=['headroom','choice_scope','action_headroom'];results={n:read(run/(n+'_results.json')) for n in named}
    for n in named:
        assert results[n]['registration_sha256']==sha(run/(n+'_registration.json'))
        assert read(run/(n+'_registration.json'))['posthoc']
    by={n:{r['key']:r for r in result['episodes']} for n,result in results.items()}
    for t in tasks:
        k=t['key'];y=np.repeat(np.arange(5),t['nq']//5);pair=z[k+'__pair'];a,b=pair.T;r=z[k+'__pair_conditional'];j=z[k+'__joint'];jp=j.argmax(-1)
        wp=np.where(z[k+'__pair_weighted']>=.5,a,b);head_pred=np.where(r>=.5,a[None],b[None]);hits=head_pred==y[None]
        h=by['headroom'][k];c=by['choice_scope'][k];f=by['action_headroom'][k]
        scalar_possible=0;allwrong=0;jwrong=0;jright=0;oracle=0
        for i,yi in enumerate(y):
            if yi in pair[i]:
                some=any(head_pred[head,i]==yi for head in range(5));oracle+=int(some);allwrong+=int(not some)
                possible=some and wp[i]!=yi;scalar_possible+=int(possible);jwrong+=int(possible and jp[i]!=yi);jright+=int(possible and jp[i]==yi)
        assert h['weighted_wrong_but_some_head_correct']==scalar_possible and h['within_pair_all_heads_wrong']==allwrong
        assert c['query_oracle_correct']==oracle and c['possible_corrections_joint_wrong']==jwrong and c['possible_corrections_joint_correct']==jright
        assert c['single_head_correct']==hits.sum(1).tolist() and c['episode_global_oracle_correct']==int(hits.sum(1).max())
        pairoracle=0
        for aa in range(5):
            for bb in range(aa+1,5):
                idx=[i for i in range(len(y)) if set(pair[i])=={aa,bb}]
                pairoracle+=max(sum(int(head_pred[head,i]==y[i]) for i in idx) for head in range(5))
        assert c['candidate_pair_oracle_correct']==pairoracle
        full=(unit_logit(j)[None]+unit_logit(z[k+'__heads'])).argmax(-1);pooled=(unit_logit(j)+unit_logit(z[k+'__arithmetic'])).argmax(-1)
        hist=[0]*5;extra=0;anycorrect=0
        for i,yi in enumerate(y):
            n=sum(int(full[head,i]==yi) for head in range(5));anycorrect+=int(n>0 or pooled[i]==yi)
            if jp[i]!=yi and pooled[i]!=yi and n>0:hist[n-1]+=1;extra+=1
        assert f['extra_actions_beyond_both_joint_and_pool']==extra and f['extra_action_correct_head_count_histogram']==hist
        assert f['query_oracle_heads_or_pool_correct']==anycorrect
        assert f['head_fusion_correct']==[sum(int(full[h,i]==y[i]) for i in range(len(y))) for h in range(5)]
    for name,result in results.items():
        for group,values in result['aggregate'].items():
            rows=[r for r in result['episodes'] if (r['source'] if group=='source' else not r['source'] if group=='target_all' else r['dataset']==group)]
            for field,value in values.items():
                if field=='correct_head_count_histogram':assert value==[sum(r['extra_action_correct_head_count_histogram'][i] for r in rows) for i in range(5)]
                else:assert value==sum(r[field] for r in rows)
    audit=dict(status='passed',posthoc=True,tasks=len(tasks),query_assignments=6800,three_scope_accounts_replayed=True,
        code_sha256=sha(Path(__file__)),input_hashes={str(run/(n+'_results.json')):sha(run/(n+'_results.json')) for n in named},
        command=[sys.executable,*sys.argv],CPU_seconds=time.monotonic()-begin,GPU_seconds=0,no_selected_method=True)
    write(run/'choice_scope_audit.json',audit);print(audit)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();main(ROOT/a.run)
