"""Scalar audit of score-link reconstruction,hard eligibility,and soft tie policies."""
import argparse
from pathlib import Path
import os
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer


def normalized(x):
    c=x-x.mean(axis=-1,keepdims=True);return c/np.sqrt((c*c).sum(axis=-1,keepdims=True))


def softmax(x):
    v=np.exp(x-x.max(axis=-1,keepdims=True));return v/v.sum(axis=-1,keepdims=True)


def main(run):
    begin=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];timer(cfg['budget']['CPU_audit_seconds'])
    for kind in ['source_hashes','input_hashes']:
        for path,h in reg[kind].items():assert sha(Path(path))==h,path
    m=read(run/'predictions_frozen_before_outcomes.json');assert m['predictions_sha256']==sha(run/'predictions.npz') and m['tasks_sha256']==sha(run/'tasks.json')
    z=np.load(run/'predictions.npz');raw=np.load(ROOT/cfg['score_run']/'scores.npz');summary=read(run/'summary.json');rowmap={r['task_id']:r for r in summary['episodes']};n_tables=n_preds=0;maxerr=0.
    for t in read(run/'tasks.json'):
        tid=t['task_id'];teacher=raw[tid+'__teacher_heads'];native=raw[tid+'__native_logits'];n=normalized(native);h=normalized(teacher);pool=normalized(np.log(softmax(teacher).mean(0)))
        scores=np.array([n+pool,n,*[n+x for x in h]]).transpose(1,0,2);prob=softmax(normalized(scores))
        maxerr=max(maxerr,float(np.max(abs(prob-z[tid+'__probabilities']))));np.testing.assert_allclose(prob,z[tid+'__probabilities'],atol=1e-12,rtol=0)
        actions=z[tid+'__hard_actions'];np.testing.assert_array_equal(scores.argmax(-1),actions);regions=z[tid+'__regions']
        for direction,start in [('B_to_C',0),('C_to_B',25)]:
            ids=list(range(start,start+25));y=np.tile(np.repeat(np.arange(5),5),2);expected=[]
            for g,record in enumerate(t['directions'][direction]['audit_regions']):
                ix=[i for i in ids if regions[i]==g];counts=[sum(actions[i,a]==y[i] for i in ix) for a in range(7)];eligible=[a for a in range(7) if counts[a]==max(counts)]
                losses=[sum(sum((prob[i,a,c]-int(y[i]==c))**2 for c in range(5)) for i in ix) for a in range(7)]
                # Exact shuffle expectation by a uniform independently assigned audit label draw.
                # Marginally this equals label permutation even when labels repeat.
                shuffled=[sum(sum(sum((prob[i,a,c]-int(y[j]==c))**2 for c in range(5)) for j in ix)/len(ix) for i in ix) for a in range(7)] if ix else [0.]*7
                tol=cfg['selection']['numeric_tie_absolute_tolerance'];choices=[eligible[0],next(a for a in eligible if losses[a]<=min(losses[b] for b in eligible)+tol),next(a for a in eligible if shuffled[a]<=min(shuffled[b] for b in eligible)+tol)]
                np.testing.assert_allclose(losses,record['observed_Brier'],atol=1e-12,rtol=0);np.testing.assert_allclose(shuffled,record['shuffle_expected_Brier'],atol=1e-12,rtol=0)
                assert counts==record['hard_counts'] and choices==record['choices'];expected.append(choices);n_tables+=1
            for name,idx in [('heldout',list(range(25,50)) if start==0 else list(range(25))),('query',list(range(50,125)))]:
                truth=np.repeat(np.arange(5),len(idx)//5);prediction=np.array([[actions[i,expected[regions[i]][j]] for j in range(3)] for i in idx]);np.testing.assert_array_equal(prediction,z[tid+'__'+direction+'__'+name+'__predictions']);n_preds+=prediction.size
                row=rowmap[tid]['directions'][direction][name]
                for pi,policy in enumerate(['hard_priority','brier_tie','shuffle_expected_tie']):
                    expected_correct=sum(prediction[i,pi]==truth[i] for i in range(len(idx)))
                    assert expected_correct==row['policies'][policy]['correct']
                    assert row['policies'][policy]['correct']-row['policies']['hard_priority']['correct']==row['policies'][policy]['rescues']-row['policies'][policy]['breaks']
    old=read(ROOT/cfg['context_run']/'summary.json')
    for name in ['heldout','query']:
        v=summary['aggregate']['target_all'][name];ov=old['aggregate']['target_all'][name];assert v['policies']['hard_priority']['correct']==ov['native_pair_correct'] and v['pooled_correct']==ov['pooled_correct']
    assert not summary['query_label_fitting'] and not summary['goal_complete'] and summary['GPU_seconds']==0
    write(run/'audit.json',dict(status='passed',tasks=8,region_tables_replayed=n_tables,policy_predictions_replayed=n_preds,
         full_action_probability_vectors=8*125*7,max_probability_error=maxerr,
         hard_eligibility_and_original_policy_exact=True,expected_shuffle_scalar_identity_verified=True,
         summary_sha256=sha(run/'summary.json'),registration_sha256=sha(run/'registration.json'),auditor_sha256=sha(Path(__file__)),
         command=[sys.executable,*sys.argv],CPU_seconds=time.monotonic()-begin,GPU_seconds=0,new_neural_fits=0,new_readout_fits=0,new_visual_forwards=0))
    print({'status':'passed','tables':n_tables,'predictions':n_preds,'max_probability_error':maxerr})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';main(ROOT/a.run)
