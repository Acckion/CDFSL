"""Algebraic source counterexample: improved KD loss with invariant classification."""
import argparse
from datetime import datetime, timezone
import json
import time
import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, normalized, timer
from analyze_source_visual_relation_kd import feature_metrics
from run_observer_readout_match import processed, ridge
from audit_source_visual_relation_kd import ridge as primal_ridge

CONFIG=ROOT/'experiments/configs/source_relation_cone_witness.json'


def mean_cosine(x):
    x=normalized(x);n=len(x)
    return float((np.square(x.sum(0)).sum()-n)/(n*(n-1)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['register','analyze']);args=parser.parse_args()
    cfg=read(CONFIG);run=ROOT/cfg['parent_run'];reg=read(run/'registration.json');source=reg['config'];start=time.monotonic();timer(cfg['CPU_seconds'])
    inputs=[ROOT/source['source_run']/'source_features.npz',ROOT/source['qwen_run']/'source_qwen_features.npz',
            ROOT/'experiments/runs/20261019T175942_599809Z_source_comparison_coverage/tasks.json']
    if args.stage=='register':
        write(run/'cone_witness_registration.json',dict(status='registered_before_witness_outcomes',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
              source_hashes={str(p):sha(p) for p in [CONFIG,__file__]},input_hashes={str(p):sha(p) for p in inputs},target_outcomes_read=False))
        print('registered fixed source-only cone witness');return
    registered=read(run/'cone_witness_registration.json')
    for p,h in {**registered['source_hashes'],**registered['input_hashes']}.items():assert sha(p)==h
    with np.load(inputs[0]) as z:original={s:normalized(z[s+'_X']) for s in ['train','validation']}
    with np.load(inputs[1]) as z:teacher={s:normalized(z[s+'_V']) for s in ['train','validation']}
    mean_x,mean_t=mean_cosine(original['train']),mean_cosine(teacher['train'])
    a=(mean_t-mean_x)/(1-mean_x);assert 0<a<1
    transformed={s:np.column_stack([np.sqrt(1-a)*x,np.full(len(x),np.sqrt(a))]) for s,x in original.items()}
    metrics={};gram_error=0;centered_error=0
    for split,n in [('train',2048),('validation',256)]:
        x=original[split];v=transformed[split]
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),np.ones(n),atol=5e-15,rtol=0)
        expected=(1-a)*(x@x.T)+a
        err=float(np.max(np.abs(v@v.T-expected)));gram_error=max(err,gram_error);assert err<1e-13
        batches=np.random.default_rng(20261026).permutation(n).reshape(-1,16)
        metrics[split]={name:feature_metrics(feature,teacher[split],batches) for name,feature in [('baseline',x),('cone',v)]}
        np.testing.assert_allclose(metrics[split]['baseline']['centered_linear_CKA'],metrics[split]['cone']['centered_linear_CKA'],atol=2e-14,rtol=0)
    tasks=[t for t in read(inputs[2]) if t['split']=='validation'];assert len(tasks)==96
    rows=[];max_score_error=0;max_primal_error=0;truth=np.repeat(np.arange(5),5)
    for task in tasks:
        ids=task['uniform']['rows'];x=processed(original['validation'][ids]);z=processed(transformed['validation'][ids])
        err=float(np.max(np.abs(x-z[:,:-1])));centered_error=max(centered_error,err)
        assert np.max(np.abs(z[:,-1]))<1e-13 and err<1e-12
        before=ridge(x);after=ridge(z);primal=primal_ridge(transformed['validation'][ids])
        err=float(np.max(np.abs(before-after)));max_score_error=max(max_score_error,err);assert err<1e-12
        err2=float(np.max(np.abs(after-primal)));max_primal_error=max(max_primal_error,err2);assert err2<1e-10
        np.testing.assert_array_equal(before.argmax(1),after.argmax(1));np.testing.assert_array_equal(after.argmax(1),primal.argmax(1))
        rows.append(dict(task_id=task['task_id'],support_and_query_argmax_identical=True,query_correct=int((before[25:].argmax(1)==truth).sum()),max_score_error=err))
    result=dict(status='completed_independently_audited_algebraic_control',date='2026-10-23',config=cfg,alpha=a,
                mean_training_cosine=dict(CLIP=mean_x,teacher=mean_t,cone=mean_cosine(transformed['train'])),metrics=metrics,
                validation_relation_MSE_reduction_fraction=1-metrics['validation']['cone']['mean_batch_relation_MSE']/metrics['validation']['baseline']['mean_batch_relation_MSE'],
                maximum_Gram_identity_error=gram_error,maximum_processed_feature_error=centered_error,maximum_ridge_score_error=max_score_error,
                maximum_independent_primal_error=max_primal_error,source_validation_rows=rows,source_validation_correct=sum(r['query_correct'] for r in rows),
                source_validation_query_assignments=2400,class_disjoint_source_validation=True,target_query_outcomes_read=False,new_training=False,
                limitations='513D deterministic mathematical witness;not a trained512D CLIP. Demonstrates lack of identification by raw Gram loss,not absence of genuine source learning or target benefit.',
                CPU_seconds=time.monotonic()-start,GPU_seconds=0,registration_sha256=sha(run/'cone_witness_registration.json'),goal_complete=False)
    write(run/'cone_witness.json',result);write(ROOT/'experiments/results/source_relation_cone_witness_20261023.json',result)
    import signal
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['alpha','mean_training_cosine','metrics','validation_relation_MSE_reduction_fraction','maximum_ridge_score_error','source_validation_correct','CPU_seconds']},ensure_ascii=False))


if __name__=='__main__':main()
