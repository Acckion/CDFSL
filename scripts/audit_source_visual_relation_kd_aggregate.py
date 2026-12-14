"""Recompute classification and source relation summaries using independent algebra."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from audit_source_visual_relation_kd import ROOT, read, sha, ridge, gram


def source_stats(x, teacher):
    x=np.asarray(x,dtype=np.float64);x=x/np.sqrt((x*x).sum(1))[:,None]
    y=np.asarray(teacher,dtype=np.float64);y=y/np.sqrt((y*y).sum(1))[:,None]
    order=np.random.default_rng(20261026).permutation(len(x)).reshape(-1,16)
    errors=[]
    for b in order:
        gx,gy=gram(x[b]),gram(y[b]);errors.append(float(((gx-gy)*(gx-gy)).sum()/256))
    a=x-x.mean(0);b=y-y.mean(0)
    cross=a.T@b;xx=a.T@a;yy=b.T@b
    cka=float((cross*cross).sum()/np.sqrt((xx*xx).sum()*(yy*yy).sum()))
    return dict(mean_batch_relation_MSE=float(np.mean(errors)),centered_linear_CKA=cka,
                centered_feature_energy=float(np.square(a).sum()/len(a)),
                average_off_diagonal_cosine=float((np.dot(x.sum(0),x.sum(0))-len(x))/(len(x)*(len(x)-1))))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    start=time.monotonic();assert read(run/'integrity_audit.json')['status']=='passed'
    result=read(run/'analysis.json');cfg=result['config'];tasks=read(run/'tasks.json');rows={r['task_id']:r for r in result['target_rows']}
    records={(r['task_id'],r['condition']):r for r in read(run/'target_records.json')}
    with np.load(run/'analysis_predictions.npz') as z:pred={k:z[k].copy() for k in z.files}
    truth=np.repeat(np.arange(5),15);recounts={};max_score_error=0
    for task in tasks:
        tid=task['task_id'];scores={}
        with np.load(task['cached']['output']) as z:
            scores.update(baseline_joint_text=z['native_logits'][25:],baseline_initial_text=z['initial_logits'][25:],
                          baseline_frozen_visual_ridge=ridge(z['frozen_F'])[25:],baseline_joint_visual_ridge=ridge(z['adapted_F'])[25:])
        for condition in ['real','shuffle']:
            with np.load(run/records[tid,condition]['output']) as z:
                scores.update({condition+'_initial_text':z['initial_logits'][25:],condition+'_joint_text':z['joint_logits'][25:],
                               condition+'_frozen_visual_ridge':ridge(z['frozen_features'])[25:],
                               condition+'_joint_visual_ridge':ridge(z['joint_features'])[25:]})
        native=scores['baseline_joint_text'].argmax(1);native_good=native==truth;counts={}
        for name,score in scores.items():
            prediction=score.argmax(1);np.testing.assert_array_equal(pred[tid+'__'+name],prediction)
            counts[name]=int((prediction==truth).sum());assert counts[name]==rows[tid]['counts'][name]
            transition=dict(corrected=int(((prediction==truth)&~native_good).sum()),broken=int(((prediction!=truth)&native_good).sum()),changed=int((prediction!=native).sum()))
            assert transition==rows[tid]['transitions_vs_native'][name]
        recounts[tid]=counts
    counts={k:sum(r[k] for r in recounts.values()) for k in next(iter(recounts.values()))};assert counts==result['target_counts']
    for key in result['target_accuracy']:
        by=[sum(recounts[t['task_id']][key] for t in tasks if t['dataset']==d)/15 for d in cfg['datasets']]
        np.testing.assert_allclose(by,list(result['target_accuracy'][key]['by_dataset_pp'].values()),atol=1e-12,rtol=0)
        np.testing.assert_allclose(counts[key]/60,result['target_accuracy'][key]['mean_pp'],atol=1e-12,rtol=0)
    pairs={
      'real_joint_minus_native':('real_joint_text','baseline_joint_text'),
      'real_joint_minus_shuffle':('real_joint_text','shuffle_joint_text'),
      'shuffle_joint_minus_native':('shuffle_joint_text','baseline_joint_text'),
      'real_frozen_ridge_minus_baseline':('real_frozen_visual_ridge','baseline_frozen_visual_ridge'),
      'real_frozen_ridge_minus_shuffle':('real_frozen_visual_ridge','shuffle_frozen_visual_ridge'),
      'real_initial_text_minus_baseline':('real_initial_text','baseline_initial_text'),
      'real_joint_ridge_minus_baseline':('real_joint_visual_ridge','baseline_joint_visual_ridge'),
      'real_joint_ridge_minus_shuffle':('real_joint_visual_ridge','shuffle_joint_visual_ridge')}
    indices=np.random.default_rng(20261026).integers(0,20,size=(4000,4,20))
    for name,(left,right) in pairs.items():
        values=np.array([[recounts[t['task_id']][left]-recounts[t['task_id']][right] for t in tasks if t['dataset']==d] for d in cfg['datasets']])
        # Independent multiplicity-weighted sum, rather than gathering values as author analysis.
        boot=np.zeros(4000)
        for domain in range(4):
            multiplicity=np.zeros((4000,20),dtype=int)
            for b in range(4000):multiplicity[b]=np.bincount(indices[b,domain],minlength=20)
            boot+=multiplicity@values[domain]
        boot=boot/60
        level=result['target_contrasts'][name]['confidence_level'];tail=(1-level)/2
        np.testing.assert_allclose(np.quantile(boot,[tail,1-tail]),result['target_contrasts'][name]['descriptive_CI_pp'],atol=2e-12,rtol=0)
        np.testing.assert_allclose(values.sum()/60,result['target_contrasts'][name]['mean_pp'],atol=1e-12,rtol=0)
    with np.load(ROOT/cfg['source_run']/'source_features.npz') as z:source={'baseline':{s:z[s+'_X'].copy() for s in ['train','validation']}}
    with np.load(ROOT/cfg['qwen_run']/'source_qwen_features.npz') as z:teacher={s:z[s+'_V'].copy() for s in ['train','validation']}
    for condition in ['real','shuffle']:
        with np.load(run/f'source_{condition}_features.npz') as z:source[condition]={s:z[s].copy() for s in ['train','validation']}
    for split in ['train','validation']:
        for condition in ['baseline','real','shuffle']:
            metrics=source_stats(source[condition][split],teacher[split])
            for k,v in metrics.items():np.testing.assert_allclose(v,result['source_feature_metrics'][split][condition][k],rtol=1e-10,atol=1e-12)
    registration=read(run/'analysis_registration.json');source_tasks={t['task_id']:t for t in read(registration['source_task_path'])}
    source_counts={k:0 for k in ['baseline','real','shuffle','teacher']};sy=np.repeat(np.arange(5),5)
    for row in result['source_validation_ridge_rows']:
        ids=source_tasks[row['task_id']]['uniform']['rows']
        for name in source_counts:
            feature=teacher['validation'] if name=='teacher' else source[name]['validation']
            count=int((ridge(feature[ids])[25:].argmax(1)==sy).sum())
            assert count==row['counts'][name];source_counts[name]+=count
    assert source_counts==result['source_validation_correct']
    report=dict(status='passed',target_task_conditions=160,target_method_query_predictions=72000,
                source_relation_metric_groups=6,source_validation_task_readouts=384,primary_and_secondary_contrast_CIs=8,
                method='Independent primal-SVD ridge, covariance-form CKA, multiplicity bootstrap, direct prediction/transition recount.',
                CPU_seconds=time.monotonic()-start,goal_complete=False)
    (run/'aggregate_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
