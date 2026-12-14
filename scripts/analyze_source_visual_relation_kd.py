"""Prespecified acquisition/readout/retention accounting; no fitted target selector."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, relation_np, normalized, timer
from run_observer_readout_match import processed, ridge


def feature_metrics(x, teacher, batches):
    x, teacher = normalized(x), normalized(teacher)
    batch_mse = [float(np.square(relation_np(x[b])-relation_np(teacher[b])).mean()) for b in batches]
    a, b = x-x.mean(0), teacher-teacher.mean(0)
    ga, gb = a@a.T, b@b.T
    cka = np.sum(ga*gb)/np.sqrt(np.sum(ga*ga)*np.sum(gb*gb))
    return dict(mean_batch_relation_MSE=float(np.mean(batch_mse)), centered_linear_CKA=float(cka),
                centered_feature_energy=float(np.square(a).sum(1).mean()),
                average_off_diagonal_cosine=float((np.square(x.sum(0)).sum()-len(x))/(len(x)*(len(x)-1))))


def register(run):
    cfg = read(run/'registration.json')['config']
    source_tasks = ROOT/'experiments/runs/20261019T175942_599809Z_source_comparison_coverage/tasks.json'
    write(run/'analysis_registration.json', dict(status='registered_before_new_model_outputs', UTC=datetime.now(timezone.utc).isoformat(),
          analysis_source_sha256=sha(__file__), source_task_path=str(source_tasks), source_task_sha256=sha(source_tasks),
          validation_batches='One fixed permutation with seed20261026 per source split; contiguous disjoint16rows, shared across all representations.',
          baseline='Archived initial_logits/native_logits/frozen_F/adapted_F; all100rows unchanged.',
          source_ridge='Existing96uniform validation tasks, five queries/class; fixed lambda1 and support-only preprocessing, not checkpoint selection.',
          target_statistics=cfg['target']['statistics'], target_outcomes_read=False, no_new_fits=True))


def analyze(run):
    cfg=read(run/'registration.json')['config']; start=time.monotonic(); timer(cfg['budget']['CPU_analysis_seconds'])
    registration=read(run/'analysis_registration.json')
    assert registration['analysis_source_sha256']==sha(__file__)
    assert registration['source_task_sha256']==sha(registration['source_task_path'])
    assert read(run/'state.json')['status']=='gpu_complete'
    with np.load(ROOT/cfg['source_run']/'source_features.npz') as z:
        baseline={split:z[split+'_X'].copy() for split in ['train','validation']}
    with np.load(ROOT/cfg['qwen_run']/'source_qwen_features.npz') as z:
        teacher={split:z[split+'_V'].copy() for split in ['train','validation']}
    features={'baseline':baseline}
    for condition in ['real','shuffle']:
        with np.load(run/f'source_{condition}_features.npz') as z:
            features[condition]={s:z[s].copy() for s in ['train','validation']}
    metrics={}
    for split,n in [('train',2048),('validation',256)]:
        batches=np.random.default_rng(20261026).permutation(n).reshape(-1,16)
        metrics[split]={k:feature_metrics(v[split],teacher[split],batches) for k,v in features.items()}
    source_tasks=[t for t in read(registration['source_task_path']) if t['split']=='validation']
    source_rows=[]
    sy=np.repeat(np.arange(5),5)
    for task in source_tasks:
        rows=task['uniform']['rows']; counts={}
        for name,feature in features.items():
            counts[name]=int(np.sum(ridge(processed(feature['validation'][rows]))[25:].argmax(1)==sy))
        counts['teacher']=int(np.sum(ridge(processed(teacher['validation'][rows]))[25:].argmax(1)==sy))
        source_rows.append(dict(task_id=task['task_id'],focal_class=task['focal_class'],query_count=25,counts=counts))
    source_counts={k:sum(r['counts'][k] for r in source_rows) for k in source_rows[0]['counts']}
    target_records=read(run/'target_records.json'); by={(r['task_id'],r['condition']):r for r in target_records}
    tasks=read(run/'tasks.json'); rows=[]; predictions={}; truth=np.repeat(np.arange(5),15)
    for task in tasks:
        tid=task['task_id']; scores={}
        with np.load(task['cached']['output']) as z:
            scores.update(baseline_joint_text=z['native_logits'][25:].copy(), baseline_initial_text=z['initial_logits'][25:].copy(),
                          baseline_frozen_visual_ridge=ridge(processed(z['frozen_F']))[25:],
                          baseline_joint_visual_ridge=ridge(processed(z['adapted_F']))[25:])
        for condition in ['real','shuffle']:
            record=by[tid,condition]; assert sha(run/record['output'])==record['output_sha256']
            with np.load(run/record['output']) as z:
                scores.update({condition+'_joint_text':z['joint_logits'][25:].copy(), condition+'_initial_text':z['initial_logits'][25:].copy(),
                               condition+'_frozen_visual_ridge':ridge(processed(z['frozen_features']))[25:],
                               condition+'_joint_visual_ridge':ridge(processed(z['joint_features']))[25:]})
        pred={k:v.argmax(1) for k,v in scores.items()}
        for name,p in pred.items():predictions[tid+'__'+name]=p
        native_good=pred['baseline_joint_text']==truth
        rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],query_count=75,
                         counts={k:int(np.sum(p==truth)) for k,p in pred.items()},
                         transitions_vs_native={k:dict(corrected=int(np.sum((p==truth)&~native_good)),
                                                       broken=int(np.sum((p!=truth)&native_good)),
                                                       changed=int(np.sum(p!=pred['baseline_joint_text']))) for k,p in pred.items()}))
    assert len(rows)==80 and len(target_records)==160
    def stats(left,right=None,level=.95):
        a=np.array([[r['counts'][left]-(r['counts'][right] if right else 0) for r in rows if r['dataset']==d] for d in cfg['datasets']])
        rng=np.random.default_rng(20261026); draws=rng.integers(0,20,size=(4000,4,20))
        means=np.stack([a[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/75
        tail=(1-level)/2
        return dict(mean_pp=float(a.mean()*100/75), descriptive_CI_pp=np.quantile(means,[tail,1-tail]).tolist(),confidence_level=level,
                    by_dataset_pp={d:float(a[i].mean()*100/75) for i,d in enumerate(cfg['datasets'])})
    pairs={
      'real_joint_minus_native':('real_joint_text','baseline_joint_text'),
      'real_joint_minus_shuffle':('real_joint_text','shuffle_joint_text'),
      'shuffle_joint_minus_native':('shuffle_joint_text','baseline_joint_text'),
      'real_frozen_ridge_minus_baseline':('real_frozen_visual_ridge','baseline_frozen_visual_ridge'),
      'real_frozen_ridge_minus_shuffle':('real_frozen_visual_ridge','shuffle_frozen_visual_ridge'),
      'real_initial_text_minus_baseline':('real_initial_text','baseline_initial_text'),
      'real_joint_ridge_minus_baseline':('real_joint_visual_ridge','baseline_joint_visual_ridge'),
      'real_joint_ridge_minus_shuffle':('real_joint_visual_ridge','shuffle_joint_visual_ridge')}
    result=dict(status='complete_analysis_pending_independent_aggregate_audit',config=cfg,source_feature_metrics=metrics,
                source_validation_query_assignments=2400,source_validation_correct=source_counts,
                target_accuracy={k:stats(k) for k in rows[0]['counts']},
                target_contrasts={k:stats(*v,level=.975 if k in ['real_joint_minus_native','real_joint_minus_shuffle'] else .95) for k,v in pairs.items()},
                target_counts={k:sum(r['counts'][k] for r in rows) for k in rows[0]['counts']},
                source_validation_ridge_rows=source_rows,target_rows=rows,
                source_neural_fits=2,target_neural_fits=160,GPU_seconds=read(run/'state.json')['GPU_seconds'],
                CPU_analysis_seconds=time.monotonic()-start,old_target_development=True,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    np.savez_compressed(run/'analysis_predictions.npz',**predictions);write(run/'analysis.json',result)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['source_feature_metrics','source_validation_correct','target_counts','target_contrasts']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','analyze']);p.add_argument('--run',required=True);args=p.parse_args()
    (register if args.stage=='register' else analyze)(ROOT/args.run)
