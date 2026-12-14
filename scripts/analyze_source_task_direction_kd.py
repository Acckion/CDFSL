"""Prespecified source acquisition and final target endpoints for three matched arms."""
import argparse
import time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha,timer
from source_task_direction_kd import check,task_numpy
from run_observer_readout_match import processed,ridge,unit


def statistics(rows,left,right,cfg,level=.95):
    x=np.array([[r['counts'][left]-(r['counts'][right] if right else 0) for r in rows if r['dataset']==d] for d in cfg['datasets']],int)
    draws=np.random.default_rng(20261031).integers(0,20,(4000,4,20))
    means=sum(x[i][draws[:,i]].sum(1) for i in range(4))*100/6000;tail=(1-level)/2
    return dict(mean_pp=float(x.sum()*100/6000),descriptive_CI_pp=np.quantile(means,[tail,1-tail]).tolist(),confidence_level=level,
                by_dataset_pp={d:float(x[i].sum()*100/1500) for i,d in enumerate(cfg['datasets'])})


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    cfg=check(run,full=True)['config'];timer(cfg['budget']['CPU_analysis_seconds']);start=time.monotonic()
    assert read(run/'state.json')['status']=='gpu_complete' and read(run/'process.json')['status']=='completed'
    parent=ROOT/cfg['parent_run'];old=read(parent/'registration.json')['config'];features={}
    with np.load(ROOT/old['source_run']/'source_features.npz') as z:features['baseline']={sp:z[sp+'_X'].copy() for sp in ['train','validation']}
    with np.load(ROOT/cfg['source_teacher_run']/'source_qwen_features.npz') as z:features['Qwen']={sp:z[sp+'_V'].copy() for sp in ['train','validation']}
    for condition in cfg['source']['conditions']:
        with np.load(run/f'source_{condition}_features.npz') as z:features[condition]={sp:z[sp].copy() for sp in ['train','validation']}
    source_rows=[];source_scores={};truth=np.repeat(np.arange(5),5)
    for task in read(ROOT/cfg['source_teacher_run']/'tasks.json'):
        ids=task['assignments']['rows'];sp=task['split'];scores={name:task_numpy(bank[sp][ids]) for name,bank in features.items()}
        pred={name:v.argmax(1) for name,v in scores.items()};b=pred['baseline']==truth;t=pred['Qwen']==truth
        with np.load(ROOT/cfg['source_teacher_run']/'outputs'/f"{task['task_id']}.npz") as z:
            np.testing.assert_allclose(scores['baseline'],z['CLIP_scores'][25:],atol=1e-9,rtol=0)
            np.testing.assert_allclose(scores['Qwen'],z['Qwen_scores'][25:],atol=1e-9,rtol=0)
        row=dict(task_id=task['task_id'],split=sp,nquery=25,counts={k:int((v==truth).sum()) for k,v in pred.items()},
                 direction_MSE={k:float(np.square(unit(v)-unit(scores['Qwen'])).mean()) for k,v in scores.items()},
                 corrects_baseline={k:int((~b&(v==truth)).sum()) for k,v in pred.items()},
                 breaks_baseline={k:int((b&(v!=truth)).sum()) for k,v in pred.items()},
                 teacher_exclusive_count=int((~b&t).sum()),teacher_exclusive_correct={k:int((~b&t&(v==truth)).sum()) for k,v in pred.items()})
        source_rows.append(row)
        for k,v in scores.items():source_scores[task['task_id']+'__'+k]=v
    source={}
    for sp in ['train','validation']:
        rr=[r for r in source_rows if r['split']==sp];n=sum(r['nquery'] for r in rr)
        source[sp]=dict(tasks=len(rr),nquery=n,correct={k:sum(r['counts'][k] for r in rr) for k in features},
             mean_direction_MSE={k:float(np.mean([r['direction_MSE'][k] for r in rr])) for k in features},
             corrects_baseline={k:sum(r['corrects_baseline'][k] for r in rr) for k in features},
             breaks_baseline={k:sum(r['breaks_baseline'][k] for r in rr) for k in features},
             teacher_exclusive_count=sum(r['teacher_exclusive_count'] for r in rr),
             teacher_exclusive_correct={k:sum(r['teacher_exclusive_correct'][k] for r in rr) for k in features})
    records=read(run/'target_records.json');assert len(records)==240
    by={(r['task_id'],r['condition']):r for r in records};tasks=read(run/'tasks.json');rows=[];predictions={};truth=np.repeat(np.arange(5),15)
    for task in tasks:
        tid=task['task_id']
        with np.load(task['cached']['output']) as z:
            scores=dict(baseline_joint_text=z['native_logits'][25:].copy(),baseline_initial_text=z['initial_logits'][25:].copy(),
                        baseline_frozen_ridge=ridge(processed(z['frozen_F']))[25:],baseline_joint_ridge=ridge(processed(z['adapted_F']))[25:])
        for c in cfg['source']['conditions']:
            r=by[tid,c];assert sha(run/r['output'])==r['output_sha256']
            with np.load(run/r['output']) as z:
                scores.update({c+'_joint_text':z['joint_logits'][25:].copy(),c+'_initial_text':z['initial_logits'][25:].copy(),
                               c+'_frozen_ridge':ridge(processed(z['frozen_features']))[25:],c+'_joint_ridge':ridge(processed(z['joint_features']))[25:]})
        pred={k:v.argmax(1) for k,v in scores.items()};good=pred['baseline_joint_text']==truth
        rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],nquery=75,
                    counts={k:int((v==truth).sum()) for k,v in pred.items()},
                    transitions_vs_native={k:dict(corrected=int((~good&(v==truth)).sum()),broken=int((good&(v!=truth)).sum()),changed=int((v!=pred['baseline_joint_text']).sum())) for k,v in pred.items()}))
        for k,v in pred.items():predictions[tid+'__'+k]=v
    primary={k:statistics(rows,'teacher_joint_text',right,cfg,1-.05/3) for k,right in [
             ('teacher_minus_native','baseline_joint_text'),('teacher_minus_labels','labels_joint_text'),('teacher_minus_within_class_shuffle','within_class_shuffle_joint_text')]}
    result=dict(status='analysis_complete_pending_independent_audit',config=cfg,source=source,source_rows=source_rows,
                target_rows=rows,target_accuracy={k:statistics(rows,k,None,cfg) for k in rows[0]['counts']},
                target_primary=primary,target_counts={k:sum(r['counts'][k] for r in rows) for k in rows[0]['counts']},
                registration_sha256=sha(run/'registration.json'),analysis_script_sha256=sha(__file__),
                GPU_seconds=read(run/'state.json')['GPU_seconds'],CPU_seconds=time.monotonic()-start,
                source_neural_fits=3,target_neural_fits=240,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'analysis.json',result);np.savez_compressed(run/'analysis_predictions.npz',**predictions);np.savez_compressed(run/'source_task_scores.npz',**source_scores)
    print({'source_validation':source['validation'],'target_counts':result['target_counts'],'primary':primary,'CPU_seconds':result['CPU_seconds']},flush=True)


if __name__=='__main__':main()
