"""Match every image's trueKD feature displacement with shuffled tangent directions."""
import argparse
from datetime import datetime,timezone
import time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha,timer,normalized
from run_observer_readout_match import processed,ridge
from source_kd_teacher_origin import cells,aggregate
from analyze_source_visual_relation_kd import feature_metrics

CONFIG=ROOT/'experiments/configs/source_kd_displacement_null.json'


def counterfactual(x,r,s):
    x,r,s=[normalized(z) for z in [x,r,s]]
    c=np.einsum('nd,nd->n',x,r);clipped=int(np.sum((c<-1)|(c>1)));c=np.clip(c,-1,1)
    tangent=s-np.einsum('nd,nd->n',x,s)[:,None]*x
    length=np.linalg.norm(tangent,axis=1);scale=np.sqrt(np.maximum(1-c*c,0))
    assert not np.any((length<1e-12)&(scale>1e-10)),'Undefined matched direction.'
    u=np.zeros_like(tangent);np.divide(tangent,length[:,None],out=u,where=length[:,None]>=1e-12)
    n=c[:,None]*x+scale[:,None]*u
    errors=dict(norm=float(np.max(np.abs(np.linalg.norm(n,axis=1)-1))),
                cosine=float(np.max(np.abs(np.einsum('nd,nd->n',n,x)-c))),
                squared_displacement=float(np.max(np.abs(np.square(n-x).sum(1)-np.square(r-x).sum(1)))))
    assert max(errors.values())<1e-10
    return n,dict(max_errors=errors,clipped_cosines=clipped,rows=len(x))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['register','analyze']);args=parser.parse_args()
    cfg=read(CONFIG);run=ROOT/cfg['parent_run'];source=ROOT/cfg['source_teacher_run'];target=ROOT/cfg['target_teacher_run']
    timer(cfg['CPU_seconds']);parent=read(run/'registration.json')['config'];registration_path=run/'displacement_null_registration.json'
    assert read(run/'teacher_origin_audit.json')['status']=='passed_independent_primal_SVD_and_class_indicator_audit'
    paths=[run/'source_real_features.npz',run/'source_shuffle_features.npz',run/'source_images.json',run/'tasks.json',run/'target_records.json',
           run/'analysis_predictions.npz',run/'teacher_origin.json',source/'source_qwen_features.npz',source/'tasks.json',
           ROOT/parent['source_run']/'source_features.npz',ROOT/'scripts/source_kd_teacher_origin.py',ROOT/'scripts/run_observer_readout_match.py',ROOT/'scripts/analyze_source_visual_relation_kd.py']
    if args.stage=='register':
        assert not registration_path.exists()
        write(registration_path,dict(status='registered_before_null_outputs',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
              source_hashes={str(p):sha(p) for p in [CONFIG,__file__]},input_hashes={str(p):sha(p) for p in paths},
              teacher_origin_outcomes_already_opened=True,null_outputs_not_yet_computed=True))
        print('Imagewise-displacement null registered.');return
    start=time.monotonic();reg=read(registration_path)
    for p,h in {**reg['source_hashes'],**reg['input_hashes']}.items():assert sha(p)==h,p
    # Synthetic rowwise identities,including exact zero change,precede real readouts.
    rng=np.random.default_rng(20261027);x,r,s=[rng.normal(size=(32,9)) for _ in range(3)];r[0]=x[0]
    _,smoke=counterfactual(x,r,s)
    write(run/'displacement_null_math_smoke.json',dict(status='passed',**smoke))
    with np.load(ROOT/parent['source_run']/'source_features.npz') as z:base={sp:z[sp+'_X'].copy() for sp in ['train','validation']}
    real,shuffle={},{}
    for arm,out in [('real',real),('shuffle',shuffle)]:
        with np.load(run/f'source_{arm}_features.npz') as z:out.update({sp:z[sp].copy() for sp in base})
    null={};invariants=[]
    for sp in base:
        null[sp],inv=counterfactual(base[sp],real[sp],shuffle[sp]);invariants.append(dict(scope=sp,**inv))
    teacher_origin=read(run/'teacher_origin.json');old_source={r['task_id']:r for r in teacher_origin['source_rows']};source_rows=[]
    truth=np.repeat(np.arange(5),5);predictions={}
    for task in read(source/'tasks.json'):
        score=ridge(processed(null[task['split']][task['assignments']['rows']]))[25:]
        with np.load(source/'outputs'/f"{task['task_id']}.npz") as z:
            pred={'F':z['CLIP_scores'][25:].argmax(1),'T':z['Qwen_scores'][25:].argmax(1),'N':score.argmax(1)}
        cell=cells({k:v==truth for k,v in pred.items()},['F','T'])
        for name,v in cell.items():assert v['count']==old_source[task['task_id']]['cells'][name]['count']
        source_rows.append(dict(task_id=task['task_id'],split=task['split'],cells=cell))
        predictions['source__'+task['task_id']]=score.argmax(1)
    with np.load(run/'analysis_predictions.npz') as z:student={k:z[k].copy() for k in z.files}
    records={(r['task_id'],r['condition']):r for r in read(run/'target_records.json')};target_rows=[];truth=np.repeat(np.arange(5),15)
    for task in read(run/'tasks.json'):
        assert sha(task['cached']['output'])==task['cached']['output_sha256']
        with np.load(task['cached']['output']) as z:x=z['frozen_F'].copy()
        arms={}
        for arm in ['real','shuffle']:
            record=records[task['task_id'],arm];p=run/record['output'];assert sha(p)==record['output_sha256']
            with np.load(p) as z:arms[arm]=z['frozen_features'].copy()
        n,inv=counterfactual(x,arms['real'],arms['shuffle']);invariants.append(dict(scope=task['task_id'],**inv))
        nscore=ridge(processed(n))[25:];pred={'N':nscore.argmax(1)}
        with np.load(target/'scores'/f"{task['task_id']}.npz") as z:pred['T']=z['V_ridge'].argmax(1)
        pred.update({k:student[task['task_id']+'__'+name] for k,name in [('B','baseline_joint_text'),('F','baseline_frozen_visual_ridge'),('K','real_frozen_visual_ridge'),('SF','shuffle_frozen_visual_ridge')]})
        correct={k:v==truth for k,v in pred.items()}
        target_rows.append(dict(task_id=task['task_id'],dataset=task['dataset'],counts={k:int(v.sum()) for k,v in correct.items()},cells=cells(correct,['B','F','T'])))
        predictions['target__'+task['task_id']]=pred['N']
    def stat(left,right=None):
        a=np.array([[r['counts'][left]-(r['counts'][right] if right else 0) for r in target_rows if r['dataset']==d] for d in parent['datasets']])
        draws=np.random.default_rng(20261027).integers(0,20,size=(4000,4,20))
        values=np.stack([a[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/75
        return dict(mean_pp=float(a.mean()*100/75),descriptive_CI95_pp=np.quantile(values,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].mean()*100/75) for i,d in enumerate(parent['datasets'])})
    with np.load(source/'source_qwen_features.npz') as z:t=z['validation_V'].copy()
    result=dict(status='completed_imagewise_displacement_matched_frozen_control',date='2026-10-23',config=cfg,
                source={sp:aggregate([r for r in source_rows if r['split']==sp]) for sp in base},source_rows=source_rows,
                source_validation_teacher_metrics=feature_metrics(null['validation'],t,np.random.default_rng(20261026).permutation(256).reshape(-1,16)),
                target=aggregate(target_rows),target_rows=target_rows,target_accuracy=stat('N'),
                target_contrasts={k:stat('N',v) for k,v in [('null_minus_real','K'),('null_minus_baseline','F'),('null_minus_shuffle','SF')]},
                invariants=invariants,CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,new_fixed_ridge_solutions=304,
                registration_sha256=sha(registration_path),independent_confirmation=False,new_method_claim=False,goal_complete=False,
                scope='Conditional direction control retains realKDimagewise magnitudes;not teacher-free,not a parameter-matched update,no postcontrol joint adaptation.')
    np.savez_compressed(run/'displacement_null_predictions.npz',**predictions)
    write(run/'displacement_null.json',result);write(ROOT/'experiments/results/source_kd_displacement_null_20261023.json',result)
    print({k:result[k] for k in ['source','source_validation_teacher_metrics','target_accuracy','target_contrasts','target','CPU_seconds']})


if __name__=='__main__':main()
