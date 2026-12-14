"""Connect actual source KD to matched archived raw-teacher class decisions."""
import argparse
from datetime import datetime, timezone
from itertools import product
import time
import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer, normalized
from run_observer_readout_match import processed, ridge

CONFIG = ROOT/'experiments/configs/source_kd_teacher_origin.json'


def gram(x):
    x=normalized(x);x-=x.mean(0)
    g=x@x.T
    return g/np.sqrt(np.square(g).sum())


def block_projection(g, classes, per_class):
    means=g.reshape(classes,per_class,classes,per_class).mean((1,3))
    return np.repeat(np.repeat(means,per_class,0),per_class,1)


def cells(correct, partition):
    out={}
    for values in product([0,1],repeat=len(partition)):
        mask=np.ones(len(next(iter(correct.values()))),dtype=bool)
        for key,value in zip(partition,values):mask&=correct[key]==value
        name='_'.join(k+str(v) for k,v in zip(partition,values))
        counts={key:int((mask&value).sum()) for key,value in correct.items()}
        selected=[i for i in range(len(mask)) if all(int(correct[key][i])==value for key,value in zip(partition,values))]
        assert len(selected)==int(mask.sum())
        for key in correct:assert counts[key]==sum(int(correct[key][i]) for i in selected)
        out[name]=dict(count=len(selected),correct=counts)
    return out


def aggregate(rows):
    out={}
    for key in rows[0]['cells']:
        parts=[row['cells'][key] for row in rows]
        out[key]=dict(count=sum(p['count'] for p in parts),correct={m:sum(p['correct'][m] for p in parts) for m in parts[0]['correct']})
    return out


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['register','analyze']);args=parser.parse_args()
    cfg=read(CONFIG);run=ROOT/cfg['parent_run'];target=ROOT/cfg['target_teacher_run'];source=ROOT/cfg['source_teacher_run']
    timer(cfg['CPU_seconds']);registration_path=run/'teacher_origin_registration.json'
    assert read(run/'aggregate_audit.json')['status']==read(source/'audit.json')['status']==read(target/'audit.json')['status']=='passed'
    target_tasks=read(run/'tasks.json');old_target={t['task_id']:t for t in read(target/'tasks.json')}
    for task in target_tasks:
        for key in ['dataset','episode_id','assignments','image_keys']:assert task[key]==old_target[task['task_id']][key]
    sm=read(source/'metadata.json');tm=read(target/'metadata.json')
    assert sm['expected_parameter_hash']==tm['expected_parameter_hash']
    source_records=read(source/'records.json');source_tasks=read(source/'tasks.json')
    assert len(target_tasks)==80 and len(source_tasks)==224
    assert sum(t['split']=='train' for t in source_tasks)==128
    assert sum(t['split']=='validation' for t in source_tasks)==96
    parent=read(run/'registration.json')['config']
    paths=[run/'analysis_predictions.npz',run/'analysis.json',run/'tasks.json',run/'source_images.json',
           run/'source_real_features.npz',run/'source_shuffle_features.npz',source/'source_qwen_features.npz',
           source/'metadata.json',source/'audit.json',source/'records.json',source/'tasks.json',
           target/'metadata.json',target/'audit.json',target/'tasks.json',
           ROOT/parent['source_run']/'source_features.npz',
           ROOT/'scripts/run_observer_readout_match.py',ROOT/'scripts/source_visual_relation_kd.py']
    paths += [source/r['path'] for r in source_records]
    paths += [target/'scores'/f"{t['task_id']}.npz" for t in target_tasks]
    if args.stage=='register':
        assert not registration_path.exists()
        write(registration_path,dict(status='registered_before_teacher_origin_outputs',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
              source_hashes={str(p):sha(p) for p in [CONFIG,__file__]},input_hashes={str(p):sha(p) for p in paths},
              raw_teacher_parameter_hash=sm['expected_parameter_hash'],source_target_teacher_interface_checked=True,
              new_target_prediction_rule=False))
        print('Teacher-origin accounting registered.');return
    start=time.monotonic();reg=read(registration_path)
    for path,digest in {**reg['source_hashes'],**reg['input_hashes']}.items():assert sha(path)==digest,path
    specs=read(run/'source_images.json');parent=read(run/'registration.json')['config']
    with np.load(ROOT/parent['source_run']/'source_features.npz') as z:base={s:z[s+'_X'].copy() for s in specs}
    with np.load(source/'source_qwen_features.npz') as z:teacher={s:z[s+'_V'].copy() for s in specs}
    changed={}
    for arm in ['real','shuffle']:
        with np.load(run/f'source_{arm}_features.npz') as z:changed[arm]={s:z[s].copy() for s in specs}
    geometry={}
    for split,per_class in [('train',32),('validation',16)]:
        spec=specs[split];index=read(spec['index']);assert sha(spec['index'])==spec['index_sha256']
        nclass=len(spec['class_names'])
        for i,name in enumerate(spec['class_names']):assert set(spec['array_ids'][i*per_class:(i+1)*per_class])<=set(index['class_indices'][name])
        tg=gram(teacher[split]);components={}
        for name,x in [('baseline',base[split]),('real',changed['real'][split]),('shuffle',changed['shuffle'][split])]:
            sg=gram(x);delta=sg-tg;block=block_projection(delta,nclass,per_class);residual=delta-block
            total=float(np.square(delta).sum());bc=float(np.square(block).sum());rc=float(np.square(residual).sum())
            assert abs(total-bc-rc)<1e-12 and abs(np.sum(block*residual))<1e-12
            assert abs(total-2*(1-np.sum(sg*tg)))<1e-12
            components[name]=dict(normalized_centered_Gram_error=total,class_block_error=bc,remaining_error=rc,CKA=float(np.sum(sg*tg)))
        geometry[split]=components
    by_record={r['task_id']:r for r in source_records};source_rows=[];truth=np.repeat(np.arange(5),5)
    for task in source_tasks:
        record=by_record[task['task_id']];path=source/record['path'];assert sha(path)==record['sha256']
        with np.load(path) as z:pred={'F':z['CLIP_scores'][25:].argmax(1),'T':z['Qwen_scores'][25:].argmax(1)}
        for arm,key in [('real','K'),('shuffle','SF')]:pred[key]=ridge(processed(changed[arm][task['split']][task['assignments']['rows']]))[25:].argmax(1)
        correct={key:value==truth for key,value in pred.items()}
        source_rows.append(dict(task_id=task['task_id'],split=task['split'],cells=cells(correct,['F','T'])))
    source_counts={s:aggregate([r for r in source_rows if r['split']==s]) for s in specs}
    source_val={k:sum(c['correct'][k] for c in source_counts['validation'].values()) for k in ['F','T','K','SF']}
    expected=read(run/'analysis.json')['source_validation_correct']
    assert source_val=={'F':expected['baseline'],'T':expected['teacher'],'K':expected['real'],'SF':expected['shuffle']}
    with np.load(run/'analysis_predictions.npz') as z:student={k:z[k].copy() for k in z.files}
    target_rows=[];truth=np.repeat(np.arange(5),15)
    names={'B':'baseline_joint_text','F':'baseline_frozen_visual_ridge','K':'real_frozen_visual_ridge',
           'A':'real_joint_text','V':'real_joint_visual_ridge','SF':'shuffle_frozen_visual_ridge','SA':'shuffle_joint_text'}
    for task in target_tasks:
        with np.load(target/'scores'/f"{task['task_id']}.npz") as z:
            pred={'T':z['V_ridge'].argmax(1)}
            assert np.array_equal(z['native'].argmax(1),student[task['task_id']+'__baseline_joint_text'])
            assert np.array_equal(z['F0_ridge'].argmax(1),student[task['task_id']+'__baseline_frozen_visual_ridge'])
        pred.update({key:student[task['task_id']+'__'+name] for key,name in names.items()})
        correct={key:value==truth for key,value in pred.items()}
        target_rows.append(dict(task_id=task['task_id'],dataset=task['dataset'],cells=cells(correct,['B','F','T'])))
    result=dict(status='completed_with_independent_scalar_cell_accounting',date='2026-10-23',config=cfg,source_geometry=geometry,
                source=source_counts,source_rows=source_rows,source_validation_correct=source_val,
                target=aggregate(target_rows),target_by_dataset={d:aggregate([r for r in target_rows if r['dataset']==d]) for d in parent['datasets']},
                target_rows=target_rows,registration_sha256=sha(registration_path),CPU_seconds=time.monotonic()-start,GPU_seconds=0,
                new_neural_fits=0,new_fixed_source_ridge_solutions=448,new_target_classifier_fits=0,
                independent_confirmation=False,new_method_claim=False,goal_complete=False,
                scope='Oracle-conditioned teacher-origin description,not a learned correctness gate,causal acquisition proof or evidence that class-block residuals are nuisance.')
    write(run/'teacher_origin.json',result);write(ROOT/'experiments/results/source_kd_teacher_origin_20261023.json',result)
    print({key:result[key] for key in ['source_geometry','source','source_validation_correct','target','CPU_seconds']})


if __name__=='__main__':main()
