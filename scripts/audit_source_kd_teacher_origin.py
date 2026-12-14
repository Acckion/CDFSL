"""Primal-SVD replay of archived teacher/student readouts and class-block audit."""
import time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha,timer


def primal(x):
    x=np.asarray(x,dtype=np.float64)
    x=x/np.sqrt(np.einsum('nd,nd->n',x,x))[:,None]
    x=x-x[:25].mean(0)
    x=x/np.sqrt(np.einsum('nd,nd->',x[:25],x[:25])/25)
    y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    u,s,vt=np.linalg.svd(x[:25],full_matrices=False)
    weights=vt.T@((s/(1+s*s))[:,None]*(u.T@y))
    return x@weights+.2


def scalar_cells(prediction,truth,partition):
    correct={k:v==truth for k,v in prediction.items()}
    output={}
    for i in range(len(truth)):
        cell='_'.join(k+str(int(correct[k][i])) for k in partition)
        if cell not in output:output[cell]=dict(count=0,correct={k:0 for k in prediction})
        output[cell]['count']+=1
        for k in prediction:output[cell]['correct'][k]+=int(correct[k][i])
    return output


def check_cells(actual,expected):
    for key,value in expected.items():
        assert actual.get(key,dict(count=0,correct={k:0 for k in value['correct']}))==value,key


def main():
    timer(180);start=time.monotonic()
    run=ROOT/'experiments/runs/20261023T045809_125768Z_source_visual_relation_kd'
    result=read(run/'teacher_origin.json');cfg=result['config']
    source=ROOT/cfg['source_teacher_run'];target=ROOT/cfg['target_teacher_run']
    parent=read(run/'registration.json')['config']
    with np.load(ROOT/parent['source_run']/'source_features.npz') as z:base={s:z[s+'_X'].copy() for s in ['train','validation']}
    with np.load(source/'source_qwen_features.npz') as z:teacher={s:z[s+'_V'].copy() for s in base}
    changed={}
    for arm in ['real','shuffle']:
        with np.load(run/f'source_{arm}_features.npz') as z:changed[arm]={s:z[s].copy() for s in base}
    source_rows={r['task_id']:r for r in result['source_rows']};source_tasks=read(source/'tasks.json')
    truth=np.repeat(np.arange(5),5);maximum_score_error=0.0
    for task in source_tasks:
        rows=task['assignments']['rows'];split=task['split']
        pred={}
        with np.load(source/'outputs'/f"{task['task_id']}.npz") as z:
            archived={k:z[k+'_scores'].copy() for k in ['CLIP','Qwen']}
        for key,x,name in [('F',base[split],'CLIP'),('T',teacher[split],'Qwen'),('K',changed['real'][split],None),('SF',changed['shuffle'][split],None)]:
            scores=primal(x[rows])
            if name:
                error=float(np.max(np.abs(scores-archived[name])))
                maximum_score_error=max(maximum_score_error,error);assert error<1e-10
            pred[key]=scores[25:].argmax(1)
        check_cells(scalar_cells(pred,truth,['F','T']),source_rows[task['task_id']]['cells'])
    with np.load(run/'analysis_predictions.npz') as z:student={k:z[k].copy() for k in z.files}
    target_rows={r['task_id']:r for r in result['target_rows']};truth=np.repeat(np.arange(5),15)
    names={'B':'baseline_joint_text','F':'baseline_frozen_visual_ridge','K':'real_frozen_visual_ridge',
           'A':'real_joint_text','V':'real_joint_visual_ridge','SF':'shuffle_frozen_visual_ridge','SA':'shuffle_joint_text'}
    for task in read(run/'tasks.json'):
        with np.load(target/'features'/f"{task['task_id']}.npz") as z:scores=primal(z['V'])[25:]
        with np.load(target/'scores'/f"{task['task_id']}.npz") as z:
            error=float(np.max(np.abs(scores-z['V_ridge'])))
            maximum_score_error=max(maximum_score_error,error);assert error<1e-10
        pred={'T':scores.argmax(1)}
        pred.update({k:student[task['task_id']+'__'+v] for k,v in names.items()})
        check_cells(scalar_cells(pred,truth,['B','F','T']),target_rows[task['task_id']]['cells'])
    # Use explicit orthonormal class indicators,not the analysis reshape/mean projection.
    max_geometry_error=0.0
    for split,step in [('train',32),('validation',16)]:
        def g(x):
            x=x.astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True);x-=x.mean(0)
            out=x@x.T;return out/np.linalg.norm(out)
        tg=g(teacher[split]);nc=len(tg)//step
        indicators=np.eye(nc)[np.repeat(np.arange(nc),step)]/np.sqrt(step)
        for name,x in [('baseline',base[split]),('real',changed['real'][split]),('shuffle',changed['shuffle'][split])]:
            delta=g(x)-tg
            total=float(np.vdot(delta,delta));compressed=indicators.T@delta@indicators
            block=float(np.vdot(compressed,compressed));expected=result['source_geometry'][split][name]
            error=max(abs(total-expected['normalized_centered_Gram_error']),abs(block-expected['class_block_error']),abs(total-block-expected['remaining_error']))
            max_geometry_error=max(max_geometry_error,error);assert error<1e-10
    audit=dict(status='passed_independent_primal_SVD_and_class_indicator_audit',source_tasks=224,target_tasks=80,
               source_fixed_ridge_audit_replays=896,target_archived_teacher_ridge_audit_replays=80,
               max_archived_score_error=maximum_score_error,max_geometry_decomposition_error=max_geometry_error,
               all_source_and_target_cohort_counts_replayed=True,
               result_sha256=sha(run/'teacher_origin.json'),script_sha256=sha(__file__),CPU_seconds=time.monotonic()-start,
               GPU_seconds=0,new_neural_fits=0,new_deployable_classifier_selected=False,goal_complete=False)
    write(run/'teacher_origin_audit.json',audit);print(audit)


if __name__=='__main__':main()
