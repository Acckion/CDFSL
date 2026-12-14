"""Preregistered label-free extension comparisons; accuracy opened only afterward."""
import argparse
from datetime import datetime,timezone
import json
import sys
import time
import numpy as np
from response_target_qualification import ROOT,read,write,sha,npdata,probability,unit
from response_analytic_replay import decode_p,decode_logits
from response_split_acquisition import account


def teacher_logits(v,h):
    shape=v.shape[:-1];x=v.reshape(-1,v.shape[-1]).astype(float)
    x/=np.linalg.norm(x,axis=-1,keepdims=True)
    z=np.stack([((x-h['mu'][f])/h['scale'][f])@h['w'][f]+.2 for f in range(5)])
    # The archived actual teacher uses temperature .25 (not raw ridge scores).
    # See student_evidence_response.py:140 and run_evidence_response_replication.py:63.
    return 4*z.reshape(5,*shape,5)


def teacher_rules(output,h):
    z=teacher_logits(output['original'],h)
    own=teacher_logits(output['own'],h)
    new=teacher_logits(output['crossed'],h)
    oldp=probability(own-z[:,:,:,None,:]).mean(0)
    newp=probability(new-z[:,:,:,None,None,:]).mean(0)
    return decode_p(oldp),decode_p(newp),dict(old_probability=oldp,new_probability=newp)


def student_rules(output):
    z=output['original'].astype(float);own=output['own'].astype(float);new=output['crossed'].astype(float)
    old=-((own-z[:,:,None,:])-(own-z[:,:,None,:]).mean(-1,keepdims=True)).sum(-2)/3
    delta=new-z[:,:,None,None,:]
    fresh=-(delta-delta.mean(-1,keepdims=True)).sum(-2)/3
    np.testing.assert_allclose(old,decode_p(probability(own-z[:,:,None,:])),atol=2e-12,rtol=0)
    np.testing.assert_allclose(fresh,decode_p(probability(delta)),atol=2e-12,rtol=0)
    return old,fresh


def components(x):
    grand=x.mean((1,2),keepdims=True);image=x.mean(2,keepdims=True)-grand;template=x.mean(1,keepdims=True)-grand
    residual=x-grand-image-template
    assert np.max(abs(x-(grand+image+template+residual)))<1e-12
    return dict(grand=grand,image=image,template=template,interaction=residual)


def main(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='clip_completed';cfg=m['config']
    for f,h in m['source_hashes'].items():assert sha(run/'source'/f)==h
    for stage in ['teacher','clip']:
        assert m['stages'][stage]['status']=='completed' and sha(run/(stage+'_outputs.json'))==m[stage+'_outputs_sha256']
    teacher={r['task_id']:r for r in read(run/'teacher_outputs.json')}
    student={(r['task_id'],r['condition']):r for r in read(run/'clip_outputs.json')}
    taskrows=[];frozen={};error_max=0.
    for item in read(run/'inputs.json'):
        tid=item['task_id'];r=teacher[tid];assert sha(run/r['path'])==r['sha256']
        tout=npdata(run/r['path']);h=npdata(item['teacher_head_path']);old,t,probs=teacher_rules(tout,h);ids=tout['row_indices']
        cached=npdata(item['teacher_scores'])
        z=teacher_logits(tout['original'],h)
        np.testing.assert_allclose(z,cached['original'][:,ids.ravel()].reshape(z.shape),atol=2e-14,rtol=0)
        cp=probability(cached['changed'][:,ids.ravel()].reshape(5,*ids.shape,2,5)-z[:,:,:,None,:]).mean(0)
        np.testing.assert_allclose(probs['old_probability'],cp,atol=2e-14,rtol=0)
        error_max=max(error_max,float(abs(probs['old_probability']-cp).max()))
        trules=dict(own=old,reduced_own=np.stack([t[:,0,0],t[:,1,1]],1),crossed=np.stack([t[:,0,1],t[:,1,0]],1))
        metrics={};comp={};new_native=npdata(item['native']['path'])['original'][ids.ravel()].reshape(*ids.shape,5)
        frozen[tid+'__indices']=ids;frozen[tid+'__native']=new_native
        for name in cfg['conditions']:
            r=student[tid,name];assert sha(run/r['path'])==r['sha256'];out=npdata(run/r['path']);np.testing.assert_array_equal(out['row_indices'],ids)
            s0,s=student_rules(out);srules=dict(own=s0,reduced_own=np.stack([s[:,0,0],s[:,1,1]],1),crossed=np.stack([s[:,0,1],s[:,1,0]],1))
            metrics[name]={}
            for condition in trules:
                metrics[name][condition]={}
                frozen[tid+'__'+name+'__'+condition]=srules[condition]
                for j,split in enumerate(['U','E']):
                    raw,_=account(srules[condition][:,j],trules[condition][:,j]);direction,_=account(unit(srules[condition][:,j]),unit(trules[condition][:,j]))
                    metrics[name][condition][split]=dict(raw=raw,direction=direction)
            sc,tc=components(s),components(t)
            comp[name]={}
            for component in tc:
                sa,ta=sc[component].reshape(-1,5),tc[component].reshape(-1,5)
                result,_=account(sa,ta)
                comp[name][component]=dict(**result,student_mean_square=float(np.mean(sa**2)),teacher_mean_square=float(np.mean(ta**2)))
        for condition,value in trules.items():frozen[tid+'__teacher__'+condition]=value
        taskrows.append(dict(task_id=tid,dataset=item['dataset'],pair_count=len(ids),metrics=metrics,components=comp,
                             teacher_variation={c:{split:float(np.mean((v[:,j]-v[:,j].mean(0))**2)) for j,split in enumerate(['U','E'])} for c,v in trules.items()},
                             teacher_own_reduced_direction_cosine={split:float(np.mean(np.sum(unit(old[:,j])*unit(trules['reduced_own'][:,j]),-1))) for j,split in enumerate(['U','E'])}))
    # All predictions and label-free metrics are immutable before classification labels enter.
    path=run/'scores.npz';np.savez_compressed(path,**frozen)
    write(run/'label_free_results.json',dict(tasks=taskrows,teacher_cached_probability_max_error=error_max,scores_sha256=sha(path)))
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),scores_sha256=sha(path),label_free_results_sha256=sha(run/'label_free_results.json'),no_new_fits=True))
    def metric(row,name,condition,split):return row['metrics'][name][condition][split]['direction']['trace_correlation']
    comparisons={}
    for treated,control in [('real_response','point_only'),('real_response_anchor','anchor_only')]:
        values={}
        for row in taskrows:
            effects={c:{s:metric(row,treated,c,s)-metric(row,control,c,s) for s in ['U','E']} for c in ['own','reduced_own','crossed']}
            values[row['task_id']]=dict(gain=effects,
                severity_gain_change={s:effects['reduced_own'][s]-effects['own'][s] for s in ['U','E']},
                crossed_position_gain_change={s:effects['crossed'][s]-effects['reduced_own'][s] for s in ['U','E']})
        comparisons[treated+'_minus_'+control]=values
    # Task bootstrap only: neither images nor adaptive-development episodes become independent confirmation.
    rng=np.random.default_rng(cfg['analysis']['bootstrap_seed']);draws=rng.integers(4,size=(cfg['analysis']['bootstrap_draws'],4,4))
    def report(v):
        assert v.shape==(4,4);boot=np.stack([v[i,draws[:,i]].mean(1) for i in range(4)]).mean(0)
        return dict(mean=float(v.mean()),descriptive_95_interval=np.quantile(boot,[.025,.975]).tolist(),
                    by_dataset={d:float(v[i].mean()) for i,d in enumerate(cfg['datasets'])})
    aggregate={}
    for comparison,values in comparisons.items():
        aggregate[comparison]={}
        for condition in ['own','reduced_own','crossed']:
            for split in ['U','E']:
                v=np.array([[values[r['task_id']]['gain'][condition][split] for r in taskrows if r['dataset']==d] for d in cfg['datasets']])
                aggregate[comparison]['gain_'+condition+'_'+split]=report(v)
        for condition in ['severity_gain_change','crossed_position_gain_change']:
            for split in ['U','E']:
                v=np.array([[values[r['task_id']][condition][split] for r in taskrows if r['dataset']==d] for d in cfg['datasets']])
                aggregate[comparison][condition+'_'+split]=report(v)
    accuracy={}
    for row in taskrows:
        tid=row['task_id'];indices=frozen[tid+'__indices'];truth=(indices-25)//15
        assert np.all((truth>=0)&(truth<5))
        native=frozen[tid+'__native'];accuracy[tid]={}
        for source in ['teacher',*cfg['conditions']]:
            accuracy[tid][source]={}
            for condition in ['own','reduced_own','crossed']:
                g=frozen[tid+'__'+source+'__'+condition];pred=(.5*unit(native)+.5*unit(g)).argmax(-1)
                accuracy[tid][source][condition]={s:dict(correct=int(np.sum(pred[:,j]==truth[:,j])),total=len(indices)) for j,s in enumerate(['U','E'])}
        accuracy[tid]['native']={s:dict(correct=int(np.sum(native[:,j].argmax(-1)==truth[:,j])),total=len(indices)) for j,s in enumerate(['U','E'])}
    result=dict(status='completed_pending_audit',config=cfg,comparisons=aggregate,per_task_comparisons=comparisons,secondary_accuracy=accuracy,
                label_free_results_sha256=sha(run/'label_free_results.json'),scores_sha256=sha(path),new_fits=0,query_labels_for_selection=False,
                confirmation=False,goal_complete=False,CPU_analysis_seconds=time.monotonic()-start)
    write(run/'summary.json',result);m.update(status='analyzed_pending_audit',summary_sha256=sha(run/'summary.json'),scores_sha256=sha(path),CPU_analysis_seconds=result['CPU_analysis_seconds'])
    write(run/'metadata.json',m);print(json.dumps(dict(status=m['status'],run=str(run.relative_to(ROOT)),comparisons=aggregate)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=lambda x: (ROOT/x).resolve());main(p.parse_args().run)
