"""CPU-only constrained function accessibility; no neural training or E-dependent fit."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from response_target_qualification import ROOT,read,write,sha,npdata,probability,unit
from response_split_acquisition import account
from run_kd_readout_replication import timer

CONFIG=ROOT/'experiments/configs/decision_function_accessibility.json'


def center(x):return x-x.mean(-1,keepdims=True)


def preprocess(x,name):
    x=np.asarray(x,dtype=np.float64)
    if name=='native_centered_logits':return center(x)
    norm=np.linalg.norm(x,axis=-1,keepdims=True);assert np.all(norm>1e-12)
    return x/norm


def fit(x,q,ids,ridge):
    mu=x[ids].mean(0);radius=float(np.sqrt(np.mean(np.sum((x[ids]-mu)**2,-1))))
    y=center(np.log(q));ym=y[ids].mean(0)
    phi=(x-mu)/radius if radius>1e-12 else np.zeros_like(x)
    a=np.linalg.solve(phi[ids]@phi[ids].T+ridge*np.eye(len(ids)),y[ids]-ym)
    w=phi[ids].T@a;logits=phi@w+ym
    return dict(mu=mu,radius=np.array(radius),ymean=ym,weights=w),probability(logits)


def effect(p,native):
    ranked=np.empty_like(p)
    for i in range(len(p)):
        order=sorted(range(5),key=lambda c:(-native[i,c],c))
        ranked[i,order]=sorted(p[i],reverse=True)
    return p-ranked


def smoke(ridge):
    rng=np.random.default_rng(20261022);x=rng.normal(size=(60,8));q=probability(x@rng.normal(size=(8,5))+.3)
    ids=list(range(40));h,p=fit(x,q,ids,ridge);a=(x-h['mu'])/float(h['radius']);y=center(np.log(q));yc=y[ids]-h['ymean']
    expected=np.linalg.solve(a[ids].T@a[ids]+ridge*np.eye(8),a[ids].T@yc)
    np.testing.assert_allclose(h['weights'],expected,atol=1e-12,rtol=0)
    xx=x.copy();xx[40:]=rng.normal(size=(20,8))*100;qq=q.copy();qq[40:]=probability(rng.normal(size=(20,5))*4)
    hh,_=fit(xx,qq,ids,ridge)
    for key in h:np.testing.assert_array_equal(h[key],hh[key])
    hz,pz=fit(np.zeros_like(x),q,ids,ridge)
    np.testing.assert_allclose(pz,np.repeat(probability(hz['ymean'][None]),60,0),atol=1e-14,rtol=0)
    assert float(hz['radius'])==0
    return dict(status='passed',dual_vs_primal=True,E_changes_do_not_affect_fit=True,zero_feature_constant=True)


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_total_seconds'])
    parent,clipcache,combined,teacher=[ROOT/cfg[k] for k in ['parent','CLIP_cache','CLIP_completed_audit','teacher_cache']]
    pm=read(parent/'metadata.json');assert pm['status']=='completed_audited' and pm['formal_outcomes_opened']
    assert sha(parent/'summary.json')==pm['summary_sha256']
    assert read(combined/'metadata.json')['status']=='completed_aggregation' and read(combined/'audit.json')['status']=='passed'
    assert read(clipcache/'metadata.json')['status']=='failed'
    tasks=read(parent/'tasks.json');assert len(tasks)==4 and all(t['episode_id']==cfg['episode_id'] for t in tasks)
    assert {t['dataset'] for t in tasks}==set(cfg['datasets'])
    images=read(parent/'images.json');oldimages=read(clipcache/'images.json')
    oldtasks={t['task_id']:t for t in read(clipcache/'tasks.json')};ttasks={t['task_id']:t for t in read(teacher/'tasks.json')}
    oldrows={r['task_id']:r for r in map(json.loads,(clipcache/'full_conditions.jsonl').read_text().splitlines())}
    tins={r['task_id']:r for r in read(teacher/'inputs.json')};inputs={r['task_id']:r for r in read(parent/'inputs.json')}
    scores=npdata(parent/'scores.npz');splits=read(parent/'splits.json');targets=npdata(parent/'targets.npz')
    pins={}
    def pin(p,expected=None):
        p=Path(p);value=sha(p)
        if expected is not None:assert value==expected,str(p)
        pins[str(p)]=value
    for folder,files in [(parent,['metadata.json','summary.json','audit.json','scores.npz','splits.json','tasks.json','images.json','inputs.json','targets.npz','registered_metadata.json','exposure_flag_correction.json']),
                         (clipcache,['metadata.json','tasks.json','images.json','full_conditions.jsonl']),
                         (combined,['metadata.json','audit.json']),
                         (teacher,['metadata.json','tasks.json','inputs.json'])]:
        for f in files:pin(folder/f)
    for f,h in pm['source_hashes'].items():assert sha(parent/'source'/f)==h
    for f,h in pm['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/f)==h
    import torch
    from PIL import Image
    from student_evidence_response import image_tensors
    from data.datamgr import TransformLoader
    torch.set_num_threads(cfg['budget']['threads']);transform=TransformLoader(224).get_composed_transform(aug=False)
    features={};checks=[];max_teacher_error=0.
    for task in tasks:
        tid=task['task_id'];item=inputs[tid];row=oldrows[tid]
        assert task['image_keys']==oldtasks[tid]['image_keys']==ttasks[tid]['image_keys'] and task['class_names']==oldtasks[tid]['class_names']
        assert task['assignments']==oldtasks[tid]['assignments']
        path=clipcache/row['output'];pin(path,row['output_sha256']);z=npdata(path)
        native=npdata(item['controls']['native']['path']);pin(item['controls']['native']['path'],item['controls']['native']['sha256'])
        np.testing.assert_array_equal(z['native_logits'],native['original']);np.testing.assert_array_equal(probability(z['native_logits']),scores[tid+'__native'])
        pin(item['probe_input_path']);views,hashes=image_tensors(task,images,read(item['probe_input_path'])['interventions']);assert hashes==item['input_hashes']
        tensors=[]
        for key in task['image_keys']:
            r=images[key];assert r['sha256']==oldimages[key]['sha256'];pin(r['path'],r['sha256'])
            with Image.open(r['path']) as im:tensors.append(transform(im.convert('RGB')))
        assert torch.equal(torch.stack(tensors),views[:,0]);del tensors,views
        hi=tins[tid];hp=teacher/hi['head_path'];pin(hp,hi['head_sha256']);head=npdata(hp)
        raw=head['V'];x=raw.astype(float);x/=np.linalg.norm(x,axis=-1,keepdims=True)
        logits=4*np.stack([((x-head['mu'][f])/head['scale'][f])@head['w'][f]+.2 for f in range(5)])
        teacher_scores=npdata(item['teacher_path']);pin(item['teacher_path']);np.testing.assert_allclose(logits,teacher_scores['original'],atol=2e-12,rtol=0)
        q=probability(logits).mean(0);err=float(abs(q-scores[tid+'__teacher']).max());max_teacher_error=max(max_teacher_error,err);assert err<2e-14
        u=splits[tid]['U40'];np.testing.assert_array_equal(targets[tid+'__teacher_reference'][u],scores[tid+'__teacher'][u])
        features[tid+'__frozen_CLIP_F']=z['frozen_F'];features[tid+'__native_CLIP_F']=z['adapted_F'];features[tid+'__native_centered_logits']=z['native_logits'];features[tid+'__teacher_Qwen_V']=raw
        checks.append(dict(task_id=tid,raw_image_hashes_verified=True,all100original_CLIP_tensors_bitexact=True,native_logits_bitexact=True,teacher_probability_max_error=err,cache_prefix_registered_completed=True,
                           initial_adapters_sha256=row['initial_adapters_sha256'],native_adapters_sha256=row['trained_adapters_sha256'],frozen_native_features_use_only_S25=True))
    cpu=smoke(cfg['readout']['ridge']);assert not torch.cuda.is_initialized();cpu.update(data_checks=checks,maximum_teacher_probability_error=max_teacher_error)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_decision_function_accessibility');run.mkdir()
    for f,v in [('tasks.json',tasks),('splits.json',splits),('CPU_smoke.json',cpu)]:write(run/f,v)
    np.savez_compressed(run/'features.npz',**features);np.savez_compressed(run/'source_probabilities.npz',**scores)
    sources=['scripts/decision_function_accessibility.py','scripts/response_target_qualification.py','scripts/response_split_acquisition.py','scripts/run_kd_readout_replication.py',
             'scripts/student_evidence_response.py','scripts/compare_adaptation.py','scripts/resolution_information.py','scripts/run_atha_specificity.py',
             str(CONFIG.relative_to(ROOT)),cfg['literature'],'docs/EXPERIMENT_RULES.md']
    for f in sources:
        dest=run/'source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dest)
    for f,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--binary']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/f).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    meta=dict(status='registered_before_readout_fits',config=cfg,source_hashes={f:sha(ROOT/f) for f in sources},parent_hashes=pins,artifacts={f:sha(run/f) for f in ['tasks.json','splits.json','CPU_smoke.json','features.npz','source_probabilities.npz','git-status.txt','git.diff','pip-freeze.txt']},
              git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),weights=pm['weights'],weights_sha256=pm['weights_sha256'],source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],
              command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,torch=torch.__version__,preprocessing=repr(transform),CPU_prepare_seconds=time.monotonic()-start,
              peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,confirmation=False,prior_outcomes_opened=True,goal_complete=False)
    assert meta['peak_host_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'metadata.json',meta);write(run/'registered_metadata.json',meta);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=meta['status'],CPU_prepare_seconds=meta['CPU_prepare_seconds'],max_teacher_error=max_teacher_error)),flush=True)


def metrics(p,t,native):
    raw,e=account(effect(p,native),effect(t,native));direction,f=account(unit(effect(p,native)),unit(effect(t,native)));assert max(e,f)<2e-14
    return dict(teacher_KL=float(np.mean(np.sum(t*(np.log(t)-np.log(p)),-1))),centered_log_MSE=float(np.mean((center(np.log(p))-center(np.log(t)))**2)),
                teacher_top1_agreement=int(np.sum(p.argmax(-1)==t.argmax(-1))),n=len(p),class_assignment_raw=raw,class_assignment_direction=direction,
                zero_teacher_effect_rows=int(np.sum(np.all(effect(t,native)==0,axis=-1))))


def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered_before_readout_fits' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    timer(cfg['budget']['CPU_total_seconds']-m['CPU_prepare_seconds'])
    for f,h in m['source_hashes'].items():assert sha(ROOT/f)==sha(run/'source'/f)==h
    for f,h in m['parent_hashes'].items():assert sha(f)==h
    for f,h in m['artifacts'].items():assert sha(run/f)==h
    features=npdata(run/'features.npz');source=npdata(run/'source_probabilities.npz');tasks=read(run/'tasks.json');splits=read(run/'splits.json');heads={};predictions={};frozen=[];max_svd_error=0.;head_count=0
    for task in tasks:
        tid=task['task_id'];u=splits[tid]['U40'];q=source[tid+'__teacher'];names=list(cfg['feature_families'])
        for name in names:
            x=preprocess(features[tid+'__'+name],name);h,p=fit(x,q,u,cfg['readout']['ridge']);predictions[tid+'__'+name]=p
            for k,v in h.items():heads[tid+'__'+name+'__'+k]=v
            phi=(x-h['mu'])/float(h['radius']) if float(h['radius'])>1e-12 else np.zeros_like(x)
            a,s,v=np.linalg.svd(phi[u],full_matrices=False);y=center(np.log(q[u]));y-=y.mean(0)
            w=v.T@((s/(s*s+cfg['readout']['ridge']))[:,None]*(a.T@y))
            expected=probability(phi@w+h['ymean']);err=float(abs(expected-p).max());max_svd_error=max(max_svd_error,err);assert err<2e-12;head_count+=1
        predictions[tid+'__constant_arithmetic']=np.repeat(q[u].mean(0)[None],100,0)
        predictions[tid+'__constant_logmean']=np.repeat(probability(center(np.log(q[u])).mean(0)[None]),100,0)
        predictions[tid+'__actual_neural']=source[tid+'__teacher_reference'];predictions[tid+'__native']=source[tid+'__native'];predictions[tid+'__actual_teacher']=q
    np.savez_compressed(run/'heads.npz',**heads);np.savez_compressed(run/'predictions.npz',**predictions)
    # All16heads are fixed before fidelity gates or classification outcomes are computed.
    write(run/'fit_freeze.json',dict(UTC=datetime.now(timezone.utc).isoformat(),heads_sha256=sha(run/'heads.npz'),predictions_sha256=sha(run/'predictions.npz'),fixed_readout_fits=head_count,query_labels_used=False))
    rows=[];identities=0
    names=[*cfg['feature_families'],'constant_arithmetic','constant_logmean','actual_neural','native','actual_teacher']
    for task in tasks:
        tid=task['task_id'];u=splits[tid]['U40'];e=splits[tid]['E'];t=source[tid+'__teacher'];n=source[tid+'__native'];values={}
        for name in names:
            p=predictions[tid+'__'+name];assert np.isfinite(p).all() and np.all(p>0);np.testing.assert_allclose(p.sum(-1),1,atol=2e-14,rtol=0)
            values[name]={k:metrics(p[ids],t[ids],n[ids]) for k,ids in [('U',u),('E',e)]};identities+=12
        c=values['constant_arithmetic']['E'];g=values['constant_logmean']['E'];tp=values['teacher_Qwen_V']['E']
        valid=c['teacher_KL']>1e-12 and g['centered_log_MSE']>1e-12
        competence=bool(tp['teacher_KL']<=.5*c['teacher_KL'] and tp['centered_log_MSE']<=.5*g['centered_log_MSE']) if valid else None
        corr=tp['class_assignment_raw']['trace_correlation'];rule=bool(competence and corr is not None and corr>=.7) if competence is not None else None
        clues={}
        for name in ['frozen_CLIP_F','native_CLIP_F']:
            v=values[name]['E'];base=values['native_centered_logits']['E'];clues[name]=dict(KL_at_least20percent_below_actual_neural=bool(v['teacher_KL']<=.8*values['actual_neural']['E']['teacher_KL']),
              rule_MSE_below_constant_and_native_scores=bool(v['class_assignment_raw']['paired_MSE']<min(c['class_assignment_raw']['paired_MSE'],base['class_assignment_raw']['paired_MSE'])),
              teacher_probe_competent=competence,teacher_rule_probe_competent=rule)
        rows.append(dict(task_id=tid,dataset=task['dataset'],metrics=values,teacher_function_probe_competent=competence,teacher_class_assignment_probe_competent=rule,CLIP_clues=clues))
    write(run/'label_free_metrics.json',rows);write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),predictions_sha256=sha(run/'predictions.npz'),label_free_metrics_sha256=sha(run/'label_free_metrics.json')))
    events=0
    for task,row in zip(tasks,rows):
        tid=task['task_id'];truth=np.concatenate([np.arange(25)//5,np.arange(75)//15]);n=source[tid+'__native'];accuracy={}
        for name in names:
            p=predictions[tid+'__'+name];accuracy[name]={}
            for mode,values in [('standalone',p),('half_native',.5*n+.5*p)]:
                pred=values.argmax(-1);accuracy[name][mode]={}
                for split,ids in [('U',splits[tid]['U40']),('E',splits[tid]['E'])]:
                    ids=np.array(ids);correct=pred[ids]==truth[ids];nc=n[ids].argmax(-1)==truth[ids]
                    count=dict(correct=int(correct.sum()),n=len(ids),native_rescues=int((correct&~nc).sum()),native_breaks=int((~correct&nc).sum()))
                    assert sum(int(int(pred[i])==int(truth[i])) for i in ids)==count['correct'];events+=len(ids);accuracy[name][mode][split]=count
        row['accuracy']=accuracy
    audit=dict(status='passed',fixed_heads=head_count,independent_SVD_prediction_max_error=max_svd_error,mean_variance_identities=identities,scalar_accuracy_events=events,
               all_source_and_input_hashes=True,all_fits_U40_only=True,all_predictions_frozen_before_accuracy=True,query_labels_for_selection=False,CPU_seconds=time.monotonic()-start)
    write(run/'audit.json',audit)
    result=dict(status='completed_audited_pending_interpretation',config=cfg,episodes=rows,GPU_seconds=0,new_neural_training=0,new_teacher_forwards=0,new_readout_fits=head_count,
                CPU_run_analysis_seconds=time.monotonic()-start,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,confirmation=False,new_method_claim=False,goal_complete=False)
    assert result['peak_host_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'summary.json',result);m.update(status='completed_audited',summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),heads_sha256=sha(run/'heads.npz'),predictions_sha256=sha(run/'predictions.npz'),CPU_run_analysis_seconds=result['CPU_run_analysis_seconds'],new_E_classification_outcomes_opened=True)
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=m['status'],fits=head_count,teacher_function_competence={r['dataset']:r['teacher_function_probe_competent'] for r in rows},teacher_rule_competence={r['dataset']:r['teacher_class_assignment_probe_competent'] for r in rows},CPU_seconds=result['CPU_run_analysis_seconds'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:execute(a.run.resolve())
