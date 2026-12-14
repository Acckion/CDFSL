"""Fixed support-only content/control replication on64 archived development tasks."""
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
from teacher_head_transport import ROOT,read,write,sha,data,center,assemble,unit_log,normalize,fit,counts
from teacher_head_transport_controls import control_targets

CONFIG=ROOT/'experiments/configs/teacher_head_transport_replication.json'


def historical_ridge(x):
    s=x[:25];mu=s.mean(0);radius=np.sqrt(np.mean(np.sum((s-mu)**2,1)))
    assert radius>1e-12
    phi=(x-mu)/radius;y=np.eye(5)[np.arange(25)//5]-.2
    coef=np.linalg.solve(phi[:25]@phi[:25].T+.8*np.eye(25),y)
    return phi@phi[:25].T@coef+.2


def bootstrap(diff,seed):
    assert diff.shape==(4,15)
    rng=np.random.default_rng(seed);idx=rng.integers(0,15,size=(8000,4,15))
    samples=np.mean(np.take_along_axis(np.broadcast_to(diff,(8000,4,15)),idx,axis=2),axis=(1,2))*100
    tail=.05/3/2
    return dict(mean_pp=float(diff.mean()*100),family_adjusted_CI98_333_pp=np.quantile(samples,[tail,1-tail]).tolist(),
        descriptive_CI95_pp=np.quantile(samples,[.025,.975]).tolist(),reference1pp_below_upper=bool(np.quantile(samples,1-tail)>=1.))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU budget')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    teacher=ROOT/cfg['teacher_cache'];auditroot=ROOT/cfg['CLIP_audit']
    assert read(auditroot/'metadata.json')['status']=='completed_aggregation' and read(auditroot/'audit.json')['status']=='passed'
    tt=read(teacher/'tasks.json');ct={t['task_id']:t for t in read(auditroot/'tasks.json')}
    tins={i['task_id']:i for i in read(teacher/'inputs.json')}
    cr={r['task_id']:r for r in map(json.loads,(auditroot/'full_conditions.jsonl').read_text().splitlines())}
    tasks=[t for t in tt if t['episode_id'] in cfg['episode_ids']]
    assert len(tasks)==64 and set(t['dataset'] for t in tasks)==set(cfg['datasets'])
    pilot=data(ROOT/cfg['pilot']/'predictions.npz');controls=data(ROOT/cfg['pilot_controls']/'predictions.npz')
    pins={}
    def pin(p,expected=None):
        p=Path(p);h=sha(p)
        if expected is not None:assert h==expected,str(p)
        pins[str(p.relative_to(ROOT))]=h
    for folder,files in [(teacher,['metadata.json','tasks.json','inputs.json']),(auditroot,['metadata.json','audit.json','tasks.json','full_conditions.jsonl']),
                         (ROOT/cfg['pilot'],['result.json','predictions.npz']),(ROOT/cfg['pilot_controls'],['result.json','predictions.npz'])]:
        for f in files:pin(folder/f)
    for task in tasks:
        tid=task['task_id'];h=tins[tid]
        assert task['image_keys']==ct[tid]['image_keys'] and task['class_names']==ct[tid]['class_names']
        assert task['assignments']==ct[tid]['assignments']
        assert Path(cr[tid]['output'])==Path(h['native'])
        pin(cr[tid]['output'],cr[tid]['output_sha256']);pin(teacher/h['head_path'],h['head_sha256'])
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');run=ROOT/'experiments/runs'/(stamp+'_teacher_head_transport_replication');run.mkdir()
    sources=[CONFIG.relative_to(ROOT),Path('scripts/teacher_head_transport_replication.py'),Path('scripts/teacher_head_transport.py'),Path('scripts/teacher_head_transport_controls.py'),Path('docs/EXPERIMENT_RULES.md')]
    for f in sources:
        dest=run/'source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dest)
    reg=dict(status='registered_before_replication_fits',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,input_sha256=pins,source_sha256={str(f):sha(ROOT/f) for f in sources},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,formal_outcomes_opened=False,
        inherited_baseline_provenance={k:read(auditroot/'metadata.json').get(k) for k in ['config','sources','baseline_options','imported_source_sha256','execution_history']},
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    write(run/'registration.json',reg);write(run/'tasks.json',tasks)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    arrays={};heads={};details=[];replays=0;fits=0;ridge_fits=0;positive=0;qr=0
    for task in tasks:
        tid=task['task_id'];head=data(teacher/tins[tid]['head_path'])
        x=normalize(head['V'],'teacher_Qwen_V')
        aa=np.stack([center(4*head['w'][f]/head['scale'][f]) for f in range(5)])
        bb=np.stack([center(.8-4*head['mu'][f]@head['w'][f]/head['scale'][f]) for f in range(5)])
        actual=np.stack([x@aa[f]+bb[f] for f in range(5)],axis=1).reshape(100,25);actual_lp=assemble(actual)
        with np.load(cr[tid]['output'],allow_pickle=False) as z:
            family_inputs={'frozen_CLIP_F':z['frozen_F'],'native_CLIP_F':z['adapted_F'],'native_centered_logits':z['native_logits'],'teacher_Qwen_V':head['V']}
        native_logit=np.asarray(family_inputs['native_centered_logits'],dtype=float);gn=unit_log(native_logit);tf=.5*(gn+unit_log(actual_lp))
        arrays[tid+'__native']=gn;arrays[tid+'__teacher']=tf
        targets={'actual_teacher':actual[:25],**control_targets(actual[:25],np.arange(25)//5)}
        cycled=actual[:25].reshape(5,5,25)[:,np.roll(np.arange(5),1),:].reshape(25,25)
        for c in range(5):
            np.testing.assert_array_equal(np.sort(cycled[c*5:c*5+5],axis=0),np.sort(actual[c*5:c*5+5],axis=0))
        targets['within_class_target_cycle']=cycled
        for family in cfg['feature_families']:
            xf=normalize(family_inputs[family],family)
            for condition in cfg['conditions']:
                yy=np.zeros((100,25));yy[:25]=targets[condition]
                h,z,ch=fit(xf,yy,list(range(25)));fits+=1
                if ch['QR_prediction_max_error'] is not None:qr+=1
                lp=assemble(z);fused=.5*(gn+unit_log(lp));stem=tid+'__'+family+'__'+condition
                arrays[stem+'__fused']=fused;arrays[stem+'__standalone']=lp
                for k,v in h.items():heads[stem+'__'+k]=v
                if family=='teacher_Qwen_V' and condition=='actual_teacher':
                    err=float(abs(np.exp(lp)-np.exp(actual_lp)).max());assert err<1e-10
                    np.testing.assert_array_equal(fused.argmax(1),tf.argmax(1));positive+=1
                    ch['all100_teacher_probability_max_error']=err
                if task['episode_id']==4 and condition!='within_class_target_cycle':
                    old=pilot[tid+'__'+family+'__S25__fused'] if condition=='actual_teacher' else controls[tid+'__'+family+'__'+condition+'__fused']
                    np.testing.assert_allclose(fused,old,atol=1e-12,rtol=0);np.testing.assert_array_equal(fused.argmax(1),old.argmax(1));replays+=1
                details.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],family=family,condition=condition,fit=ch))
            if family in ['frozen_CLIP_F','native_CLIP_F']:
                r=historical_ridge(xf);arrays[tid+'__'+family+'__historical_ridge__standalone']=r
                arrays[tid+'__'+family+'__historical_ridge__fused']=.5*(gn+unit_log(r));ridge_fits+=1
    assert fits==1280 and ridge_fits==128 and positive==64 and replays==64
    np.savez_compressed(run/'predictions.npz',**arrays);np.savez_compressed(run/'heads.npz',**heads)
    write(run/'fit_details.json',details)
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),predictions_sha256=sha(run/'predictions.npz'),heads_sha256=sha(run/'heads.npz'),fit_details_sha256=sha(run/'fit_details.json')))
    reg['formal_outcomes_opened']=True;write(run/'registration.json',reg)
    rows=[];ids=np.arange(25,100);truth=(ids-25)//15
    for task in tasks:
        tid=task['task_id'];native=arrays[tid+'__native'][ids].argmax(1)
        for family in cfg['feature_families']:
            conditions=cfg['conditions']+(['historical_ridge'] if family in ['frozen_CLIP_F','native_CLIP_F'] else [])
            for condition in conditions:
                stem=tid+'__'+family+'__'+condition
                rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],family=family,condition=condition,
                    native=counts(native,truth,native),fused=counts(arrays[stem+'__fused'][ids].argmax(1),truth,native),
                    standalone=counts(arrays[stem+'__standalone'][ids].argmax(1),truth,native)))
    aggregate={};contrasts={}
    for label,episodes in [('primary60',list(range(5,20))),('all64',cfg['episode_ids'])]:
        aggregate[label]={}
        for family in cfg['feature_families']:
            aggregate[label][family]={}
            conditions=cfg['conditions']+(['historical_ridge'] if family in ['frozen_CLIP_F','native_CLIP_F'] else [])
            for condition in conditions:
                rr=[r for r in rows if r['episode_id'] in episodes and r['family']==family and r['condition']==condition]
                total={k:sum(r['fused'][k] for r in rr) for k in ['correct','n','rescues','breaks']}
                total.update(accuracy_percent=100*total['correct']/total['n'],standalone_correct=sum(r['standalone']['correct'] for r in rr),native_correct=sum(r['native']['correct'] for r in rr))
                total['by_dataset']={d:{k:sum(r['fused'][k] for r in rr if r['dataset']==d) for k in ['correct','n','rescues','breaks']} for d in cfg['datasets']}
                aggregate[label][family][condition]=total
    lookup={(r['dataset'],r['episode_id'],r['family'],r['condition']):r for r in rows}
    primary_controls=['hard_support_labels','GT_confidence_deranged_wrong','within_class_target_cycle']
    for condition in primary_controls:
        delta=np.array([[ (lookup[d,e,'native_CLIP_F','actual_teacher']['fused']['correct']-lookup[d,e,'native_CLIP_F',condition]['fused']['correct'])/75 for e in range(5,20)] for d in cfg['datasets']])
        contrasts[condition]=bootstrap(delta,cfg['seed'])
        contrasts[condition]['by_dataset_pp']={d:float(delta[j].mean()*100) for j,d in enumerate(cfg['datasets'])}
    result=dict(status='completed_audited_pending_interpretation',date=cfg['date'],run=str(run.relative_to(ROOT)),config=cfg,aggregates=aggregate,primary_contrasts=contrasts,episodes=rows,
        audit=dict(status='passed',exact_teacher_all100_controls=positive,pilot_all100_replays=replays,independent_QR_fits=qr,within_class_multisets_preserved=True,all_fits_before_outcomes=True,no_query_or_U_fitting=True),
        resources=dict(CPU_seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_affine_fits=fits,historical_ridge_fits=ridge_fits,new_neural_training=0,new_model_forwards=0),
        confirmation=False,new_method_claim=False,goal_complete=False)
    assert result['resources']['peak_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'result.json',result)
    compact={f:{c:r['accuracy_percent'] for c,r in cc.items()} for f,cc in aggregate['primary60'].items()}
    print(json.dumps(dict(run=result['run'],primary60_percent=compact,contrasts=contrasts,audit=result['audit'],resources=result['resources'])),flush=True)


if __name__=='__main__':main()
