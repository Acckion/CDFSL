"""Exact target-linear decomposition of cached support-only affine maps."""
from datetime import datetime,timezone
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from teacher_head_transport import ROOT,read,write,sha,data,center,assemble,normalize,counts

CONFIG=ROOT/'experiments/configs/teacher_class_code_decomposition.json'


def direction(lp):
    z=center(lp);length=np.linalg.norm(z,axis=1,keepdims=True)
    return np.divide(z,length,out=np.zeros_like(z),where=length>1e-12),int((length<=1e-12).sum())


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU budget')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    rep=ROOT/sys.argv[1];rr=read(rep/'result.json');rc=rr['config']
    assert rc==read(ROOT/cfg['replication_config']) and rr['audit']['status']=='passed'
    teacher=ROOT/rc['teacher_cache'];cliproot=ROOT/rc['CLIP_audit']
    tasks=read(rep/'tasks.json');ti={x['task_id']:x for x in read(teacher/'inputs.json')}
    cr={x['task_id']:x for x in map(__import__('json').loads,(cliproot/'full_conditions.jsonl').read_text().splitlines())}
    pins={}
    def pin(p,expected=None):
        p=Path(p);h=sha(p)
        if expected is not None:assert h==expected
        pins[str(p.relative_to(ROOT))]=h
    for p in [rep/'result.json',rep/'heads.npz',rep/'predictions.npz',rep/'tasks.json',rep/'registration.json',teacher/'inputs.json',cliproot/'full_conditions.jsonl']:pin(p)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');run=ROOT/'experiments/runs'/(stamp+'_teacher_class_code_decomposition');run.mkdir()
    sources=[CONFIG.relative_to(ROOT),Path('scripts/teacher_class_code_decomposition.py'),Path('scripts/teacher_head_transport.py'),Path('docs/EXPERIMENT_RULES.md')]
    for p in sources:
        dest=run/'source'/p;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dest)
    reg=dict(status='registered_before_component_predictions',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,replication_run=str(rep.relative_to(ROOT)),input_sha256=pins,source_sha256={str(p):sha(ROOT/p) for p in sources},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,formal_outcomes_opened=False,
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    write(run/'registration.json',reg)
    heads=data(rep/'heads.npz');prior=data(rep/'predictions.npz');arrays={};zeros={};algebra=[];identities=0
    for task in tasks:
        tid=task['task_id'];hp=teacher/ti[tid]['head_path'];pin(hp,ti[tid]['head_sha256']);pin(cr[tid]['output'],cr[tid]['output_sha256'])
        ht=data(hp);xq=normalize(ht['V'],'teacher_Qwen_V')
        aa=np.stack([center(4*ht['w'][f]/ht['scale'][f]) for f in range(5)])
        bb=np.stack([center(.8-4*ht['mu'][f]@ht['w'][f]/ht['scale'][f]) for f in range(5)])
        yt=np.stack([xq@aa[f]+bb[f] for f in range(5)],axis=1).reshape(100,25)
        codes=yt[:25].reshape(5,5,25).mean(1);ys_code=codes[np.arange(25)//5];ys_res=yt[:25]-ys_code
        assert abs(ys_res.reshape(5,5,25).mean(1)).max()<1e-12
        arrays[tid+'__class_codes']=codes
        with np.load(cr[tid]['output'],allow_pickle=False) as z:
            family_inputs={'frozen_CLIP_F':z['frozen_F'],'native_CLIP_F':z['adapted_F'],'native_centered_logits':z['native_logits'],'teacher_Qwen_V':ht['V']}
        gn=prior[tid+'__native']
        for family in cfg['families']:
            x=normalize(family_inputs[family],family);stem=tid+'__'+family
            am=stem+'__actual_teacher';hm=stem+'__hard_support_labels'
            mu,ym,w=[heads[am+'__'+k] for k in ['mu','ymean','weights']]
            hmu,hym,hw=[heads[hm+'__'+k] for k in ['mu','ymean','weights']]
            np.testing.assert_array_equal(mu,hmu)
            wa=hw[:,:5]/4@codes;ya=(hym[:5]/4+.2)@codes
            wr=w-wa;yr=ym-ya
            actual=(x-mu)@w+ym;code=(x-mu)@wa+ya;res=(x-mu)@wr+yr
            label_scores=((x-hmu)@hw+hym)[:,:5]/4+.2
            np.testing.assert_allclose(code,label_scores@codes,atol=1e-12,rtol=0)
            np.testing.assert_allclose(actual,code+res,atol=1e-12,rtol=0)
            np.testing.assert_allclose(ya,ys_code.mean(0),atol=1e-12,rtol=0)
            np.testing.assert_allclose(yr,ys_res.mean(0),atol=1e-12,rtol=0)
            xc=x[:25]-mu
            normal_code=float(abs(xc.T@(xc@wa-(ys_code-ya))).max())
            normal_res=float(abs(xc.T@(xc@wr-(ys_res-yr))).max())
            assert max(normal_code,normal_res)<1e-9
            for condition,z in [('actual_teacher',actual),('class_code_only',code),('within_class_residual_only',res)]:
                lp=assemble(z);d,zero=direction(lp);fused=.5*(gn+d)
                arrays[stem+'__'+condition+'__fused']=fused;arrays[stem+'__'+condition+'__standalone']=lp
                zeros[stem+'__'+condition]=zero
                if condition=='actual_teacher':
                    np.testing.assert_allclose(fused,prior[stem+'__actual_teacher__fused'],atol=1e-12,rtol=0)
                    np.testing.assert_array_equal(fused.argmax(1),prior[stem+'__actual_teacher__fused'].argmax(1));identities+=1
            algebra.append(dict(task_id=tid,family=family,logit_additive_max_error=float(abs(actual-code-res).max()),normal_code_max_error=normal_code,normal_residual_max_error=normal_res))
    np.savez_compressed(run/'predictions.npz',**arrays);write(run/'algebra.json',algebra)
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),predictions_sha256=sha(run/'predictions.npz'),algebra_sha256=sha(run/'algebra.json')))
    reg['input_sha256']=pins;reg['formal_outcomes_opened']=True;write(run/'registration.json',reg)
    rows=[];ids=np.arange(25,100);truth=(ids-25)//15
    for task in tasks:
        tid=task['task_id'];native=prior[tid+'__native'][ids].argmax(1)
        for family in cfg['families']:
            for condition in cfg['conditions']:
                stem=tid+'__'+family+'__'+condition
                rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],family=family,condition=condition,
                    fused=counts(arrays[stem+'__fused'][ids].argmax(1),truth,native),standalone=counts(arrays[stem+'__standalone'][ids].argmax(1),truth,native),zero_direction_all100=zeros[stem]))
    aggregate={};bykey={(r['dataset'],r['episode_id'],r['family'],r['condition']):r for r in rows}
    for group,episodes in [('primary60',list(range(5,20))),('all64',list(range(4,20)))]:
        aggregate[group]={}
        for family in cfg['families']:
            aggregate[group][family]={}
            for condition in cfg['conditions']:
                rs=[r for r in rows if r['family']==family and r['condition']==condition and r['episode_id'] in episodes]
                out={k:sum(r['fused'][k] for r in rs) for k in ['correct','n','rescues','breaks']};out['accuracy_percent']=out['correct']/out['n']*100
                out['by_dataset']={d:{k:sum(r['fused'][k] for r in rs if r['dataset']==d) for k in ['correct','n','rescues','breaks']} for d in rc['datasets']}
                aggregate[group][family][condition]=out
    effects={};rng=np.random.default_rng(cfg['seed']);idx=rng.integers(0,15,size=(8000,4,15))
    for family in cfg['families']:
        delta=np.array([[(bykey[d,e,family,'actual_teacher']['fused']['correct']-bykey[d,e,family,'class_code_only']['fused']['correct'])/75 for e in range(5,20)] for d in rc['datasets']])
        bs=np.take_along_axis(np.broadcast_to(delta,(8000,4,15)),idx,axis=2).mean((1,2))*100
        effects[family]=dict(mean_pp=float(delta.mean()*100),descriptive_CI95_pp=np.quantile(bs,[.025,.975]).tolist(),by_dataset_pp={d:float(delta[j].mean()*100) for j,d in enumerate(rc['datasets'])})
    assert identities==256
    result=dict(status='completed_audited_pending_interpretation',date=cfg['date'],run=str(run.relative_to(ROOT)),config=cfg,replication_run=str(rep.relative_to(ROOT)),aggregates=aggregate,actual_minus_class_code=effects,episodes=rows,
        audit=dict(status='passed',actual_map_replay_identities=identities,coefficient_and_target_normal_equations=512,max_logit_additive_error=max(a['logit_additive_max_error'] for a in algebra),
                   zero_direction_all100_total=sum(zeros.values()),all_predictions_before_new_accuracy=True),
        resources=dict(CPU_seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=0,new_neural_training=0,new_model_forwards=0),
        confirmation=False,new_method_claim=False,goal_complete=False)
    assert result['resources']['peak_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'result.json',result)
    compact={f:{c:r['accuracy_percent'] for c,r in cc.items()} for f,cc in aggregate['primary60'].items()}
    print(__import__('json').dumps(dict(run=result['run'],primary60_percent=compact,effects=effects,audit=result['audit'],resources=result['resources'])),flush=True)


if __name__=='__main__':main()
