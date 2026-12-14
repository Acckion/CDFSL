"""Decision-invariant label-code control and independent scalar audit."""
import argparse
from datetime import datetime, timezone
import itertools
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer

CONFIG=ROOT/'experiments/configs/kd_label_code_control.json'
PERMS=np.array(list(itertools.permutations(range(4))))


def template(prob):
    assert prob.shape==(25,5) and np.isfinite(prob).all() and (prob>0).all()
    z=np.log(prob);z-=z.mean(1,keepdims=True)
    return z.reshape(5,5,5).mean(1)


def recode(logits, reference):
    z=np.array(logits,dtype=float,copy=True);result=z.copy();all_codes=np.repeat(z[None],24,axis=0)
    pred=z.argmax(1);ties=0
    for i,c in enumerate(pred):
        other=np.array([j for j in range(5) if j!=c])
        if np.max(z[i,other])==z[i,c]:
            ties+=1;continue
        order=np.argsort(reference[c,other],kind='stable')
        result[i,other[order]]=np.sort(z[i,other],kind='stable')
        all_codes[:,i,other]=z[i,other][PERMS]
    np.testing.assert_array_equal(np.sort(result,axis=1),np.sort(z,axis=1))
    np.testing.assert_array_equal(result.argmax(1),pred)
    np.testing.assert_array_equal(np.sort(all_codes,axis=-1),np.broadcast_to(np.sort(z,axis=-1),all_codes.shape))
    np.testing.assert_array_equal(all_codes.argmax(-1),np.broadcast_to(pred,all_codes.shape[:-1]))
    return result,all_codes,ties


def alignment(z,t,y):
    keep=np.arange(5)[None,:]!=y[:,None]
    a=np.asarray(z,float)[keep].reshape(-1,4);b=np.asarray(t,float)[keep].reshape(-1,4)
    a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    den=np.sqrt(np.sum(a*a,1)*np.sum(b*b,1));valid=den>1e-12
    result=np.zeros(len(y));result[valid]=np.sum(a[valid]*b[valid],1)/den[valid]
    return result,valid


def evaluate(raw,ref,y):
    code,uniform,ties=recode(raw['joint'],ref)
    conditions={'native':raw['joint'],'label_code':code,**{k:raw[k] for k in ['NORM_full','NORM_flat','NORM_permuted','CLIP_KD','RAW_full','RAW_flat']}}
    vectors={};validity={};correct={}
    for name,z in conditions.items():
        vectors[name],validity[name]=alignment(z,raw['teacher'],y)
        correct[name]=int(np.sum(z.argmax(1)==y))
    ul=[];uv=[]
    for z in uniform:
        values,valid=alignment(z,raw['teacher'],y);ul.append(values);uv.append(valid)
    vectors['uniform24_expected_metric']=np.mean(ul,axis=0)
    valid_counts={k:int(v.sum()) for k,v in validity.items()}
    valid_counts['uniform24_expected_metric']=int(np.sum(uv))
    common=validity['native']&validity['label_code']
    assert np.array_equal(validity['native'],validity['label_code'])
    metrics={k:float(v.mean()) for k,v in vectors.items()}
    common_metrics={k:float(vectors[k][common].mean()) if common.any() else None for k in ['native','label_code']}
    return dict(alignment=metrics,valid_evaluations=valid_counts,correct=correct,top_ties=ties,
                common_valid_count=int(common.sum()),common_valid_alignment=common_metrics),code,vectors


def summarize(rows,cfg):
    draw=np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(8000,4,18))
    arrays={c:np.array([[r['metrics']['alignment'][c] for r in rows if r['dataset']==d] for d in cfg['datasets']]) for c in cfg['conditions']}
    def stat(v,level):
        boot=np.stack([v[j][draw[:,j]].mean(1) for j in range(4)]).mean(0);tail=(1-level)/2
        return dict(mean=float(v.mean()),interval_level=level,CI=np.quantile(boot,[tail,1-tail]).tolist(),
                    by_dataset={d:float(v[j].mean()) for j,d in enumerate(cfg['datasets'])})
    primary={a+'__minus__'+b:stat(arrays[a]-arrays[b],.975) for a,b in cfg['statistics']['primary']}
    secondary={a+'__minus__label_code':stat(arrays[a]-arrays['label_code'],.95) for a in ['NORM_full','RAW_full','NORM_flat','RAW_flat']}
    return dict(alignment={c:stat(v,.95) for c,v in arrays.items()},primary=primary,secondary=secondary)


def smoke():
    y=np.repeat(np.arange(5),24);z=np.empty((120,5));ref=np.empty((5,5))
    for c in range(5):
        other=[j for j in range(5) if j!=c];ref[c]=10;ref[c,other]=[-2,-1,0,1]
        for j,p in enumerate(PERMS):z[24*c+j]=ref[c];z[24*c+j,other]=np.array([-2,-1,0,1])[p]
    teacher=ref[y];code,uniform,ties=recode(z,ref)
    before,_=alignment(z,teacher,y);after,_=alignment(code,teacher,y)
    assert abs(before.mean())<1e-14 and abs(after.mean()-1)<1e-14
    assert np.all(code.argmax(1)==z.argmax(1)) and ties==0
    difficult=z.copy();difficult[0]=np.ones(5);difficult[1]=[0,3,3,1,2]
    cc,uu,tt=recode(difficult,ref);assert tt==2
    np.testing.assert_array_equal(cc.argmax(1),difficult.argmax(1))
    yy=np.roll(y,24)
    np.testing.assert_array_equal(cc.argmax(1)==yy,difficult.argmax(1)==yy)
    return dict(status='passed',synthetic_cosine_before=float(before.mean()),synthetic_cosine_after=float(after.mean()),
                unchanged_predictions_and_sorted_values=True,wrong_prediction_and_top_tie_cases=True,
                exact24permutation_control=True)


def analyze():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_analysis_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    sm=smoke();source=ROOT/cfg['source_run'];target=ROOT/cfg['target_run']
    pm,tm=read(source/'metadata.json'),read(target/'metadata.json')
    for p,m in [(source,pm),(target,tm)]:
        assert m['status']=='completed_audited' and read(p/'audit.json')['status']=='passed'
        assert sha(p/'audit.json')==m['audit_sha256']
    assert sha(target/'teacher_targets.npz')==tm['artifact_hashes']['teacher_targets.npz']
    tasks=read(source/'tasks.json');inputs={r['task_id']:r for r in read(source/'outputs.json')}
    assert len(tasks)==72 and all(sum(t['dataset']==d for t in tasks)==18 for d in cfg['datasets'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_kd_label_code_control');run.mkdir();(run/'outputs').mkdir()
    paths=['scripts/kd_label_code_control.py','scripts/run_kd_readout_replication.py',str(CONFIG.relative_to(ROOT)),
           'docs/literature/kd_label_code_control_20261020.json','docs/EXPERIMENT_RULES.md']
    for p in paths:
        dst=run/'source'/p;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dst)
    write(run/'tasks.json',tasks);write(run/'smoke.json',sm)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                     ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    parents=[source/p for p in ['metadata.json','audit.json','summary.json','tasks.json','outputs.json']]+[target/p for p in ['metadata.json','audit.json','teacher_targets.npz']]
    m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           python=sys.version,numpy=np.__version__,command=[sys.executable,*sys.argv],environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
           original_provenance=pm['original_provenance'],teacher_model_revision=pm['teacher_model_revision'],
           GPU_seconds=0,new_training=0,encoder_forwards=0,raw_image_reads=0,query_labels_used_for_recoding=False)
    write(run/'metadata.json',m);print(dict(run=str(run.relative_to(ROOT)),status='registered'),flush=True)
    rows=[];outputs=[];truth=np.arange(75)//15
    with np.load(target/'teacher_targets.npz') as q:
        for task in tasks:
            tid=task['task_id'];entry=inputs[tid];path=source/entry['path'];assert sha(path)==entry['sha256'];parents.append(path)
            with np.load(path) as cache:raw={k:cache[k].astype(float) for k in cache.files if k!='bins'}
            ref=template(q[tid+'__Qwen']);metrics,code,vectors=evaluate(raw,ref,truth)
            rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],metrics=metrics))
            out=run/'outputs'/(tid+'.npz');np.savez_compressed(out,template=ref,label_code=code,**{'alignment__'+k:v for k,v in vectors.items()})
            outputs.append(dict(task_id=tid,path=str(out.relative_to(run)),sha256=sha(out)))
    summary=summarize(rows,cfg)
    assert abs(summary['alignment']['native']['mean']-.43802777834171125)<2e-6
    assert abs(summary['alignment']['NORM_full']['mean']-.5578395333821495)<2e-6
    write(run/'episodes.json',rows);write(run/'outputs.json',outputs)
    summary.update(status='completed_pending_audit',run=str(run.relative_to(ROOT)),config=cfg,
                   per_episode_results='episodes.json',total_top_ties=sum(r['metrics']['top_ties'] for r in rows),
                   label_code_prediction_changes=0,sorted_score_changes=0,
                   scope='Decision-invariant support-derived recoding tests an acquisition proxy,not realKDcausality or newclassificationutility. Reuseddevelopmenttasks.')
    write(run/'summary.json',summary)
    m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-start,parent_hashes={str(p):sha(p) for p in parents},
             artifact_hashes={p:sha(run/p) for p in ['tasks.json','smoke.json','episodes.json','outputs.json','summary.json']})
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(run=str(run.relative_to(ROOT)),status=m['status'],CPU_analysis_seconds=m['CPU_analysis_seconds']),flush=True)


def scalar_cosine(z,t,y):
    aa=[float(z[j]) for j in range(5) if j!=y];bb=[float(t[j]) for j in range(5) if j!=y]
    ma=sum(aa)/4;mb=sum(bb)/4;aa=[v-ma for v in aa];bb=[v-mb for v in bb]
    denominator=math.sqrt(sum(v*v for v in aa)*sum(v*v for v in bb))
    return (sum(a*b for a,b in zip(aa,bb))/denominator,True) if denominator>1e-12 else (0.,False)


def audit(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];timer(cfg['budget']['CPU_audit_seconds'])
    assert m['status']=='completed_pending_audit' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    source=ROOT/cfg['source_run'];target=ROOT/cfg['target_run'];inputs={r['task_id']:r for r in read(source/'outputs.json')}
    tasks=read(run/'tasks.json');rows=read(run/'episodes.json');outputs={r['task_id']:r for r in read(run/'outputs.json')}
    recalculated=[];maximum=0.;tie_count=0;valid_totals={c:0 for c in cfg['conditions']}
    with np.load(target/'teacher_targets.npz') as target_archive:
        for task,row in zip(tasks,rows):
            tid=task['task_id'];entry=inputs[tid]
            with np.load(source/entry['path']) as p:raw={k:p[k] for k in p.files if k!='bins'}
            qs=target_archive[tid+'__Qwen'];ref=np.zeros((5,5))
            for c in range(5):
                for j in range(5):
                    ref[c,j]=sum(math.log(float(qs[i,j]))-sum(math.log(float(v)) for v in qs[i])/5 for i in range(5*c,5*c+5))/5
            output=outputs[tid];assert sha(run/output['path'])==output['sha256']
            with np.load(run/output['path']) as out:
                np.testing.assert_allclose(out['template'],ref,atol=1e-12,rtol=0)
                result={c:[] for c in cfg['conditions']};valids={c:0 for c in cfg['conditions']};correct={c:0 for c in row['metrics']['correct']};ties=0
                common=[[],[]]
                for i in range(75):
                    y=i//15;z=np.asarray(raw['joint'][i],float);teacher=raw['teacher'][i];c=int(np.argmax(z));other=[j for j in range(5) if j!=c]
                    ranks=sorted(other,key=lambda j:(ref[c,j],j));values=sorted(z[j] for j in other);code=z.copy()
                    tied=sum(float(v)==float(z[c]) for v in z)>1
                    if tied:ties+=1
                    else:
                        for slot,value in zip(ranks,values):code[slot]=value
                    assert np.argmax(code)==c and sorted(code)==sorted(z)
                    maximum=max(maximum,float(np.max(abs(code-out['label_code'][i]))))
                    assert np.array_equal(code,out['label_code'][i])
                    for name in cfg['conditions']:
                        if name=='uniform24_expected_metric':
                            cv=[]
                            for permutation in itertools.permutations(other):
                                v=z.copy()
                                if not tied:
                                    for destination,origin in zip(other,permutation):v[destination]=z[origin]
                                assert int(np.argmax(v))==c and sorted(v)==sorted(z)
                                value,valid=scalar_cosine(v,teacher,y);cv.append(value);valids[name]+=int(valid)
                            val=sum(cv)/24;result[name].append(val)
                        else:
                            v=z if name=='native' else code if name=='label_code' else raw[name][i]
                            val,valid=scalar_cosine(v,teacher,y);result[name].append(val);valids[name]+=int(valid);correct[name]+=int(np.argmax(v)==y)
                            if name in ['native','label_code'] and valid:common[['native','label_code'].index(name)].append(val)
                    for name in cfg['conditions']:np.testing.assert_allclose(result[name][-1],out['alignment__'+name][i],atol=1e-12,rtol=0)
                for name in cfg['conditions']:
                    np.testing.assert_allclose(np.mean(result[name]),row['metrics']['alignment'][name],atol=1e-12,rtol=0)
                    assert valids[name]==row['metrics']['valid_evaluations'][name];valid_totals[name]+=valids[name]
                assert correct==row['metrics']['correct'] and ties==row['metrics']['top_ties'];tie_count+=ties
                assert len(common[0])==len(common[1])==row['metrics']['common_valid_count']
                for j,name in enumerate(['native','label_code']):
                    if common[j]:np.testing.assert_allclose(np.mean(common[j]),row['metrics']['common_valid_alignment'][name],atol=1e-12,rtol=0)
                    else:assert row['metrics']['common_valid_alignment'][name] is None
                recalculated.append(dict(dataset=task['dataset'],alignment={c:float(np.mean(v)) for c,v in result.items()}))
    s=read(run/'summary.json');draw=np.random.default_rng(84094).integers(18,size=(8000,4,18))
    arrays={c:np.array([[r['alignment'][c] for r in recalculated if r['dataset']==d] for d in cfg['datasets']]) for c in cfg['conditions']}
    def check_stat(v,ref):
        simulated=np.zeros(8000)
        for j in range(4):simulated+=v[j][draw[:,j]].sum(1)/72
        tail=(1-ref['interval_level'])/2
        np.testing.assert_allclose(ref['mean'],np.mean(v),atol=1e-12,rtol=0)
        np.testing.assert_allclose(ref['CI'],np.quantile(simulated,[tail,1-tail]),atol=1e-12,rtol=0)
        for j,d in enumerate(cfg['datasets']):np.testing.assert_allclose(ref['by_dataset'][d],np.mean(v[j]),atol=1e-12,rtol=0)
    for c,v in arrays.items():check_stat(v,s['alignment'][c])
    for a,b in cfg['statistics']['primary']:check_stat(arrays[a]-arrays[b],s['primary'][a+'__minus__'+b])
    for a in ['NORM_full','RAW_full','NORM_flat','RAW_flat']:check_stat(arrays[a]-arrays['label_code'],s['secondary'][a+'__minus__label_code'])
    assert tie_count==s['total_top_ties']
    seconds=time.monotonic()-start;total=seconds+m['CPU_analysis_seconds'];assert total<cfg['budget']['CPU_total_seconds']
    result=dict(status='passed',tasks=72,query_assignments=5400,exact_recode_prediction_changes=0,exact_sorted_score_changes=0,
                per_image_permutations_replayed=129600,max_code_score_error=maximum,valid_evaluations=valid_totals,
                metrics_and_bootstrap_replayed=True,total_top_ties=tie_count,CPU_audit_seconds=seconds,CPU_total_seconds=total,
                GPU_seconds=0,new_training=0,query_labels_used_for_recoding=False,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'audit.json',result);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m)
    s.update(status='completed_audited',audit=result);write(run/'summary.json',s);signal.setitimer(signal.ITIMER_REAL,0);print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.audit:audit(ROOT/args.audit)
    elif args.smoke:print(smoke())
    else:analyze()
