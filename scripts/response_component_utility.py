"""Frozen-scale accounting of the original teacher's complementary score utility."""
import argparse
from datetime import datetime, timezone
import hashlib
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

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/response_component_utility.json'
def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bound(seconds): signal.setitimer(signal.ITIMER_REAL, seconds)
def center(z): return z-z.mean(-1, keepdims=True)
def norm(z):
    c=center(z); d=np.linalg.norm(c,axis=-1,keepdims=True)
    assert np.all(d>1e-12)
    return c/d

def scores(native, original, high, low):
    n=norm(native)[None]; d=np.linalg.norm(center(original),axis=-1,keepdims=True)
    assert np.all(d>1e-12)
    retained=center((high+low)/2)/d
    change=center(original-(high+low)/2)/d
    full=.5*(n+norm(original))
    recombined=.5*(n+retained+change)
    np.testing.assert_allclose(full,recombined,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(full.argmax(-1),recombined.argmax(-1))
    return dict(native=np.broadcast_to(.5*n,full.shape).copy(),full=full,
                retained=.5*(n+retained),change=.5*(n+change)), float(np.max(np.abs(full-recombined)))

def prepare():
    start=time.monotonic(); cfg=read(CONFIG); bound(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    p=ROOT/cfg['source_run'];pm=read(p/'metadata.json')
    assert pm['status']=='completed_audited' and read(p/'audit.json')['status']=='passed'
    coverage=ROOT/cfg['same_student_cohort_run']; cm=read(coverage/'metadata.json')
    assert read(coverage/'audit.json')['status']=='passed'
    tasks=read(p/'tasks.json');ins=read(p/'inputs.json');assert len(tasks)==len(ins)==64
    parents=[p/n for n in ['metadata.json','audit.json','inputs.json','tasks.json','summary.json']]
    parents += [coverage/n for n in ['metadata.json','audit.json','summary.json','splits.json']]
    for row in ins:
        for key in ['native','members']:
            f=Path(row[key]); assert sha(f)==row[key+'_sha256'];parents.append(f)
    rng=np.random.default_rng(84570);n=rng.normal(size=(6,5));t=rng.normal(size=(5,6,5));a=rng.normal(size=t.shape);b=rng.normal(size=t.shape)
    s,err=scores(n,t,a,b)
    swapped,_=scores(n,t,b,a)
    for k in s:np.testing.assert_allclose(s[k],swapped[k],atol=1e-14,rtol=0)
    zero,_=scores(n,t,t,t);np.testing.assert_array_equal(zero['change'].argmax(-1),zero['native'].argmax(-1))
    np.testing.assert_allclose(zero['retained'],zero['full'],atol=1e-14,rtol=0)
    with np.load(ins[0]['native']) as z: assert z['native_logits'].shape==(100,5)
    with np.load(ins[0]['members']) as z:
        assert all(z[k].shape==(5,75,5) and np.isfinite(z[k]).all() for k in ['original','fixed_high','fixed_low'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_component_utility');run.mkdir();(run/'outputs').mkdir()
    sources=['scripts/response_component_utility.py','scripts/audit_response_component_utility.py',str(CONFIG.relative_to(ROOT)),
             'docs/literature/response_component_utility_20261021.json','docs/EXPERIMENT_RULES.md','AGENTS.md']
    for f in sources:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    write(run/'tasks.json',tasks);write(run/'inputs.json',ins);shutil.copy2(coverage/'splits.json',run/'splits.json')
    for cmd,name in [(['git','status','--short'],'git-status.txt'),(['git','diff','--binary'],'git.diff')]:
        (run/name).write_text(subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,check=True).stdout)
    m=dict(status='registered_before_component_outcomes',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
           source_hashes={f:sha(ROOT/f) for f in sources},parent_hashes={str(f):sha(f) for f in parents},
           artifacts={f:sha(run/f) for f in ['tasks.json','inputs.json','splits.json','git-status.txt','git.diff']},
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,
           prepare_command=[sys.executable,*sys.argv],GPU_seconds=0,new_fits=0,
           smoke={'swapping_high_low_unchanged':True,'zero_change_reduces_to_native':True,'recombination_max_error':err,'real_shapes_finite':True},
           data_provenance='All parent data/weights/preprocessing/manifests/environment hashes preserved through explicit parent metadata hashes. No new images or model execution.')
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run.relative_to(ROOT),flush=True)

def check(run,m):
    for f,h in m['source_hashes'].items():assert sha(ROOT/f)==sha(run/'source'/f)==h,f
    for f,h in m['parent_hashes'].items():assert sha(f)==h,f
    for f,h in m['artifacts'].items():assert sha(run/f)==h,f

def statistics(episodes,cfg,primary):
    ds=cfg['datasets']; counts=[sum(e['dataset']==d for e in episodes) for d in ds]
    assert len(set(counts))==1;size=counts[0]
    draw=np.random.default_rng(cfg['statistics']['seed']).integers(size,size=(cfg['statistics']['bootstrap_samples'],4,size))
    def report(values,level):
        v=np.array([[values[e['task_id']] for e in episodes if e['dataset']==d] for d in ds]);assert v.shape==(4,size)
        boot=np.stack([v[j][draw[:,j]].mean(1) for j in range(4)]).mean(0);tail=(1-level)/2
        return dict(mean_pp=float(v.mean()),interval_level=level,interval_pp=np.quantile(boot,[tail,1-tail]).tolist(),by_dataset_pp={d:float(v[i].mean()) for i,d in enumerate(ds)})
    accuracy={k:report({e['task_id']:e['accuracy_pp'][k] for e in episodes},.95) for k in ['native','full','retained','change']}
    contrasts={}
    for k in cfg['primary_contrasts']+cfg['secondary_contrasts']:
        level=cfg['statistics']['primary_interval'] if primary and k in cfg['primary_contrasts'] else .95
        contrasts[k]=report({e['task_id']:e['contrasts_pp'][k] for e in episodes},level)
    return dict(task_count=len(episodes),episodes_per_domain=size,accuracy=accuracy,contrasts=contrasts)

def analyze(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];bound(cfg['budget']['CPU_analysis_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and m['status']=='registered_before_component_outcomes';check(run,m)
    inputs={i['task_id']:i for i in read(run/'inputs.json')};splits=read(run/'splits.json');all_rows=[];small=[];out=[];maxerr=0
    old=read(ROOT/cfg['source_run']/'summary.json');student=read(ROOT/cfg['same_student_cohort_run']/'summary.json')
    old_ep={e['task_id']:e for e in old['episodes']};student_ep={e['task_id']:e for e in student['episodes']}
    truth=np.arange(75)//15
    for t in read(run/'tasks.json'):
        tid=t['task_id']; row=inputs[tid]
        with np.load(row['native']) as z:n=z['native_logits'][25:].astype(float)
        with np.load(row['members']) as z:original,high,low=[z[k].astype(float) for k in ['original','fixed_high','fixed_low']]
        s,err=scores(n,original,high,low);maxerr=max(maxerr,err)
        def summarize(ids):
            correct={k:v[:,ids].argmax(-1)==truth[ids] for k,v in s.items()}
            acc={k:float(v.mean()*100) for k,v in correct.items()};a=acc
            contrasts=dict(full_minus_retained=a['full']-a['retained'],change_minus_native=a['change']-a['native'],
                           full_minus_native=a['full']-a['native'],retained_minus_native=a['retained']-a['native'],full_minus_change=a['full']-a['change'])
            contrasts['interaction']=contrasts['full_minus_retained']-contrasts['change_minus_native']
            contrasts['shapley_change']=.5*(contrasts['full_minus_retained']+contrasts['change_minus_native'])
            contrasts['shapley_retained']=contrasts['full_minus_native']-contrasts['shapley_change']
            counts={k:dict(correct_fold_events=int(v.sum()),breaks_fold_events=int((correct['native']&~v).sum()),rescues_fold_events=int((~correct['native']&v).sum())) for k,v in correct.items()}
            return dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],accuracy_pp=acc,contrasts_pp=contrasts,counts=counts,query_count=len(ids),teacher_functions=5)
        a=summarize(np.arange(75));all_rows.append(a)
        for k,prior in [('native','native'),('full','original')]:assert abs(a['accuracy_pp'][k]-old_ep[tid]['metrics'][prior]['accuracy_pp'])<1e-12
        if tid in splits:
            e=np.array(splits[tid]['E'])-25;item=summarize(e);small.append(item)
            assert abs(item['accuracy_pp']['native']-student_ep[tid]['metrics']['native']['E_accuracy_pp'])<1e-12
            assert abs(item['accuracy_pp']['full']-student_ep[tid]['teacher_native_expected_accuracy_pp'])<1e-12
        dst=run/'outputs'/(tid+'.npz');np.savez_compressed(dst,**s)
        out.append(dict(task_id=tid,path=str(dst.relative_to(run)),sha256=sha(dst)))
    assert len(all_rows)==64 and len(small)==16
    result=dict(status='completed_pending_audit',primary64=statistics(all_rows,cfg,True),same_student_E35=statistics(small,cfg,False),
                episodes=all_rows,same_student_episodes=small,max_recombination_error=maxerr,
                historical_full_native_reproduced_per_episode=True,same_student_full_native_reproduced_per_episode=True,
                query_labels_used_for_fixed_evaluation_only=True,new_fits=0,GPU_seconds=0,new_method_claim=False,
                scope=cfg['limits'],data_role=cfg['cohorts'])
    write(run/'summary.json',result);write(run/'outputs.json',out)
    m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-start,analysis_command=[sys.executable,*sys.argv],
             summary_sha256=sha(run/'summary.json'),outputs_sha256=sha(run/'outputs.json'),peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    assert m['peak_host_RSS_bytes']<cfg['budget']['host_memory_GiB']*2**30
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:result[k] for k in ['primary64','same_student_E35','max_recombination_error']},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    prepare() if a.prepare else analyze(a.run.resolve())
