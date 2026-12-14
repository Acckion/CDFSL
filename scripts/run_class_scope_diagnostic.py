"""Freeze and run a bounded CPU support-scope diagnosis, with SVD replay."""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from class_scope import evaluate

ROOT=Path(__file__).resolve().parents[1]
PAIRS=list(itertools.combinations(range(5),2))
def read(p): return json.loads(Path(p).read_text())
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def prepare():
    start=time.monotonic();cfg=read(ROOT/'experiments/configs/class_scope_diagnostic.json')
    source=ROOT/cfg['source_run'];old=read(source/'metadata.json');assert read(source/'audit.json')['status']=='passed'
    tasks=read(source/'tasks.json');assert len(tasks)==80
    for t in tasks: assert sha(t['cached']['output'])==t['cached']['output_sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_class_scope');run.mkdir(exist_ok=False)
    files=['scripts/class_scope.py','scripts/run_class_scope_diagnostic.py','tests/test_class_scope.py','experiments/configs/class_scope_diagnostic.json','docs/literature/class_scope_20261019.json']
    hashes={}
    for file in files: hashes[file]=sha(ROOT/file);shutil.copy2(ROOT/file,run/Path(file).name)
    write(run/'tasks.json',tasks)
    for file,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/file).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    m=dict(status='frozen',config=cfg,source_hashes=hashes,tasks_sha256=sha(run/'tasks.json'),source_metadata_sha256=sha(source/'metadata.json'),source_audit_sha256=sha(source/'audit.json'),
           provenance={key:old[key] for key in ['source_provenance','source_images_sha256','weights_sha256','imported_source_sha256']},
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,platform=platform.platform(),
           stages={},failures=[],CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],new_GPU_seconds=0,new_neural_fits=0,
           thread_environment={key:os.environ.get(key) for key in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    write(run/'metadata.json',m);print(run,flush=True)


def pair_accuracy(margins):
    truth=np.repeat(np.arange(5),15);values=[]
    for col,(a,b) in enumerate(PAIRS):
        ids=(truth==a)|(truth==b)
        values.append(np.mean((margins[25:,col][ids]>=0)==(truth[ids]==a)))
    return float(np.mean(values)*100)


def outcomes(scores):
    truth=np.repeat(np.arange(5),15);accuracy={};pair={}
    for name,value in scores.items():
        if name.endswith('_margins'): continue
        accuracy[name]=float(100*np.mean(value[25:].argmax(1)==truth))
        if name.endswith('_local') or name.endswith('_neutral'): margins=scores[name+'_margins']
        else: margins=np.stack([value[:,a]-value[:,b] for a,b in PAIRS],axis=1)
        pair[name]=pair_accuracy(margins)
    return accuracy,pair


def summarize(run,m,rows):
    per=[]
    for row in rows:
        with np.load(run/row['output']) as z: accuracy,pair=outcomes(z)
        per.append(dict(task_id=row['task_id'],dataset=row['dataset'],episode_id=row['episode_id'],accuracy_pp=accuracy,pair_accuracy_pp=pair))
    rng=np.random.default_rng(2090);ix=np.concatenate([rng.choice(np.arange(d*20,(d+1)*20),(4000,20)) for d in range(4)],axis=1)
    comparison={};gates={}
    for ref in ['native','adapted_standard','adapted_stronger','adapted_neutral']:
        delta=np.array([r['accuracy_pp']['adapted_local']-r['accuracy_pp'][ref] for r in per]);lo,hi=np.percentile(delta[ix].mean(1),[2.5,97.5])
        comparison[ref]=dict(delta_pp=float(delta.mean()),paired95=[float(lo),float(hi)],per_episode_pp=delta.tolist())
        gates[ref]=bool(delta.mean()>=(1 if ref in ['native','adapted_standard'] else .5) and lo>0)
    delta=np.array([r['pair_accuracy_pp']['adapted_local']-r['pair_accuracy_pp']['adapted_neutral'] for r in per]);lo,hi=np.percentile(delta[ix].mean(1),[2.5,97.5])
    comparison['conditional_pair_local_minus_neutral']=dict(delta_pp=float(delta.mean()),paired95=[float(lo),float(hi)],per_episode_pp=delta.tolist())
    gates['conditional_pair']=bool(delta.mean()>=.5 and lo>0)
    by_dataset={d:{key:float(np.mean([r['accuracy_pp'][key] for r in per if r['dataset']==d])) for key in per[0]['accuracy_pp']} for d in m['config']['datasets']}
    changes=[v['adapted_local']-v['native'] for v in by_dataset.values()]
    gates['positive_domains']=sum(v>0 for v in changes)>=2;gates['worst_domain']=min(changes)>=-1
    s=dict(status='fixed_gate_evaluated_pending_independent_audit',config=m['config'],per_episode=per,by_dataset=by_dataset,
           macro_accuracy_pp={key:float(np.mean([r['accuracy_pp'][key] for r in per])) for key in per[0]['accuracy_pp']},
           macro_pair_accuracy_pp={key:float(np.mean([r['pair_accuracy_pp'][key] for r in per])) for key in per[0]['pair_accuracy_pp']},
           comparisons=comparison,gates=gates,continue_gate_met=all(gates.values()))
    write(run/'summary.json',s);print(json.dumps(dict(macro_accuracy_pp=s['macro_accuracy_pp'],comparisons={key:{k:v for k,v in value.items() if k!='per_episode_pp'} for key,value in comparison.items()},gates=gates,continue_gate_met=s['continue_gate_met'])),flush=True)


def independent(features):
    """Independent thin-SVD primal regression, incidence-matrix aggregation."""
    f=np.asarray(features,float);ys=np.repeat(np.arange(5),5)
    incidence=np.zeros((10,5));margins=[];neutral=[];maximum_teacher_error=0.
    def svd_predict(ids,targets,center,regularizer):
        z=f-center;u,s,v=np.linalg.svd(z[ids],full_matrices=False)
        t=u.T@targets
        factor=s/(s*s+regularizer)
        if targets.ndim==2: factor=factor[:,None]
        w=v.T@(factor*t)
        return z@w
    for col,(a,b) in enumerate(PAIRS):
        ids=np.concatenate([np.arange(a*5,(a+1)*5),np.arange(b*5,(b+1)*5)]);other=np.setdiff1d(np.arange(25),ids)
        center=np.mean(f[ids],axis=0);target=np.r_[np.ones(5),-np.ones(5)]
        local=svd_predict(ids,target,center,1.);all_target=np.zeros(25);all_target[ids]=target
        constrained=svd_predict(np.arange(25),all_target,center,1.)
        all_target[other]=local[other];teacher=svd_predict(np.arange(25),all_target,center,1.)
        maximum_teacher_error=max(maximum_teacher_error,float(np.max(abs(teacher-local))))
        incidence[col,a]=1/5;incidence[col,b]=-1/5;margins.append(local);neutral.append(constrained)
    margins=np.stack(margins,axis=1);neutral=np.stack(neutral,axis=1)
    labels=np.eye(5)[ys];mean=labels.mean(0);center=f[:25].mean(0)
    return dict(local=margins@incidence,neutral=neutral@incidence,
                local_margins=margins,neutral_margins=neutral,
                standard=svd_predict(np.arange(25),labels-mean,center,1.)+mean,
                stronger=svd_predict(np.arange(25),labels-mean,center,2.5)+mean),maximum_teacher_error


def audit(run,m):
    rows=[json.loads(line) for line in (run/'full_tasks.jsonl').read_text().splitlines()];assert len(rows)==80
    assert len((run/'smoke_tasks.jsonl').read_text().splitlines())==4
    tasks={t['task_id']:t for t in read(run/'tasks.json')};s=read(run/'summary.json');maximum=0.;teacher=0.;recomputed=[]
    for row in rows:
        task=tasks[row['task_id']];assert sha(task['cached']['output'])==task['cached']['output_sha256'];assert sha(run/row['output'])==row['output_sha256']
        assert not row['query_labels_used_for_fitting']
        with np.load(task['cached']['output']) as old,np.load(run/row['output']) as actual:
            expected=dict(native=old['native_logits'])
            for branch in ['adapted','frozen']:
                values,error=independent(old[branch+'_F']);teacher=max(teacher,error)
                expected.update({branch+'_'+key:value for key,value in values.items()})
            for key,value in expected.items():
                error=float(np.max(abs(value-actual[key])));maximum=max(maximum,error);assert error<1e-9,(row['task_id'],key,error)
            accuracy,pair=outcomes(expected)
            recorded=next(r for r in s['per_episode'] if r['task_id']==row['task_id'])
            for key,value in accuracy.items(): assert abs(value-recorded['accuracy_pp'][key])<1e-10
            for key,value in pair.items(): assert abs(value-recorded['pair_accuracy_pp'][key])<1e-10
            recomputed.append(dict(accuracy_pp=accuracy,pair_accuracy_pp=pair))
    assert teacher<1e-9
    rng=np.random.default_rng(2090);draws=np.concatenate([rng.choice(np.arange(d*20,(d+1)*20),(4000,20)) for d in range(4)],axis=1);gates={}
    for ref,comparison in s['comparisons'].items():
        if ref=='conditional_pair_local_minus_neutral':
            delta=np.array([r['pair_accuracy_pp']['adapted_local']-r['pair_accuracy_pp']['adapted_neutral'] for r in recomputed]);threshold=.5;name='conditional_pair'
        else:
            delta=np.array([r['accuracy_pp']['adapted_local']-r['accuracy_pp'][ref] for r in recomputed]);threshold=1 if ref in ['native','adapted_standard'] else .5;name=ref
        limits=np.percentile(delta[draws].mean(1),[2.5,97.5]);np.testing.assert_allclose(limits,comparison['paired95'],atol=1e-10,rtol=0)
        np.testing.assert_allclose(delta,comparison['per_episode_pp'],atol=1e-10,rtol=0);assert abs(delta.mean()-comparison['delta_pp'])<1e-10
        gates[name]=bool(delta.mean()>=threshold and limits[0]>0)
    changes=[]
    for d,domain in enumerate(m['config']['datasets']):
        for key in s['macro_accuracy_pp']:
            value=float(np.mean([r['accuracy_pp'][key] for r in recomputed[d*20:(d+1)*20]]));assert abs(value-s['by_dataset'][domain][key])<1e-10
        changes.append(s['by_dataset'][domain]['adapted_local']-s['by_dataset'][domain]['native'])
    gates['positive_domains']=sum(v>0 for v in changes)>=2;gates['worst_domain']=min(changes)>=-1
    assert gates==s['gates'] and all(gates.values())==s['continue_gate_met']
    for key,value in s['macro_accuracy_pp'].items(): assert abs(value-np.mean([r['accuracy_pp'][key] for r in recomputed]))<1e-10
    result=dict(status='passed',independent_thinSVD_scores_max_error=maximum,teacher_constraint_identity_max_error=teacher,
                all80_lineages_predictions_and_fixed_gates_verified=True,known_identities_and_query_isolation_unit_check='passed_before_registration')
    write(run/'audit.json',result);return result


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');assert stage not in m['stages']
    if stage in ['full','audit']: assert m['stages']['smoke']['status']=='completed'
    if stage=='audit': assert m['stages']['full']['status']=='completed'
    remaining=300-m['CPU_prepare_seconds']-sum(v['elapsed_seconds'] for v in m['stages'].values());assert remaining>0
    def timeout(*_): raise TimeoutError('Fixed300-second totalCPU budget')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save(): rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items(): assert sha(ROOT/p)==h==sha(run/Path(p).name)
        for p,h in m['provenance']['imported_source_sha256'].items(): assert sha(ROOT/'clip_baseline'/p)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'];source=ROOT/m['config']['source_run']
        assert sha(source/'metadata.json')==m['source_metadata_sha256'] and sha(source/'audit.json')==m['source_audit_sha256']
        if stage=='audit':
            result=audit(run,m);rec['status']='completed';m['status']='completed_audited';save()
            result['CPU_audit_seconds']=rec['elapsed_seconds'];result['CPU_total_seconds']=m['CPU_prepare_seconds']+sum(v['elapsed_seconds'] for v in m['stages'].values());assert result['CPU_total_seconds']<=300
            write(run/'audit.json',result);print(json.dumps(result),flush=True);return
        tasks=read(run/'tasks.json');tasks=[next(t for t in tasks if t['dataset']==d and t['episode_id']==eid) for d in m['config']['datasets'] for eid in m['config']['episode_ids']]
        if stage=='smoke': tasks=[next(t for t in tasks if t['dataset']==d) for d in m['config']['datasets']]
        rows=[];outdir=run/(stage+'_outputs');outdir.mkdir(exist_ok=False)
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for task in tasks:
                begin=time.monotonic();assert sha(task['cached']['output'])==task['cached']['output_sha256']
                with np.load(task['cached']['output']) as z:
                    scores=dict(native=z['native_logits']);diagnostics={}
                    for branch in ['adapted','frozen']:
                        values,diag=evaluate(z[branch+'_F'],check=(stage=='smoke'));scores.update({branch+'_'+key:value for key,value in values.items()});diagnostics[branch]=diag
                        if stage=='smoke':
                            independent_values,error=independent(z[branch+'_F']);assert error<1e-9
                            for key,value in values.items(): np.testing.assert_allclose(value,independent_values[key],atol=1e-9,rtol=0)
                output=outdir/(task['task_id']+'.npz');np.savez_compressed(output,**scores)
                row=dict(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],output=str(output.relative_to(run)),output_sha256=sha(output),support_diagnostics=diagnostics,query_labels_used_for_fitting=False,CPU_seconds=time.monotonic()-begin)
                stream.write(json.dumps(row)+'\n');stream.flush();rows.append(row);rec['completed_tasks']+=1;save()
        if stage=='full': summarize(run,m,rows)
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=len(rows),CPU_seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally: signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','audit']);args=p.parse_args()
    if args.prepare: prepare()
    else: execute(args.run.resolve(),args.stage)
