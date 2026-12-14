"""Independent support-teacher SVD, supervision invariants and training/output audit."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def state_hash(state):
    h=hashlib.sha256()
    for n in sorted(state):
        t=state[n].contiguous();h.update(n.encode());h.update(str(t.dtype).encode());h.update(t.numpy().tobytes())
    return h.hexdigest()

def audit_teachers(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256']
    tasks=read(run/'tasks.json');tr={r['task_id']:r for r in read(run/'teacher_records.json')};allp=np.load(run/'teacher_targets.npz');y=np.repeat(np.arange(5),5);maximum=0.;svds=0
    def independent(x):
        x=np.array(x,dtype=np.float64);x/=np.linalg.norm(x,axis=1)[:,None];out=np.empty((25,5))
        for k in range(5):
            val=[5*c+k for c in range(5)];fit=[i for i in range(25) if i not in val];assert len(fit)==20
            mu=x[fit].mean(axis=0);a=x[fit]-mu;rms=np.linalg.norm(a)/np.sqrt(20);a/=rms;b=(x[val]-mu)/rms;u,s,v=np.linalg.svd(a,full_matrices=False);weight=(v.T*(s/(s*s+.8)))@u.T@(np.eye(5)[y[fit]]-.2);out[val]=b@weight+.2
            assert tr[task['task_id']]['folds'][k]==dict(train=fit,held=val,lambda_ridge=.8)
        out-=out.mean(axis=1)[:,None];out/=np.linalg.norm(out,axis=1)[:,None];out*=4;out-=out.max(axis=1)[:,None];p=np.exp(out);return p/p.sum(axis=1)[:,None]
    derangements=[v for v in itertools.permutations(range(4)) if all(i!=v[i] for i in range(4))]
    for task in tasks:
        tid=task['task_id'];record=tr[tid];assert record['query_rows_used']==[] and record['Qwen_support_rows']==list(range(25))
        with np.load(ROOT/m['config']['qwen_feature_run']/'features'/f'{tid}.npz') as z:q=z['V'][:25].copy()
        with np.load(task['cached']['output']) as z:f=z['frozen_F'][:25].copy()
        qp=independent(q);cp=independent(f);svds+=10
        for c,p in [('Qwen',qp),('CLIP',cp)]:
            error=float(np.max(abs(p-allp[tid+'__'+c])));maximum=max(maximum,error);assert error<1e-12
        p=allp[tid+'__Qwen'];flat=allp[tid+'__Qwen_flat'];perm=allp[tid+'__Qwen_permuted'];entropy=int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8],'little');rng=np.random.default_rng(np.random.SeedSequence([83711,entropy]))
        for i,c in enumerate(y):
            other=[j for j in range(5) if j!=c];order=derangements[rng.integers(9)];assert list(order)==record['non_target_derangements'][i]
            assert p[i,c]==flat[i,c]==perm[i,c];np.testing.assert_allclose(flat[i,other],np.repeat(p[i,other].sum()/4,4),atol=1e-15,rtol=0);np.testing.assert_array_equal(perm[i,other],p[i,np.asarray(other)[list(order)]])
            np.testing.assert_array_equal(np.sort(p[i]),np.sort(perm[i]));np.testing.assert_array_equal(np.sort(.5*np.eye(5)[c]+.5*p[i]),np.sort(.5*np.eye(5)[c]+.5*perm[i]))
        for c in m['config']['conditions']:
            a=allp[tid+'__'+c];assert np.isfinite(a).all() and np.all(a>0);np.testing.assert_allclose(a.sum(1),1,atol=1e-14);assert np.all((.5*np.eye(5)[y]+.5*a).argmax(1)==y)
    return dict(status='passed',tasks=len(tasks),independent_SVDs=svds,maximum_probability_error=maximum,all_folds_balanced_and_isolated=True,teacher_uses_support_only=True,groundtruth_probability_preserved=True,permuted_mixed_targets_sortedvalues_preserved=True,limits='Independent cached-support SVD and target replay; no new encoder extraction.')

def audit(run,teachers_only):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config']
    def timeout(*_):raise TimeoutError('Fixed CPU audit limit')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds'])
    teacher_report=audit_teachers(run,m)
    if teachers_only:
        assert m['status']=='registered';teacher_report.update(CPU_seconds=time.monotonic()-started,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv]);write(run/'teacher_audit.json',teacher_report);m['teacher_audit_sha256']=sha(run/'teacher_audit.json');write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(teacher_report),flush=True);return
    assert m['status']=='completed_pending_audit' and sha(run/'teacher_audit.json')==m['teacher_audit_sha256'];assert m['stages']['smoke']['completed_fits']==8 and m['stages']['full']['completed_fits']==34
    tasks={t['task_id']:t for t in read(run/'tasks.json')};probs=np.load(run/'teacher_targets.npz');sample_count=0;checkpoint_count=0;max_soft_error=0.;max_hard_error=0.;predictions={};smoke_states={}
    for stage in ['smoke','full']:
        for row in rows(run/f'{stage}_conditions.jsonl'):
            for name in ['output','adapters','trajectory']:assert sha(run/row[name])==row[name+'_sha256']
            t=tasks[row['task_id']];assert row['initialization_seed']==t['initialization_seed'] and row['optimizer_seed']==t['optimizer_seed'];assert row['training_support_indices']==list(range(25));assert not any(row[k] for k in ['query_labels_passed_to_model','query_images_used_for_training','teacher_query_features_used','teacher_model_at_query_inference']);assert row['frozen_parameters_exact']
            states=torch.load(run/row['adapters'],map_location='cpu',weights_only=True);assert len(states['initial'])==len(states['trained'])==145;assert sum(v.numel() for v in states['initial'].values())==1476608
            assert state_hash(states['initial'])==row['initial_adapters_sha256']==t['cached']['initial_adapters_sha256'];assert state_hash(states['trained'])==row['trained_adapters_sha256'];checkpoint_count+=1
            if stage=='smoke' and row['condition'] in ['stock','joint']:smoke_states[t['task_id'],row['condition']]=states['trained']
            if stage=='full' and row['condition']=='joint':
                archived=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)
                for n in states['trained']:torch.testing.assert_close(states['trained'][n],archived['trained'][n],atol=0,rtol=0)
            trace=read(run/row['trajectory']);condition=row['condition'];steps=4 if stage=='smoke' else 100;assert row['steps']==steps
            if condition!='stock':
                assert len(trace['actual_lora_optimizer_steps'])==144 and set(trace['actual_lora_optimizer_steps'].values())=={steps};assert trace['CoOp_update_steps']==steps
                target=None if condition=='joint' else probs[t['task_id']+'__'+condition];y=np.repeat(np.arange(5),5);rs=np.random.RandomState(t['optimizer_seed'])
                assert len(trace['trajectory'])==steps
                for k,z in enumerate(trace['trajectory']):
                    order=rs.permutation(25);assert z['step']==k and z['support_permutation']==order.tolist();logits=np.array(z['training_logits']);shift=logits-logits.max(1)[:,None];lp=shift-np.log(np.exp(shift).sum(1))[:,None];hard=float(-lp[np.arange(25),y[order]].mean());max_hard_error=max(max_hard_error,abs(hard-z['hardCE']));assert abs(hard-z['hardCE'])<.005
                    if target is not None:
                        soft=float(-np.sum(target[order]*lp,axis=1).mean());max_soft_error=max(max_soft_error,abs(soft-z['softCE']));assert abs(soft-z['softCE'])<1e-5;assert abs(z['loss']-.5*(z['hardCE']+z['softCE']))<1e-6
                    else:assert z['softCE'] is None and z['loss']==z['hardCE']
                    sample_count+=25
            with np.load(run/row['output']) as z:
                assert z['logits'].shape==(25 if stage=='smoke' else 100,5) and np.isfinite(z['logits']).all() and np.isfinite(z['F']).all()
                if stage=='full':predictions[t['task_id'],condition]=z['logits'][25:].argmax(1)
                if stage=='full' and condition=='joint':
                    with np.load(t['cached']['output']) as old:np.testing.assert_array_equal(z['logits'],old['native_logits']);np.testing.assert_array_equal(z['F'],old['adapted_F'])
            assert row['peak_GPU_reserved_bytes']<=5*1024**3
    for tid in ['CropDiseases_ep00','ChestX_ep00']:
        for n in smoke_states[tid,'stock']:torch.testing.assert_close(smoke_states[tid,'stock'][n],smoke_states[tid,'joint'][n],atol=0,rtol=0)
    summary=read(run/'summary.json');counts={};truth=np.repeat(np.arange(5),15)
    for row in summary['episodes']:
        tid=row['task_id'];assert row['dataset']==tasks[tid]['dataset'];counts[tid]={}
        with np.load(tasks[tid]['cached']['output']) as old:counts[tid]['joint']=int(np.sum(old['native_logits'][25:].argmax(1)==truth))
        for c in cfg['conditions']:counts[tid][c]=int(np.sum(predictions[tid,c]==truth))
        assert counts[tid]==row['correct']
    a={c:np.array([[counts[t['task_id']][c] for t in tasks.values() if t['dataset']==d] for d in cfg['datasets']]) for c in ['joint']+cfg['conditions']};draw=np.random.default_rng(83712).integers(2,size=(4000,4,2));checks=[]
    for group,values in [('accuracy',a),('contrasts',{c:a['Qwen']-a[c] for c in ['joint','Qwen_flat','Qwen_permuted','CLIP']})]:
        for c,v in values.items():
            boots=np.sum(np.stack([v[j][draw[:,j]].sum(1) for j in range(4)],axis=1),axis=1)*100/600;point=float(v.sum()*100/600);ref=summary[group][c];np.testing.assert_allclose(point,ref['mean_pp'],atol=1e-12,rtol=0);np.testing.assert_allclose(np.percentile(boots,[2.5,97.5]),ref['CI95_pp'],atol=1e-12,rtol=0)
            for j,d in enumerate(cfg['datasets']):np.testing.assert_allclose(v[j].sum()*100/150,ref['by_dataset_pp'][d],atol=1e-12,rtol=0)
            if group=='contrasts':checks += [point+1e-10>=.5,float(np.percentile(boots,2.5))>1e-10]
    domain=[float((a['Qwen'][j]-a['joint'][j]).sum()*100/150) for j in range(4)];checks += [sum(x>1e-10 for x in domain)>=2,min(domain)>=-1-1e-10];assert list(summary['gates'].values())==checks and summary['continue_gate_met']==all(checks)
    gpu=sum(m['stages'][s]['elapsed_seconds'] for s in ['smoke','full']);assert gpu<=1800;elapsed=time.monotonic()-started;cpu=m['CPU_prepare_seconds']+read(run/'teacher_audit.json')['CPU_seconds']+m['CPU_summary_seconds']+elapsed;assert cpu<=cfg['budget']['CPU_total_seconds']
    report=dict(status='passed',teacher_audit=teacher_report,checkpoints=checkpoint_count,training_row_losses_replayed=sample_count,max_FP16hardCE_error=max_hard_error,max_FP32softCE_error=max_soft_error,stock4step_and_native100step_bitexact=True,metrics_intervals_gates_replayed=True,GPU_seconds=gpu,peak_GPU_reserved_bytes=max(r['peak_GPU_reserved_bytes'] for stage in ['smoke','full'] for r in rows(run/f'{stage}_conditions.jsonl')),CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Independent support SVD/targets, checkpoints, training loss traces and evaluation statistics; frozen-weight invariance checked online, no independent full training rerun. CPU FP16 hardCE checked against float64 with0.005 tolerance; softCE1e-5, all baseline parameter/forward replay bitexact.')
    write(run/'audit.json',report);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);summary['status']='completed_audited';write(run/'summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--teachers-only',action='store_true');a=p.parse_args();audit(a.run.resolve(),a.teachers_only)
