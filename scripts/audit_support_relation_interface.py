"""Independent edge-LS kernels, teacher SVD, update vectors and outcome replay."""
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

II,JJ=np.triu_indices(25,1);DESIGN=np.eye(25)[II]+np.eye(25)[JJ];PROJECT=DESIGN@np.linalg.solve(DESIGN.T@DESIGN,DESIGN.T)
def independent_kernel(x):
    x=np.asarray(x,dtype=np.float64);x=x/np.linalg.norm(x,axis=1,keepdims=True);edge=(x@x.T)[II,JJ];residual=edge-PROJECT@edge
    k=np.zeros((25,25));k[II,JJ]=residual;k[JJ,II]=residual;return k/np.linalg.norm(k)

def independent_scores(x):
    x=np.asarray(x,dtype=np.float64);x=x/np.linalg.norm(x,axis=1,keepdims=True);out=np.empty((25,5));labels=np.repeat(np.arange(5),5)
    for k in range(5):
        held=np.arange(5)*5+k;fit=np.array([i for i in range(25) if i not in held]);mu=x[fit].mean(0);a=x[fit]-mu;rms=np.linalg.norm(a)/np.sqrt(20);a/=rms;b=(x[held]-mu)/rms
        u,s,v=np.linalg.svd(a,full_matrices=False);w=(v.T*(s/(s*s+.8)))@u.T@(np.eye(5)[labels[fit]]-.2);out[held]=b@w+.2
    out-=out.mean(1,keepdims=True);out/=np.linalg.norm(out,axis=1,keepdims=True);return out

def teachers(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256']
    records={r['task_id']:r for r in read(run/'teacher_records.json')};ks=np.load(run/'teacher_kernels.npz');maximum=0.;labels=np.repeat(np.arange(5),5);ders=[p for p in itertools.permutations(range(5)) if all(i!=p[i] for i in range(5))]
    for t in read(run/'tasks.json'):
        tid=t['task_id'];rec=records[tid];assert rec['query_rows_used']==[] and rec['teacher_frozen']
        with np.load(ROOT/m['config']['qwen_feature_run']/'features'/f'{tid}.npz') as z:q=z['V'][:25].copy()
        with np.load(t['cached']['output']) as z:f=z['frozen_F'][:25].copy()
        raw=independent_kernel(q);score=independent_kernel(independent_scores(q));clip=independent_kernel(f)
        entropy=int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8],'little');rng=np.random.default_rng(np.random.SeedSequence([83730,entropy]));order=np.concatenate([5*c+np.array(ders[rng.integers(44)]) for c in range(5)]);assert order.tolist()==rec['within_class_order'];assert np.array_equal(labels[order],labels) and np.all(order!=np.arange(25))
        for c,v in [('Qwen_raw',raw),('Qwen_scores',score),('CLIP_raw',clip),('Qwen_within_class_shuffle',raw[order][:,order])]:
            error=float(np.max(abs(v-ks[tid+'__'+c])));maximum=max(maximum,error);assert error<1e-12
        q=np.asarray(q,dtype=np.float64);q/=np.linalg.norm(q,axis=1,keepdims=True);p=q[order]
        for c in range(5):
            np.testing.assert_allclose(q[labels==c].mean(0),p[labels==c].mean(0),atol=1e-14,rtol=0)
            # Centered within-class covariance equality through all pairwise products.
            a=q[labels==c]-q[labels==c].mean(0);b=p[labels==c]-p[labels==c].mean(0);inv=np.argsort(order[labels==c]%5);np.testing.assert_allclose(a,b[inv],atol=1e-14,rtol=0)
        np.testing.assert_allclose(np.linalg.eigvalsh(raw),np.linalg.eigvalsh(raw[order][:,order]),atol=1e-14,rtol=0)
        for c in range(5):
            for d in range(5):np.testing.assert_allclose(raw[labels==c][:,labels==d].mean(),raw[order][:,order][labels==c][:,labels==d].mean(),atol=1e-14,rtol=0)
        def full_head(x):
            mu=x.mean(0);a=x-mu;scale=np.linalg.norm(a)/5;a/=scale;w=a.T@np.linalg.solve(a@a.T+np.eye(25),np.eye(5)[labels]-.2);return mu,scale,w
        a=full_head(q);b=full_head(p)
        for x,y in zip(a,b):np.testing.assert_allclose(x,y,atol=1e-13,rtol=0)
    return dict(status='passed',tasks=16,independent_SVDs=80,independent_edge_LS_kernels=48,maximum_kernel_error=maximum,within_class_identity_only=True,fullsupport_teacher_linearclassifier_identical=True,no_query_features_used=True)

def audit(run,stage):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config']
    def timeout(*_):raise TimeoutError('Fixed CPU audit limit')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds']);torch.set_num_threads(2)
    teacher_report=teachers(run,m)
    if stage=='teachers':
        assert m['status']=='registered';teacher_report.update(CPU_seconds=time.monotonic()-started,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv]);write(run/'teacher_audit.json',teacher_report);m['teacher_audit_sha256']=sha(run/'teacher_audit.json');write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(teacher_report),flush=True);return
    assert m['status']==stage+'_pending_audit' and sha(run/'teacher_audit.json')==m['teacher_audit_sha256'];assert m['stages']['smoke']['completed_fits']==12;assert m['stages'][stage]['completed_fits']==(34 if stage=='A' else 32)
    tasks={t['task_id']:t for t in read(run/'tasks.json')};ks=np.load(run/'teacher_kernels.npz');checkpoints=0;losses=0;vectors=0;maximum_loss=0.;maximum_gradient=0.;predictions={};smoke_states={};maximum_norm=0.
    for current in (['smoke','A'] if stage=='A' else ['B']):
        for r in rows(run/f'{current}_conditions.jsonl'):
            for name in ['output','adapters','trajectory','vectors']:assert sha(run/r[name])==r[name+'_sha256']
            t=tasks[r['task_id']];condition=r['condition'];steps=4 if current=='smoke' else 100
            assert r['initialization_seed']==t['initialization_seed'] and r['optimizer_seed']==t['optimizer_seed'];assert r['training_support_indices']==list(range(25)) and r['steps']==steps and r['frozen_parameters_exact'];assert not any(r[k] for k in ['query_labels_passed_to_model','query_images_used_for_training','teacher_query_features_used','teacher_model_at_query_inference'])
            states=torch.load(run/r['adapters'],map_location='cpu',weights_only=True);assert len(states['initial'])==len(states['trained'])==145 and sum(v.numel() for v in states['initial'].values())==1476608;assert state_hash(states['initial'])==r['initial_adapters_sha256']==t['cached']['initial_adapters_sha256'];assert state_hash(states['trained'])==r['trained_adapters_sha256'];checkpoints+=1
            if current=='smoke' and condition in ['stock','joint']:smoke_states[t['task_id'],condition]=states['trained']
            if current=='A' and condition=='joint':
                old=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)
                for n in states['trained']:torch.testing.assert_close(states['trained'][n],old['trained'][n],atol=0,rtol=0)
            trace=read(run/r['trajectory']);vs=np.load(run/r['vectors']);target=None if condition in ['stock','joint'] else ks[t['task_id']+'__'+condition].astype(np.float32).astype(np.float64)
            if condition!='stock':
                assert len(trace['actual_lora_optimizer_steps'])==144 and set(trace['actual_lora_optimizer_steps'].values())=={steps};assert trace['CoOp_update_steps']==steps and not trace['teacher_gradient_to_text_or_CoOp'];assert len(trace['visual_parameter_names'])==72
                rng=np.random.RandomState(t['optimizer_seed']);assert len(trace['trajectory'])==steps
                for z in trace['trajectory']:
                    order=rng.permutation(25);assert z['support_permutation']==order.tolist();logits=np.array(z['training_logits']);shift=logits-logits.max(1,keepdims=True);lp=shift-np.log(np.exp(shift).sum(1,keepdims=True));hard=float(-lp[np.arange(25),(np.arange(25)//5)[order]].mean());assert abs(hard-z['hardCE'])<.005
                    if target is not None:
                        student=vs['student_raw_visual'][z['step']];sk=independent_kernel(student);loss=.5*np.square(sk-target[order][:,order]).sum();err=abs(loss-z['relation_loss']);maximum_loss=max(maximum_loss,err);assert err<1e-5;losses+=1
                        detail=z['control']
                        if not detail['skipped']:
                            normerr=abs(detail['used_norm']/detail['CE_norm']-1);maximum_norm=max(maximum_norm,normerr);assert normerr<2e-6;assert abs(detail['CE_used_cosine']-1/np.sqrt(1.25))<2e-6
                    else:assert z['relation_loss'] is None
                if target is not None:
                    for step in [0,steps-1]:
                        c=vs[f'{step}_CE'].astype(np.float64);a=vs[f'{step}_teacher'].astype(np.float64);used=vs[f'{step}_used'].astype(np.float64);assert len(c)==884736
                        h=a-c*np.dot(c,a)/np.dot(c,c);expected=(c+.5*np.linalg.norm(c)*h/np.linalg.norm(h))/np.sqrt(1.25) if np.linalg.norm(c)>1e-12 and np.linalg.norm(h)>1e-12 else c
                        error=np.linalg.norm(expected-used)/max(np.linalg.norm(c),1e-12);maximum_gradient=max(maximum_gradient,float(error));assert error<2e-6;vectors+=1
            with np.load(run/r['output']) as z:
                assert z['logits'].shape==(25 if current=='smoke' else 100,5) and np.isfinite(z['logits']).all() and np.isfinite(z['F']).all()
                if current==stage:predictions[t['task_id'],condition]=z['logits'][25:].argmax(1)
                if current=='A' and condition=='joint':
                    with np.load(t['cached']['output']) as old:np.testing.assert_array_equal(z['logits'],old['native_logits']);np.testing.assert_array_equal(z['F'],old['adapted_F'])
            assert r['peak_GPU_reserved_bytes']<=5*1024**3
    for tid in ['CropDiseases_ep00','ChestX_ep00'] if stage=='A' else []:
        for n in smoke_states[tid,'stock']:torch.testing.assert_close(smoke_states[tid,'stock'][n],smoke_states[tid,'joint'][n],atol=0,rtol=0)
    summary=read(run/f'stage_{stage}_summary.json');counts={};truth=np.repeat(np.arange(5),15)
    for row in summary['episodes']:
        tid=row['task_id'];assert tasks[tid]['stage']==stage and row['dataset']==tasks[tid]['dataset'];counts[tid]={}
        with np.load(tasks[tid]['cached']['output']) as old:counts[tid]['joint']=int(np.sum(old['native_logits'][25:].argmax(1)==truth))
        for c in cfg['conditions']:counts[tid][c]=int(np.sum(predictions[tid,c]==truth))
        assert counts[tid]==row['correct']
    stage_tasks=[t for t in tasks.values() if t['stage']==stage];a={c:np.array([[counts[t['task_id']][c] for t in stage_tasks if t['dataset']==d] for d in cfg['datasets']]) for c in ['joint']+cfg['conditions']};draw=np.random.default_rng(cfg['statistics']['stage_'+stage+'_seed']).integers(2,size=(4000,4,2));checks=[];gate=cfg['stage_'+stage+'_gate']
    for group,values in [('accuracy',a),('contrasts',{c:a['Qwen_raw']-a[c] for c in ['joint','Qwen_scores','Qwen_within_class_shuffle','CLIP_raw']})]:
        for c,v in values.items():
            boots=np.stack([v[j][draw[:,j]].sum(1) for j in range(4)]).sum(0)*100/600;point=float(v.sum()*100/600);ci=np.percentile(boots,[2.5,97.5]);ref=summary[group][c];np.testing.assert_allclose(point,ref['mean_pp'],atol=1e-12,rtol=0);np.testing.assert_allclose(ci,ref['CI95_pp'],atol=1e-12,rtol=0)
            for j,d in enumerate(cfg['datasets']):np.testing.assert_allclose(v[j].sum()*100/150,ref['by_dataset_pp'][d],atol=1e-12,rtol=0)
            if group=='contrasts':
                checks.append(point+1e-10>=gate['minimum_raw_minus_joint_pp' if c=='joint' else 'minimum_raw_minus_each_control_pp'])
                if stage=='B':checks.append(ci[0]>1e-10)
    domain=(a['Qwen_raw']-a['joint']).sum(1)*100/150;checks += [sum(domain>1e-10)>=gate['minimum_positive_domains_vs_joint'],min(domain)>=gate['worst_domain_vs_joint_min_pp']-1e-10];assert list(summary['gates'].values())==checks and summary['continue_gate_met']==all(checks)
    gpu=sum(v['elapsed_seconds'] for v in m['stages'].values());assert gpu<=2700;elapsed=time.monotonic()-started;cpu=m['CPU_prepare_seconds']+read(run/'teacher_audit.json')['CPU_seconds']+sum(v for k,v in m.items() if k.startswith('CPU_') and k.endswith('_summary_seconds'))+elapsed
    if stage=='B':cpu+=read(run/'stage_A_audit.json')['CPU_audit_seconds']
    assert cpu<=cfg['budget']['CPU_total_seconds'];report=dict(status='passed',teacher_audit=teacher_report,checkpoints=checkpoints,relation_losses_replayed=losses,gradient_vectors_replayed=vectors,max_relation_loss_error=maximum_loss,max_gradient_relative_error=maximum_gradient,max_raw_gradient_norm_relative_error=maximum_norm,stock4step_native100step_bitexact=True,metrics_intervals_gates_replayed=True,GPU_seconds=gpu,peak_GPU_reserved_bytes=max(r['peak_GPU_reserved_bytes'] for s in m['stages'] for r in rows(run/f'{s}_conditions.jsonl')),CPU_audit_seconds=elapsed,CPU_total_seconds=cpu,auditor_sha256=sha(__file__),command=[sys.executable,*sys.argv],limits='Independent cachedteacherSVD/edgeLS,losses/vectorarithmetic/checkpoints/statistics. No independent full encoderbackward orfullnewtrainingrerun. Frozenweights/textgradientinvariance checkedonline. Equalrawgradientnorm is not AdamWstepnorm equality. Oldimage-levelepisodes, notpatientconfirmation.')
    write(run/f'stage_{stage}_audit.json',report);m['status']='completed_audited' if stage=='B' or not summary['continue_gate_met'] else 'A_audited_continue';m[stage+'_audit_sha256']=sha(run/f'stage_{stage}_audit.json');write(run/'metadata.json',m);summary['status']='completed_audited';write(run/f'stage_{stage}_summary.json',summary);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--stage',choices=['teachers','A','B'],required=True);a=p.parse_args();audit(a.run.resolve(),a.stage)
