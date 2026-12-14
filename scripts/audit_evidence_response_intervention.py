"""Independent scalar loss/target/readout audit; no encoder rerun."""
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
from run_kd_readout_replication import ROOT, read, write, sha, timer


def probabilities(x):
    x=np.asarray(x,np.float64);p=np.exp(x-np.max(x,axis=-1,keepdims=True));return p/p.sum(-1,keepdims=True)


def arrays(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}


def audit(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit';timer(cfg['budget']['CPU_audit_seconds'])
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h
    tasks=read(run/'tasks.json');source=ROOT/cfg['source_run'];inputs={v['task_id']:v for v in read(run/'inputs.json')};target=arrays(run/'targets.npz');reports=read(run/'targets.json')
    max_target=0.;teachers={};expected={};stage_rows={}
    for t in tasks:
        tid=t['task_id'];teacher=arrays(source/inputs[tid]['teacher_path']);teachers[tid]=teacher
        correct=[];original=[]
        for i in range(25):
            q=probabilities(teacher['original'][i%5,i]);v=probabilities(teacher['changed'][i%5,i]);correct.append(.5*(v-q));original.append(q)
        correct=np.array(correct);original=np.array(original)
        entropy=int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8],'little');rng=np.random.default_rng(np.random.SeedSequence([cfg['permutation_seed'],entropy]))
        derangements=[p for p in itertools.permutations(range(5)) if all(i!=p[i] for i in range(5))]
        order=np.concatenate([5*c+np.asarray(derangements[rng.integers(44)]) for c in range(5)])
        assert reports[tid]['order']==order.tolist()
        den=max(float(np.mean(correct**2)),cfg['objective']['energy_floor']);assert abs(den-reports[tid]['denominator'])<1e-15
        expected[tid]=dict(response=correct,response_shuffled=correct[order],invariance=np.zeros_like(correct))
        for c,r in expected[tid].items():
            err=float(np.max(abs(r-target[tid+'__'+c])));max_target=max(max_target,err);assert err<1e-14
        np.testing.assert_allclose(original,target[tid+'__point_q'],atol=1e-14,rtol=0)
    loss_steps=0;max_aux=0.;max_soft=0.
    for stage,n in [('smoke',6),('replay',2),('full',24)]:
        assert m['stages'][stage]['status']=='completed' and m['stages'][stage]['completed_fits']==n
        rr=[json.loads(s) for s in (run/(stage+'_conditions.jsonl')).read_text().splitlines()];assert len(rr)==n;stage_rows[stage]=rr
        for row in rr:
            tid=row['task_id'];c=row['condition'];t=next(t for t in tasks if t['task_id']==tid)
            for f in ['output','trajectory','adapters']:assert sha(run/row[f])==row[f+'_sha256']
            ck=torch.load(run/row['adapters'],map_location='cpu',weights_only=True);assert len(ck['trained'])==len(ck['initial'])==145
            from run_atha_specificity import state_hash
            names=sorted(ck['trained']);assert state_hash(ck['trained'],names)==row['trained_adapters_sha256']
            assert state_hash(ck['initial'],names)==row['initial_adapters_sha256']==t['cached']['initial_adapters_sha256']
            assert row['frozen_parameters_exact'] and row['no_query_adaptation'] and row['no_changed_image_hard_labels'] and row['training_rows']==list(range(25))
            trace=read(run/row['trajectory']);steps=2 if stage=='smoke' else 100;assert len(trace['trajectory'])==row['steps']==steps
            assert trace['CoOp_update_steps']==steps and len(trace['actual_lora_optimizer_steps'])==144 and set(trace['actual_lora_optimizer_steps'].values())=={steps}
            rng=np.random.RandomState(t['optimizer_seed']);q=target[tid+'__point_q'];r=expected[tid]['response' if c=='point_replay' else c];den=reports[tid]['denominator']
            assert trace['denominator']==den and trace['response_weight']==(0 if c=='point_replay' else cfg['objective']['weight'])
            for step,tr in enumerate(trace['trajectory']):
                order=rng.permutation(25);assert tr['support_permutation']==order.tolist() and tr['step']==step and tr['view']==step%2 and tr['auxiliary_RNG_unchanged']
                z=np.array(tr['training_logits']);p=probabilities(z)
                soft=-np.mean(np.sum(q[order]*np.log(p),axis=1));err=abs(soft-tr['softCE']);max_soft=max(max_soft,err);assert err<2e-6
                hard=-np.mean(np.log(p[np.arange(25),order//5]));assert abs(hard-tr['hardCE'])<.006
                assert abs(.5*tr['hardCE']+.5*tr['softCE']-tr['point_loss'])<2e-6
                aux=np.array(tr['auxiliary_logits']);assert aux.shape==(25,2,5)
                pp=probabilities(aux);loss=float(np.mean((pp[:,1]-pp[:,0]-r[:,step%2])**2)/den)
                err=abs(loss-tr['response_loss']);max_aux=max(max_aux,err);assert err<2e-5*max(1,abs(loss))
                assert abs(tr['total_loss']-(tr['point_loss']+trace['response_weight']*tr['response_loss']))<1e-10
                loss_steps+=1
            if stage=='replay':
                assert row['replay_exact'];arch=inputs[tid]['states']['RAW_full'];old=torch.load(arch['checkpoint'],map_location='cpu',weights_only=True)
                for name in names:torch.testing.assert_close(ck['trained'][name],old['trained'][name],atol=0,rtol=0)
                np.testing.assert_array_equal(arrays(run/row['output'])['original'],arrays(arch['original_logits'])[arch['key']])
    result=read(run/'summary.json');bytask={e['task_id']:e for e in result['episodes']};new={(r['task_id'],r['condition']):r for r in stage_rows['full']};old={(v['task_id'],v['condition']):v for v in read(source/'outputs.json')}
    max_metric=0.;predictions={}
    for t in tasks:
        tid=t['task_id'];teacher=teachers[tid];den=reports[tid]['denominator'];tp=probabilities(teacher['original']);tv=probabilities(teacher['changed']);tr=.5*(tv-tp[:,:,None]);predictions[tid]={}
        for c,claimed in bytask[tid]['metrics'].items():
            row=new[tid,c] if c in cfg['conditions'] else old[tid,c];parent=run if c in cfg['conditions'] else source
            z=arrays(parent/row['output' if c in cfg['conditions'] else 'path']);p=probabilities(z['original']);pv=probabilities(z['changed']);d=pv-p[:,None]
            support=[];query=[];cs=[];cq=[];ps=[];pq=[]
            for i in range(100):
                ee=[];angles=[];probangles=[]
                fs=[i%5] if i<25 else range(5)
                sd=z['changed'][i].astype(float)-z['original'][i].astype(float);sd-=sd.mean(-1,keepdims=True);sd=sd.reshape(-1)
                for f in fs:
                    ee.append(float(np.mean((d[i]-tr[f,i])**2)/den))
                    td=teacher['changed'][f,i]-teacher['original'][f,i];td-=td.mean(-1,keepdims=True);td=td.reshape(-1)
                    norm=np.linalg.norm(sd)*np.linalg.norm(td);angles.append(float(sd@td/norm) if norm>1e-24 else 0.)
                    a=d[i].reshape(-1);b=tr[f,i].reshape(-1);norm=np.linalg.norm(a)*np.linalg.norm(b);probangles.append(float(a@b/norm) if norm>1e-24 else 0.)
                if i<25:support.append(np.mean(ee));cs.append(np.mean(angles));ps.append(np.mean(probangles))
                else:query.append(np.mean(ee));cq.append(np.mean(angles));pq.append(np.mean(probangles))
            own=teacher['own_RAW_full'];fit=float(np.mean(np.sum(own*(np.log(own)-np.log(p[:25])),axis=1)));pr=z['original'][25:].argmax(1);predictions[tid][c]=pr
            measured=dict(support_response_MSE=float(np.mean(support)),query_response_MSE=float(np.mean(query)),support_mixed_target_KL=fit,
                support_logit_response_cosine=float(np.mean(cs)),query_logit_response_cosine=float(np.mean(cq)),query_probability_response_cosine=float(np.mean(pq)),query_accuracy_pp=float(np.mean(pr==np.arange(75)//15)*100))
            for k,v in measured.items():
                err=abs(v-claimed[k]);max_metric=max(max_metric,err);assert err<1e-10,(tid,c,k,err)
        native=predictions[tid]['native']==np.arange(75)//15
        for c,changes in bytask[tid]['native_changes'].items():
            correct=predictions[tid][c]==np.arange(75)//15;assert changes==dict(breaks=int(np.sum(native&~correct)),rescues=int(np.sum(~native&correct)))
        for name,entry in bytask[tid]['strata'].items():
            truth=np.arange(75)//15;pair=teacher['pair'][25:];preferred=np.where(teacher['direction'][25:]>0,pair[:,0],pair[:,1]);allteacher=(teacher['original'][:,25:].argmax(2)==truth).all(0)
            masks={'teacher_preferred_correct':preferred==truth,'teacher_preferred_wrong':preferred!=truth,'native_and_allteacher_correct':native&allteacher};mask=masks[name]
            assert entry['n']==int(mask.sum()) and entry['correct']=={c:int(np.sum((p==truth)&mask)) for c,p in predictions[tid].items()}
    # Independently reconstruct paired bootstrap and every recorded aggregate.
    datasets=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def value(c,k):return np.array([[e['metrics'][c][k] for e in result['episodes'] if e['dataset']==d] for d in datasets])
    def check_stat(v,s):
        assert abs(float(v.mean())-s['mean'])<1e-11
        bs=np.mean(np.array([v[i][draws[:,i]].mean(1) for i in range(4)]),axis=0)
        np.testing.assert_allclose(np.quantile(bs,[.025,.975]),s['descriptive_CI95'],atol=1e-11,rtol=0)
        for i,d in enumerate(datasets):assert abs(float(v[i].mean())-s['by_dataset'][d])<1e-11
    for c,metrics in result['metrics'].items():
        for k,s in metrics.items():check_stat(value(c,k),s)
    for c,metrics in result['contrasts'].items():
        for k,s in metrics.items():check_stat(value('response',k)-value(c,k),s)
    elapsed=time.monotonic()-started;assert elapsed<cfg['budget']['CPU_audit_seconds']
    report=dict(status='passed',completed_formal_fits=24,technical_smoke_fits=6,full_zero_weight_replays=2,training_steps_recalculated=loss_steps,
        max_teacher_response_target_error=max_target,max_auxiliary_loss_error=max_aux,max_original_softCE_error=max_soft,max_endpoint_metric_error=max_metric,
        checkpoint_sources_initializations_and_adaptive_hashes_verified=True,all_strata_and_bootstraps_verified=True,
        technical_functional_merge_checks='Bothtrainedsmokestate checks nativevalueparity,nonzero branchgradients,andstate/RNGpreservation recorded online;not an independent encoder backward rerun.',
        no_new_GPU_forwards=True,CPU_seconds=elapsed,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
