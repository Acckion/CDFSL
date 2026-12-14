"""Saved-loss, target, parameter, endpoint and paired-analysis audit; zero model forwards."""
import argparse
import os
from pathlib import Path
import resource
import signal
import sys
import time
import numpy as np
import torch
from run_kd_readout_replication import ROOT,read,write,sha,timer
from run_evidence_response_intervention import verify
from run_atha_specificity import state_hash

def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def rows(p):
    import json
    return [json.loads(s) for s in Path(p).read_text().splitlines()]
def logp(z):
    a=np.asarray(z,dtype=float);a=a-a.max(-1,keepdims=True);return a-np.log(np.exp(a).sum(-1,keepdims=True))
def prob(z):return np.exp(logp(z))

def audit(run):
    begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    timer(cfg['budget']['CPU_audit_seconds']);verify(run,m);assert sha(run/'summary.json')==m['summary_sha256']
    tasks=read(run/'tasks.json');assert tasks==read(ROOT/cfg['parent_run']/'tasks.json');byid={t['task_id']:t for t in tasks}
    ins={i['task_id']:i for i in read(run/'inputs.json')};splits=read(run/'splits.json');targets=arrays(run/'targets.npz')
    maximum_target=0.;maximum_loss=0.;maximum_anchor=0.;maximum_soft=0.;steps=0;allrows={}
    flags={'point_only':(0,0,0),'real_response':(1,0,0),'shuffled_response':(1,0,1),
           'anchor_only':(0,1,0),'real_response_anchor':(1,1,0),'shuffled_response_anchor':(1,1,1)}
    for task in tasks:
        tid=task['task_id'];s=splits[tid];u=np.array(s['U40']);e=np.array(s['E']);t=arrays(run/ins[tid]['teacher_path'])
        assert len(u)==40 and len(e)==35 and not(set(u)&set(e)) and set(u)|set(e)==set(range(25,100))
        response=prob(t['changed']-t['original'][:,:,None])-.2;real=response.mean(0)
        for i in range(25):real[i]=response[i%5,i]
        shuffled=real.copy();shuffled[u]=real[u[np.array(s['shuffle_permutation'])]]
        native=arrays(ins[tid]['native']['path'])['original'];anchor=np.zeros((100,5));anchor[u]=prob(native[u])
        q=np.array([prob(t['original'][i%5,i]) for i in range(25)])
        for k,expected in [('real',real),('shuffled',shuffled),('point_q',q),('native_anchor',anchor)]:
            error=float(np.max(np.abs(expected-targets[tid+'__'+k])));maximum_target=max(maximum_target,error);assert error<1e-14
        assert np.count_nonzero(targets[tid+'__native_anchor'][np.r_[np.arange(25),e]])==0
    counts={'smoke':6,'replay':6,'full':48}
    for stage,count in counts.items():
        rr=rows(run/(stage+'_conditions.jsonl'));allrows[stage]=rr;assert len(rr)==count
        assert m['stages'][stage]['status']=='completed' and m['stages'][stage]['completed_fits']==count
        tids=list(byid) if stage=='full' else [next(t['task_id'] for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        conditions=list(cfg['archived_conditions']) if stage=='replay' else cfg['new_conditions']
        assert {(r['task_id'],r['condition']) for r in rr}=={(tid,c) for tid in tids for c in conditions}
        for row in rr:
            tid=row['task_id'];c=row['condition'];task=byid[tid];s=splits[tid];r_on,a_on,shuf=flags[c]
            for k in ['output','adapters','trajectory']:assert sha(run/row[k])==row[k+'_sha256']
            ck=torch.load(run/row['adapters'],map_location='cpu',weights_only=True);names=sorted(ck['initial'])
            assert len(names)==len(ck['trained'])==145
            assert state_hash(ck['initial'],names)==row['initial_adapters_sha256']==task['cached']['initial_adapters_sha256']
            assert state_hash(ck['trained'],names)==row['trained_adapters_sha256']
            assert row['frozen_parameters_exact'] and row['labeled_rows']==list(range(25)) and not row['heldout_E_used_for_adaptation']
            assert not row['query_labels_passed_to_model'] and row['no_changed_image_hard_labels']
            assert row['initialization_seed']==task['initialization_seed'] and row['optimizer_seed']==task['optimizer_seed']
            tr=read(run/row['trajectory']);n=2 if stage=='smoke' else 100;assert len(tr['trajectory'])==tr['CoOp_update_steps']==row['steps']==n
            assert len(tr['actual_lora_optimizer_steps'])==144 and set(tr['actual_lora_optimizer_steps'].values())=={n}
            rw=cfg['training']['response_weight']*r_on;aw=cfg['training']['anchor_weight']*a_on
            assert tr['response_weight']==rw and tr['anchor_weight']==aw and tr['denominator']==s['denominator']
            assert set(tr['anchor_allowed_rows'])==(set(s['U40']) if a_on else set())
            rt=targets[tid+('__shuffled' if shuf else '__real')].astype(np.float32).astype(float)
            q=targets[tid+'__point_q'].astype(np.float32).astype(float);qa=targets[tid+'__native_anchor'].astype(np.float32).astype(float)
            rng=np.random.RandomState(task['optimizer_seed'])
            for j,st in enumerate(tr['trajectory']):
                order=rng.permutation(25);ids=s['schedules']['U40'][j]
                assert st['step']==j and st['view']==j%2 and st['support_permutation']==order.tolist() and st['auxiliary_indices']==ids
                assert set(ids)<=set(range(25))|set(s['U40']) and not(set(ids)&set(s['E'])) and st['auxiliary_RNG_unchanged']
                lp=logp(st['training_logits']);soft=float(-np.mean(np.sum(q[order]*lp,1)));hard=float(-np.mean(lp[np.arange(25),order//5]))
                maximum_soft=max(maximum_soft,abs(soft-st['softCE']));assert abs(soft-st['softCE'])<2e-6 and abs(hard-st['hardCE'])<.006
                assert abs(.5*st['hardCE']+.5*st['softCE']-st['point_loss'])<2e-6
                a=np.array(st['auxiliary_logits']);assert a.shape==(25,2,5)
                response=float(np.mean((prob(a[:,1]-a[:,0])-.2-rt[ids,j%2])**2)/s['denominator'])
                loss_error=abs(response-st['response_loss']);maximum_loss=max(maximum_loss,loss_error);assert loss_error<3e-5+1e-3*abs(response)
                anchor=0.
                if a_on:
                    qq=qa[np.array(ids[10:])];assert np.all(qq>0)
                    anchor=float(np.mean(np.sum(qq*(np.log(qq)-logp(a[10:,0])),1)))
                anchor_error=abs(anchor-st['anchor_loss']);maximum_anchor=max(maximum_anchor,anchor_error);assert anchor_error<3e-6+1e-5*abs(anchor)
                assert abs(st['point_loss']+rw*st['response_loss']+aw*st['anchor_loss']-st['total_loss'])<1e-5;steps+=1
            if stage=='replay':
                ref=ins[tid]['controls'][c];assert row['trained_adapters_sha256']==ref['trained_hash']
                old=torch.load(ref['checkpoint'],map_location='cpu',weights_only=True)
                assert all(torch.equal(v,old['trained'][name]) for name,v in ck['trained'].items());del old
                np.testing.assert_array_equal(arrays(run/row['output'])['original'],arrays(ref['path'])['original'])
            if stage=='smoke':assert read(run/'smoke_outputs'/(tid+'_'+c+'_technical.json'))['status']=='passed'
            del ck
    assert steps==cfg['budget']['training_steps_total']==5412
    total=sum(v['elapsed_seconds'] for v in m['stages'].values());assert total<=cfg['budget']['GPU_total_seconds_including_all_attempts']
    for st in m['stages'].values():
        assert st['peak_GPU_reserved_bytes']<=cfg['budget']['GPU_memory_GiB']*2**30 and st['peak_host_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
        assert st['environment']['CUDA_VISIBLE_DEVICES']==str(cfg['budget']['physical_GPU'])
        assert st['environment']['PYTORCH_CUDA_ALLOC_CONF']==cfg['runtime_allocator_config']
    summary=read(run/'summary.json');formal={(r['task_id'],r['condition']):r for r in allrows['full']};accuracies={};max_endpoint=0.
    for ep in summary['episodes']:
        tid=ep['task_id'];s=splits[tid];E=np.array(s['E']);U=np.array(s['U40']);t=arrays(run/ins[tid]['teacher_path']);den=s['denominator']
        t_raw=t['changed']-t['original'][:,:,None];tc=prob(t_raw)-.2;truth=(E-25)//15
        native=arrays(ins[tid]['native']['path']);nl=logp(native['original']);nq=np.exp(nl);accuracies[tid]={}
        for c,values in ep['metrics'].items():
            z=native if c=='native' else arrays(ins[tid]['controls'][c]['path'] if c in cfg['archived_conditions'] else run/formal[tid,c]['output'])
            cr=prob(z['changed'].astype(float)-z['original'].astype(float)[:,None])-.2
            lp=logp(z['original']);kn=np.sum(nq*(nl-lp),axis=1)
            mixed=.5*np.eye(5)[np.arange(25)//5]+.5*targets[tid+'__point_q']
            independent=dict(E_accuracy_pp=float(np.mean(z['original'][E].argmax(-1)==truth)*100),E_common_MSE=float(np.mean((cr[None,E]-tc[:,E])**2)/den),
                S_common_MSE=float(np.mean((cr[:25]-tc[np.arange(25)%5,np.arange(25)])**2)/den),
                U40_true_common_MSE=float(np.mean((cr[U]-targets[tid+'__real'][U])**2)/den),
                U_native_KL=float(kn[U].mean()),E_native_KL=float(kn[E].mean()),S_point_target_KL=float(np.mean(np.sum(mixed*(np.log(mixed)-lp[:25]),axis=1))))
            for k,v in independent.items():
                er=abs(v-values[k]);max_endpoint=max(max_endpoint,er);assert er<1e-12
            accuracies[tid][c]=independent['E_accuracy_pp']
            tar=targets[tid+('__shuffled' if c.startswith('shuffled') else '__real')]
            assert abs(ep['fit_checks'][c]['observed_target_mean_MSE']-np.mean((cr[U]-tar[U])**2)/den)<1e-12
    ds=cfg['datasets'];draw=np.random.default_rng(cfg['statistics']['seed']).integers(4,size=(8000,4,4));tail=(1-cfg['statistics']['primary_interval'])/2
    for key,reported in summary['primary_accuracy_contrasts'].items():
        matrix=[]
        for d in ds:
            vals=[]
            for ep in summary['episodes']:
                if ep['dataset']!=d:continue
                a=accuracies[ep['task_id']]
                contrasts=dict(real_anchor_minus_anchor_only=a['real_response_anchor']-a['anchor_only'],
                    real_anchor_minus_shuffled_anchor=a['real_response_anchor']-a['shuffled_response_anchor'],
                    anchor_by_real_response_interaction=(a['real_response_anchor']-a['anchor_only'])-(a['real_response']-a['point_only']),
                    real_anchor_minus_native=a['real_response_anchor']-a['native'])
                vals.append(contrasts[key])
            matrix.append(vals)
        v=np.array(matrix);boot=sum(v[j][draw[:,j]].mean(1) for j in range(4))/4
        assert abs(v.mean()-reported['mean'])<1e-12
        np.testing.assert_allclose(np.quantile(boot,[tail,1-tail]),reported['interval'],atol=1e-12,rtol=0)
    audit=dict(status='passed',formal_fits=48,smoke_fits=6,full_byte_hash_and_original_output_replays=6,training_steps_recalculated=steps,
        max_target_error=maximum_target,max_response_loss_error=maximum_loss,max_anchor_loss_error=maximum_anchor,max_softCE_error=maximum_soft,max_endpoint_error=max_endpoint,
        primary_paired_bootstraps_reconstructed=True,all_sampling_and_anchor_masks_checked=True,query_truth_or_E_in_updates=False,
        GPU_total_seconds=total,CPU_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        command=[sys.executable,*sys.argv],scope='Saved-target/loss/state/endpoint/statistical reconstruction;not independent full-backward training,semantic grounding or unique mechanism identification.')
    write(run/'audit.json',audit);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(audit,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
