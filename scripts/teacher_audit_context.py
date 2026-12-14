"""Compare matched prediction regions with the archived true-class audit rule."""
import argparse
from datetime import datetime, timezone
import itertools
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from teacher_reference_span import hwm

CONFIG=ROOT/'experiments/configs/teacher_audit_context.json'
PAIRS=list(itertools.combinations(range(5),2))


def tables(actions,labels,regions):
    correct=actions==labels[:,None]
    truth=np.array([np.isin(labels,[a,b]) for a,b in PAIRS])
    region=np.arange(10)[:,None]==regions[None,:]
    scores_true=truth.astype(int)@correct.astype(int)
    scores_native=region.astype(int)@correct.astype(int)
    return {'global':int(correct.sum(0).argmax()),'true_pair':scores_true.argmax(1),
            'native_pair':scores_native.argmax(1)},scores_true,scores_native


def policy_predictions(actions,regions,choice):
    return np.array([actions[:,choice['global']],actions[np.arange(len(actions)),choice['true_pair'][regions]],
                     actions[np.arange(len(actions)),choice['native_pair'][regions]]]).T


def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds']);src=ROOT/cfg['input_run']
    assert read(src/'audit.json')['status']=='passed';assert read(src/'final_integrity_audit.json')['status']=='passed'
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_audit_context')
    run.mkdir();(run/'source').mkdir()
    sources=[Path(__file__),ROOT/'scripts/audit_teacher_audit_context.py',CONFIG,ROOT/cfg['literature'],ROOT/'scripts/run_kd_readout_replication.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    inputs=[src/name for name in ['registration.json','tasks.json','scores.npz','summary.json','audit.json','final_integrity_audit.json']]
    write(run/'registration.json',dict(status='registered_before_new_context_policy_outcomes',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
          source_hashes={str(p):sha(p) for p in sources},input_hashes={str(p):sha(p) for p in inputs},
          command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          python=sys.version,numpy=np.__version__,threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
          previous_goal_turn='progress: audited fixed-geometry reflection; no actual student gain',old_development=True,extra_labels_diagnostic_only=True,query_labels_for_fitting=False))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    # Empty-region and deterministic tie priority smoke.
    toy=np.tile(np.arange(5)[:,None],(1,7));c,_,_=tables(toy,np.arange(5),np.zeros(5,dtype=int))
    assert c['global']==0 and (c['native_pair']==0).all() and (c['true_pair']==0).all()
    bank={};tasks=[];labels=np.repeat(np.arange(5),5)
    with np.load(src/'scores.npz') as z:
        for ti,t in enumerate(read(src/'tasks.json')):
            tid=t['task_id'];aa=z[tid+'__actions'];rr=z[tid+'__pair_ids']
            assert aa.shape==(125,7);choices={}
            for direction,start_idx in [('B_to_C',0),('C_to_B',25)]:
                c,st,sn=tables(aa[start_idx:start_idx+25],labels,rr[start_idx:start_idx+25]);old=t['choices'][direction]
                assert c['global']==old['global_action'];np.testing.assert_array_equal(c['true_pair'],old['pair_actions'])
                choices[direction]={'global':c['global'],'true_pair':c['true_pair'].tolist(),'native_pair':c['native_pair'].tolist()}
                for name,idx in [('heldout',np.arange(25,50) if start_idx==0 else np.arange(25)),('query',np.arange(50,125))]:
                    pred=policy_predictions(aa[idx],rr[idx],c)
                    np.testing.assert_array_equal(pred[:,1],z[tid+'__'+direction+'__'+name+'__pair_predictions'])
                    bank[tid+'__'+direction+'__'+name+'__policies']=pred
                bank[tid+'__'+direction+'__native_scores']=sn;bank[tid+'__'+direction+'__true_scores']=st
            bank[tid+'__actions']=aa;bank[tid+'__regions']=rr
            # The same random ordering is nested across the four registered audit budgets.
            rng=np.random.default_rng(np.random.SeedSequence([cfg['finite_pool_precision']['seed'],ti]))
            groups=np.array([np.r_[np.arange(5*c,5*c+5),np.arange(25+5*c,25+5*c+5)] for c in range(5)])
            order=np.argsort(rng.random((cfg['finite_pool_precision']['replicates'],5,10)),axis=2)
            bank[tid+'__partition_order']=np.take_along_axis(np.broadcast_to(groups,order.shape),order,axis=2)
            tasks.append(dict(task_id=tid,dataset=t['dataset'],choices=choices,image_keys=t['image_keys'],all_target_data_previously_exposed=True))
    np.savez_compressed(run/'predictions.npz',**bank);write(run/'tasks.json',tasks)
    write(run/'smoke.json',dict(status='passed',all16original_choices_and32original_predictions_replayed=True,empty_regions_choose_pooled=True,CPU_only=True))
    write(run/'predictions_frozen_before_new_outcomes.json',dict(UTC=datetime.now(timezone.utc).isoformat(),predictions_sha256=sha(run/'predictions.npz'),tasks_sha256=sha(run/'tasks.json'),
          CPU_prepare_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_neural_fits=0,new_readout_fits=0,new_visual_forwards=0))
    assert hwm()<cfg['budget']['host_memory_MiB']*1024**2;signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)))


def fixed_diagnostic(aa,rr,audit,idx,pred,y):
    train_y=np.repeat(np.arange(5),5);train=aa[audit];tr=rr[audit];correct=train==train_y[:,None]
    occupancy=np.bincount(tr,minlength=10);disagreement=np.bincount(tr[(train!=train[:,0,None]).any(1)],minlength=10)
    informative=np.bincount(tr[(correct!=correct[:,0,None]).any(1)],minlength=10)
    eval_aa=aa[idx];eval_r=rr[idx];ec=eval_aa==y[:,None]
    region_scores=np.array([ec[eval_r==g].sum(0) for g in range(10)])
    hist=np.bincount(np.array(pred['choice'])[eval_r],minlength=7)
    return dict(n=len(idx),native_correct=int(ec[:,1].sum()),pooled_correct=int(ec[:,0].sum()),
         global_correct=int((pred['predictions'][:,0]==y).sum()),true_pair_correct=int((pred['predictions'][:,1]==y).sum()),native_pair_correct=int((pred['predictions'][:,2]==y).sum()),
         native_pair_action_histogram=hist.tolist(),matched_random_expected_correct=float(hist@ec.sum(0)/len(idx)),
         native_pair_region_oracle_correct=int(region_scores.max(1).sum()),audit_region_occupancy=occupancy.tolist(),
         audit_disagreement_occupancy=disagreement.tolist(),audit_informative_occupancy=informative.tolist(),
         evaluation_no_audit=int((occupancy[eval_r]==0).sum()),evaluation_no_informative_audit=int((informative[eval_r]==0).sum()),
         evaluation_no_informative_audit_extra_opportunities=int(((informative[eval_r]==0)&~ec[:,0]&ec[:,2:].any(1)).sum()))


def partition_curve(aa,rr,order,k):
    R=len(order);train=order[:,:,:k].reshape(R,-1);test=order[:,:,k:].reshape(R,-1);y=np.tile(np.repeat(np.arange(5),5),2)
    correctness=aa==y[:,None];tc=correctness[train];train_y=y[train];train_r=rr[train];test_r=rr[test]
    global_choice=tc.sum(1).argmax(1)
    truth_mask=np.stack([np.isin(train_y,[a,b]) for a,b in PAIRS],axis=1)
    region_mask=np.arange(10)[None,:,None]==train_r[:,None,:]
    score_true=np.einsum('rgn,rna->rga',truth_mask.astype(np.int16),tc.astype(np.int16))
    score_native=np.einsum('rgn,rna->rga',region_mask.astype(np.int16),tc.astype(np.int16))
    ct=score_true.argmax(2);cn=score_native.argmax(2);ri=np.arange(R)[:,None]
    true_action=ct[ri,test_r];native_action=cn[ri,test_r]
    test_actions=aa[test]
    pg=test_actions[np.arange(R)[:,None],np.arange(test.shape[1])[None,:],global_choice[:,None]]
    pt=test_actions[np.arange(R)[:,None],np.arange(test.shape[1])[None,:],true_action]
    pn=test_actions[np.arange(R)[:,None],np.arange(test.shape[1])[None,:],native_action]
    cc=correctness[test];n=test.shape[1]
    out=np.column_stack([cc[:,:,0].sum(1),(pg==y[test]).sum(1),(pt==y[test]).sum(1),(pn==y[test]).sum(1)])
    occupancy=region_mask.sum(2);informative=np.any(tc!=tc[:,:,0,None],axis=2)
    informative_occ=np.einsum('rgn,rn->rg',region_mask.astype(np.int16),informative.astype(np.int16))
    no_audit=(occupancy[ri,test_r]==0).sum(1);no_info=(informative_occ[ri,test_r]==0).sum(1)
    hist=(native_action[:,:,None]==np.arange(7)[None,None,:]).sum(1)
    random_expected=np.sum(hist*cc.sum(1),axis=1)/n
    # Native-group-conditioned random reference preserves action counts separately in each region.
    within_expected=np.zeros(R)
    for g in range(10):
        mask=test_r==g;ng=mask.sum(1);gh=np.einsum('rn,rna->ra',mask.astype(int),(native_action[:,:,None]==np.arange(7)[None,None,:]).astype(int))
        gc=np.einsum('rn,rna->ra',mask.astype(int),cc.astype(int));within_expected+=np.sum(gh*gc,axis=1)/np.maximum(ng,1)
    values=np.column_stack([out,random_expected,no_audit,no_info,within_expected])
    return values,dict(k=k,audit_labels=5*k,evaluation_labels=n,replicates=R,
        columns=['pooled_correct','global_correct','true_pair_correct','native_pair_correct','matched_random_expected','no_audit','no_informative_audit','within_native_region_random_expected'],
        mean=values.mean(0).tolist(),conditional_replica_95_range=np.quantile(values,[.025,.975],axis=0).tolist())


def analyze(run):
    begin=time.monotonic();cfg=read(run/'registration.json')['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    marker=read(run/'predictions_frozen_before_new_outcomes.json');assert marker['predictions_sha256']==sha(run/'predictions.npz') and marker['tasks_sha256']==sha(run/'tasks.json')
    rows=[];curve_rows=[];curve_bank={}
    with np.load(run/'predictions.npz') as z:
        for t in read(run/'tasks.json'):
            tid=t['task_id'];aa=z[tid+'__actions'];rr=z[tid+'__regions'];directions={}
            for direction,start in [('B_to_C',0),('C_to_B',25)]:
                d={};audit=np.arange(start,start+25)
                for name,idx in [('heldout',np.arange(25,50) if start==0 else np.arange(25)),('query',np.arange(50,125))]:
                    pred=z[tid+'__'+direction+'__'+name+'__policies'];y=np.repeat(np.arange(5),len(idx)//5)
                    d[name]=fixed_diagnostic(aa,rr,audit,idx,dict(predictions=pred,choice=t['choices'][direction]['native_pair']),y)
                directions[direction]=d
            rows.append(dict(task_id=tid,dataset=t['dataset'],directions=directions))
            for k in cfg['finite_pool_precision']['audit_images_per_class']:
                values,summary=partition_curve(aa[:50],rr[:50],z[tid+'__partition_order'],k)
                curve_rows.append(dict(task_id=tid,dataset=t['dataset'],**summary));curve_bank[tid+'__k'+str(k)]=values
    aggregate={};curve_aggregate={}
    for dataset in cfg['datasets']+['target_all']:
        subset=[r for r in rows if dataset=='target_all' or r['dataset']==dataset];aggregate[dataset]={}
        for name in ['heldout','query']:
            ds=[r['directions'][d][name] for r in subset for d in ['B_to_C','C_to_B']];factor=1 if name=='heldout' else .5
            fields=['n','native_correct','pooled_correct','global_correct','true_pair_correct','native_pair_correct','matched_random_expected_correct','native_pair_region_oracle_correct','evaluation_no_audit','evaluation_no_informative_audit','evaluation_no_informative_audit_extra_opportunities']
            aggregate[dataset][name]={f:factor*sum(v[f] for v in ds) for f in fields}
        curve_aggregate[dataset]={}
        for k in cfg['finite_pool_precision']['audit_images_per_class']:
            cr=[r for r in curve_rows if r['k']==k and (dataset=='target_all' or r['dataset']==dataset)]
            total=np.sum([curve_bank[r['task_id']+'__k'+str(k)] for r in cr],axis=0);n=sum(r['evaluation_labels'] for r in cr)
            contrasts=np.column_stack([(total[:,3]-total[:,0])*100/n,(total[:,3]-total[:,2])*100/n,(total[:,3]-total[:,4])*100/n])
            curve_aggregate[dataset][str(k)]=dict(audit_labels_per_task=5*k,evaluation_assignments_per_replica=n,
                mean_counts=total.mean(0).tolist(),columns=cr[0]['columns'],
                native_minus_pooled_truepair_random_mean_pp=contrasts.mean(0).tolist(),
                conditional_replica_95_ranges_pp=np.quantile(contrasts,[.025,.975],axis=0).tolist(),
                replica_count_is_not_independent_tasks=True)
    # Descriptive uncertainty over task clusters, never over the2000 reused partitions.
    ordered=sorted(rows,key=lambda r:(cfg['datasets'].index(r['dataset']),r['task_id']))
    rng=np.random.default_rng(cfg['statistics']['seed']);B=cfg['statistics']['bootstrap_draws']
    draws=np.concatenate([rng.integers(2*g,2*g+2,size=(B,2)) for g in range(4)],axis=1)
    tail=cfg['statistics']['alpha']/(2*cfg['statistics']['family_comparisons_per_evaluation_pool']);statistics={}
    for name in ['heldout','query']:
        factor=1 if name=='heldout' else .5
        values=np.array([[factor*sum(r['directions'][d][name][f] for d in ['B_to_C','C_to_B']) for f in ['n','native_pair_correct','pooled_correct','true_pair_correct','matched_random_expected_correct']] for r in ordered])
        samples=values[draws].sum(1);total=values.sum(0);statistics[name]={}
        for label,col in [('native_pair_minus_pooled',2),('native_pair_minus_true_pair',3),('native_pair_minus_matched_random',4)]:
            delta=(samples[:,1]-samples[:,col])*100/samples[:,0]
            statistics[name][label]=dict(mean_pp=float((total[1]-total[col])*100/total[0]),
                  family_adjusted_descriptive_CI_pp=np.quantile(delta,[tail,1-tail]).tolist(),
                  bootstrap_task_clusters=8,not_independent_confirmation=True)
    write(run/'summary.json',dict(status='completed_pending_audit',aggregate=aggregate,episodes=rows,curves=curve_aggregate,curve_tasks=curve_rows,statistics=statistics,
         primary_fixed_splits=True,curve_precision_conditional_on_existing400images=True,old_development=True,extra_labels_diagnostic_only=True,
         GPU_seconds=0,new_neural_fits=0,new_readout_fits=0,new_visual_forwards=0,query_labels_for_fitting=False,
         CPU_analysis_seconds=time.monotonic()-begin,command=[sys.executable,*sys.argv],new_method_claim=False,goal_complete=False))
    np.savez_compressed(run/'curve_values.npz',**curve_bank);signal.setitimer(signal.ITIMER_REAL,0)
    print({'fixed':aggregate['target_all'],'curves':{k:v['native_minus_pooled_truepair_random_mean_pp'] for k,v in curve_aggregate['target_all'].items()}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','analyze']);p.add_argument('--run');args=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if args.stage=='prepare':prepare()
    else:analyze(ROOT/args.run)
