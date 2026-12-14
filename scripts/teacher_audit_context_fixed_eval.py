"""Posthoc interpretive control: grow audit subsets while the other pool stays fixed."""
import argparse
from datetime import datetime,timezone
import itertools
import os
from pathlib import Path
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer

PAIRS=list(itertools.combinations(range(5),2))


def evaluate(actions,regions,train,test,y):
    R=len(train);C=actions==y[:,None];tc=C[train];tr=regions[train];ty=y[train]
    global_a=tc.sum(1).argmax(1)
    true_mask=np.stack([np.isin(ty,[a,b]) for a,b in PAIRS],axis=1)
    native_mask=np.arange(10)[None,:,None]==tr[:,None,:]
    ct=np.einsum('rgn,rna->rga',true_mask.astype(np.int16),tc.astype(np.int16)).argmax(2)
    cn=np.einsum('rgn,rna->rga',native_mask.astype(np.int16),tc.astype(np.int16)).argmax(2)
    ridx=np.arange(R)[:,None];test_r=regions[test];ta=ct[ridx,test_r[None,:]];na=cn[ridx,test_r[None,:]]
    # Count directly from each fixed evaluation image's correctness vector.
    pooled=np.full(R,int(C[test,0].sum()))
    global_correct=C[test][np.arange(len(test))[None,:],global_a[:,None]].sum(1)
    true_correct=C[test][np.arange(len(test))[None,:],ta].sum(1)
    native_correct=C[test][np.arange(len(test))[None,:],na].sum(1)
    changes=(actions[test][np.arange(len(test))[None,:],na]!=actions[test,0][None,:]).sum(1)
    rescues=(~C[test,0][None,:]&C[test][np.arange(len(test))[None,:],na]).sum(1)
    breaks=(C[test,0][None,:]&~C[test][np.arange(len(test))[None,:],na]).sum(1)
    return np.column_stack([pooled,global_correct,true_correct,native_correct,changes,rescues,breaks]),cn


def scalar_choice(actions,regions,labels,train):
    return np.array([np.argmax([sum(actions[i,a]==labels[i] for i in train if regions[i]==g) for a in range(7)]) for g in range(10)])


def main(run):
    begin=time.monotonic();timer(180);s=read(run/'summary.json')
    source_hash=sha(Path(__file__));cfg=dict(seed=20261024,replicates=2000,audit_k_per_class=[1,3,5],directions=['B_to_C','C_to_B'],
        fixed_evaluation='The complete other25 pool,unchanged for every audit budget and replica.',CPU_seconds=180,GPU_seconds=0,
        interpretation='Post-outcome mechanism control,not an amended primary analysis. The original complementary finite-pool curves change evaluation membership with audit size;this control removes that movement. All labels remain extra diagnostic labels,all tasks old development. No threshold/budget selection or query fitting.')
    reg=dict(UTC=datetime.now(timezone.utc).isoformat(),status='registered_before_fixed_eval_control_outcomes',config=cfg,
        summary_sha256=sha(run/'summary.json'),predictions_sha256=sha(run/'predictions.npz'),source_sha256=source_hash,command=[sys.executable,*sys.argv])
    assert not (run/'fixed_eval_registration.json').exists();write(run/'fixed_eval_registration.json',reg)
    bank={};rows=[];scalar_checks=0
    with np.load(run/'predictions.npz') as z:
        for ti,t in enumerate(read(run/'tasks.json')):
            tid=t['task_id'];aa=z[tid+'__actions'][:50];rr=z[tid+'__regions'][:50];y=np.tile(np.repeat(np.arange(5),5),2)
            for di,direction in enumerate(cfg['directions']):
                start=25*di;test=np.arange(25,50) if di==0 else np.arange(25)
                rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],ti,di]));order=np.argsort(rng.random((cfg['replicates'],5,5)),axis=2)+np.arange(5)[None,:,None]*5+start
                bank[tid+'__'+direction+'__order']=order
                for k in cfg['audit_k_per_class']:
                    train=order[:,:,:k].reshape(cfg['replicates'],-1);values,cn=evaluate(aa,rr,train,test,y)
                    bank[tid+'__'+direction+'__k'+str(k)]=values
                    for ri in np.linspace(0,len(train)-1,64,dtype=int):
                        expected=scalar_choice(aa,rr,y,train[ri]);np.testing.assert_array_equal(expected,cn[ri])
                        predictions=np.array([aa[i,expected[rr[i]]] for i in test]);assert int((predictions==y[test]).sum())==values[ri,3]
                        assert values[ri,3]-values[ri,0]==values[ri,5]-values[ri,6];scalar_checks+=1
                    if k==5:
                        expected=s['episodes'][ti]['directions'][direction]['heldout']
                        for col,field in [(0,'pooled_correct'),(1,'global_correct'),(2,'true_pair_correct'),(3,'native_pair_correct')]:assert (values[:,col]==expected[field]).all()
                    rows.append(dict(task_id=tid,dataset=t['dataset'],direction=direction,k=k,mean_counts=values.mean(0).tolist()))
    aggregate={}
    for dataset in read(run/'registration.json')['config']['datasets']+['target_all']:
        aggregate[dataset]={}
        for k in cfg['audit_k_per_class']:
            rr=[r for r in rows if r['k']==k and (dataset=='target_all' or r['dataset']==dataset)]
            values=sum((bank[r['task_id']+'__'+r['direction']+'__k'+str(k)] for r in rr),np.zeros((cfg['replicates'],7)));n=len(rr)*25
            delta=(values[:,3]-values[:,0])*100/n
            aggregate[dataset][str(k)]=dict(n=n,audit_labels_per_task=5*k,mean_counts=values.mean(0).tolist(),
                 native_pair_minus_pooled_mean_pp=float(delta.mean()),conditional_replica95_range_pp=np.quantile(delta,[.025,.975]).tolist(),
                 replicas_not_new_independent_images=True)
    np.savez_compressed(run/'fixed_eval_values.npz',**bank)
    write(run/'fixed_eval_results.json',dict(status='completed_scalar_audited',posthoc=True,config=cfg,aggregate=aggregate,episodes=rows,
         columns=['pooled_correct','global_correct','true_pair_correct','native_pair_correct','changed_from_pooled','rescues','breaks'],
         scalar_checks=scalar_checks,original_k5_fixed_outcomes_exact=True,CPU_seconds=time.monotonic()-begin,GPU_seconds=0,
         query_labels_for_fitting=False,new_neural_fits=0,new_readout_fits=0,new_visual_forwards=0,new_method_claim=False))
    write(run/'fixed_eval_audit.json',dict(status='passed',posthoc=True,scalar_tables_and_accuracies=scalar_checks,
         all_original_k5_results_exact=True,result_sha256=sha(run/'fixed_eval_results.json'),registration_sha256=sha(run/'fixed_eval_registration.json'),
         arrays_sha256=sha(run/'fixed_eval_values.npz'),script_sha256=source_hash,CPU_seconds=time.monotonic()-begin,GPU_seconds=0))
    print({k:{'gain_pp':v['native_pair_minus_pooled_mean_pp'],'changes_rescues_breaks':v['mean_counts'][4:]} for k,v in aggregate['target_all'].items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';main(ROOT/a.run)
