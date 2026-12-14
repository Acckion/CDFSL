"""Paired reference response for neutral controls; reuse all three prior models."""
import argparse
from datetime import datetime,timezone
import os
import resource
import time
import numpy as np
from source_ce_kl_objective_control import ROOT,read,create,sha,check,timer
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal


def logp(z):
    z=z-z.max(-1,keepdims=True);return z-np.log(np.exp(z).sum(-1,keepdims=True))


def main(run):
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cfg=check(run,full=True)['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'analysis.json')['status']=='completed_support_mean_and_label_control'
    parent=ROOT/cfg['parent_run'];ev=ROOT/cfg['evaluation_run']
    prior=['raw_ce_kd_support_matched','raw_ce_kd_support_crossed','raw_ce_kd_support_rich27']
    fresh=cfg['source']['conditions'];names=prior+fresh;assert len(names)==5
    with np.load(parent/'paired_response_arrays.npz') as z:old={key:z[key].copy() for key in z.files}
    arrays={key:value for key,value in old.items() if not key.endswith(('_sA','_sB'))}
    with np.load(run/'source_context_assignments.npz') as z:B=z['B'].copy()
    tasks=[t for t in read(ev/'tasks.json') if t['mode']=='uniform'];newtasks=read(run/'novel_B_contexts.json')
    assert len(tasks)==len(newtasks)==192
    solutions=0;maximum=0.
    for split in ['source','validation']:
        sa=[];sb=[]
        with np.load(run/'seen_comparison_scores.npz') as seen,np.load(run/'scores.npz') as scores:
            for name in fresh:
                if split=='source':
                    with np.load(run/f'source_{name}_features.npz') as z:features=z['train'].copy()
                    aa=seen[name].copy();ids=B
                else:
                    features=np.load(run/f'features_{name}.npy',mmap_mode='r');ids=[t['rows'] for t in newtasks]
                    aa=np.array([scores[t['task_id']+'__uniform__'+name][224*t['focal_local']:224*(t['focal_local']+1)] for t in tasks])
                bb=[]
                for rows in ids:
                    value=task_numpy(features[rows]);witness=primal(features[rows]);solutions+=1
                    np.testing.assert_allclose(value,witness,atol=1e-9,rtol=0);np.testing.assert_array_equal(value.argmax(1),witness.argmax(1))
                    maximum=max(maximum,float(abs(value-witness).max()));bb.append(value)
                sa.append(aa);sb.append(np.array(bb))
        arrays[split+'_sA']=np.concatenate([old[split+'_sA'],np.array(sa)],axis=0)
        arrays[split+'_sB']=np.concatenate([old[split+'_sB'],np.array(sb)],axis=0)
        np.testing.assert_array_equal(arrays[split+'_sA'][:3],old[split+'_sA'])
        np.testing.assert_array_equal(arrays[split+'_sB'][:3],old[split+'_sB'])
    assert solutions==1408
    np.savez_compressed(run/'paired_response_arrays.npz',**arrays)
    create(run/'paired_response_arrays_frozen.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        sha256=sha(run/'paired_response_arrays.npz'),all_new_B_heads_independent_SVD=solutions,max_score_error=maximum,
        old_three_model_arrays_bitexact=True,diagnostic_predictions_frozen_before_new_response_summary=True))
    result={};contributions={};chain_error=0.;previous=read(parent/'response.json')
    for split in ['source','validation']:
        qa,qb,sa,sb=[arrays[split+'_'+key] for key in ['qA','qB','sA','sB']]
        lpa,lpb=logp(8*sa),logp(8*sb);dq=qa-qb;dl=lpa-lpb
        total=.5*(dq[None]*dl).sum(-1)
        dqc=dq-dq.mean(1,keepdims=True);dlc=dl-dl.mean(2,keepdims=True)
        centered=.5*(dqc[None]*dlc).sum(-1);offset=.5*(dq.mean(1)[None]*dl.mean(2)).sum(-1)
        direct=.5*((qb[None]*(np.log(qb)[None]-lpa)+qa[None]*(np.log(qa)[None]-lpb)
                     -qa[None]*(np.log(qa)[None]-lpa)-qb[None]*(np.log(qb)[None]-lpb)).sum(-1))
        chain_error=max(chain_error,float(abs(total-direct).max()),float(abs(total.mean(-1)-centered.mean(-1)-offset).max()))
        assert chain_error<2e-12
        truth=np.tile(np.arange(5).repeat(5),(512,1)) if split=='source' else np.broadcast_to(arrays['validation_focal_local'][:,None],(192,224))
        result[split]={}
        for i,name in enumerate(names):
            norms=np.linalg.norm(dqc.reshape(len(dqc),-1),axis=1)*np.linalg.norm(dlc[i].reshape(len(dlc[i]),-1),axis=1)
            valid=norms>1e-12;numer=(dqc*dlc[i]).sum((1,2))
            row=dict(cross_minus_matched_KL=float(total[i].mean()),image_specific_coupling=float(centered[i].mean()),
                query_independent_offset=float(offset[i].mean()),response_cosine=float((numer[valid]/norms[valid]).mean()) if valid.any() else None,
                nonzero_response_tasks=int(valid.sum()),tasks=len(dqc),student_response_norm=float(np.linalg.norm(dlc[i].reshape(len(dqc),-1),axis=1).mean()),
                correct_A=int((sa[i].argmax(-1)==truth).sum()),correct_B=int((sb[i].argmax(-1)==truth).sum()),allocations=int(truth.size))
            if i<3:assert row==previous['summaries'][split][name]
            result[split][name]=row
        contributions[split+'_image_specific']=centered;contributions[split+'_total']=total
    counts=np.zeros((16,224,5))
    for j,t in enumerate(tasks):counts[t['focal_class']]+=contributions['validation_image_specific'][:,j].T
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    boot=np.zeros((4000,5))
    for cl in range(16):boot+=counts[cl][draws[cl]].sum(1)/43008
    contrasts={}
    for i,j in [(3,0),(3,1),(3,4),(1,4)]:
        delta=boot[:,i]-boot[:,j]
        contrasts[names[i]+'__minus__'+names[j]]=dict(mean=float(counts[:,:,i].sum()-counts[:,:,j].sum())/43008,
            conditional_image_CI95=np.quantile(delta,[.025,.975]).tolist())
    np.savez_compressed(run/'paired_response_contributions.npz',**contributions,per_image_coupling=counts)
    create(run/'response.json',dict(status='neutral_control_paired_responses_complete',UTC=datetime.now(timezone.utc).isoformat(),
        names=names,summaries=result,novel_image_specific_contrasts=contrasts,independent_B_SVD_heads=solutions,max_B_score_error=maximum,
        old_three_model_arrays_and_summaries_bitexact=True,direct_KL_and_centering_identity_max_error=chain_error,
        arrays_sha256=sha(run/'paired_response_arrays.npz'),contributions_sha256=sha(run/'paired_response_contributions.npz'),
        CPU_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_seconds=0,new_fits=0,interpretation='Secondary response correspondence;not classification or causal mediation. Scale,cosine and amplitude separate. Threeold models replayed;onlytwo new models/readout sets.',
        source_validation_exposed=True,independent_confirmation=False,new_method_claim=False,goal_complete=False))
    print(dict(status='neutral_control_paired_responses_complete',CPU_seconds=time.monotonic()-begin),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();main((ROOT/args.run).resolve())
