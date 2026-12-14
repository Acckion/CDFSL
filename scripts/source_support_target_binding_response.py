"""Frozen paired-reference responses after all source models are completed."""
import argparse
from datetime import datetime,timezone
import os
import resource
import time
import numpy as np
from source_ce_kl_objective_control import ROOT,read,create,sha,check,timer,unit
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal


def logp(z):
    z=z-z.max(-1,keepdims=True);return z-np.log(np.exp(z).sum(-1,keepdims=True))


def main(run):
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cfg=check(run,full=True)['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'analysis.json')['status']=='completed_balanced_support_target_attachment'
    conditions=cfg['source']['conditions'];ev=ROOT/cfg['evaluation_run'];arrays={};svds=0;err=0.
    with np.load(run/'source_context_assignments.npz') as z:A=z['A'].copy();B=z['B'].copy()
    with np.load(run/'support_target_directions.npz') as z:
        arrays['source_qA']=np.exp(logp(4*z['original_A'].astype(np.float64)))
        arrays['source_qB']=np.exp(logp(4*z['original_B'].astype(np.float64)))
    tasks=[t for t in read(ev/'tasks.json') if t['mode']=='uniform'];newtasks=read(run/'novel_B_contexts.json')
    assert len(tasks)==len(newtasks)==192
    with np.load(ev/'scores.npz') as z:
        qa=[]
        for t in tasks:
            f=t['focal_local'];raw=z[t['task_id']+'__uniform__Qwen'][224*f:224*(f+1)]
            qa.append(np.exp(logp(4*unit(raw))))
    arrays['validation_qA']=np.array(qa);arrays['validation_qB']=np.load(run/'novel_B_teacher_probability.npy')
    for split in ['source','validation']:
        sa=[];sb=[]
        with np.load(run/'seen_comparison_scores.npz') as seen,np.load(run/'scores.npz') as scores:
            for n in conditions:
                if split=='source':
                    with np.load(run/f'source_{n}_features.npz') as z:feature=z['train'].copy()
                    aa=seen[n].copy();ids=B
                else:
                    feature=np.load(run/f'features_{n}.npy',mmap_mode='r');ids=[t['rows'] for t in newtasks];aa=[]
                    for t in tasks:
                        f=t['focal_local'];aa.append(scores[t['task_id']+'__uniform__'+n][224*f:224*(f+1)])
                    aa=np.array(aa)
                bb=[]
                for rows in ids:
                    value=task_numpy(feature[rows]);witness=primal(feature[rows]);svds+=1
                    np.testing.assert_allclose(value,witness,atol=1e-9,rtol=0);np.testing.assert_array_equal(value.argmax(1),witness.argmax(1))
                    err=max(err,float(abs(value-witness).max()));bb.append(value)
                sa.append(aa);sb.append(np.array(bb))
        arrays[split+'_sA']=np.array(sa);arrays[split+'_sB']=np.array(sb)
    assert svds==2112
    arrays['source_query_ids']=A[:,25:]
    arrays['validation_query_ids']=np.array([t['query'][t['focal_local']] for t in tasks])
    arrays['validation_focal_class']=np.array([t['focal_class'] for t in tasks])
    arrays['validation_focal_local']=np.array([t['focal_local'] for t in tasks])
    np.savez_compressed(run/'paired_response_arrays.npz',**arrays)
    create(run/'paired_response_arrays_frozen.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        sha256=sha(run/'paired_response_arrays.npz'),all_B_heads_independent_SVD=svds,max_score_error=err,
        diagnostic_predictions_frozen_before_new_response_summary=True))
    result={};contributions={};max_chain=0.
    for split in ['source','validation']:
        qa,qb,sa,sb=[arrays[split+'_'+k] for k in ['qA','qB','sA','sB']]
        lpa,lpb=logp(8*sa),logp(8*sb);dq=qa-qb;dl=lpa-lpb
        raw=.5*(dq[None]*dl).sum(-1)
        dqc=dq-dq.mean(1,keepdims=True);dlc=dl-dl.mean(2,keepdims=True)
        centered=.5*(dqc[None]*dlc).sum(-1)
        bias=.5*(dq.mean(1)[None]*dl.mean(2)).sum(-1)
        direct=.5*((qb[None]*(np.log(qb)[None]-lpa)+qa[None]*(np.log(qa)[None]-lpb)
                    -qa[None]*(np.log(qa)[None]-lpa)-qb[None]*(np.log(qb)[None]-lpb)).sum(-1))
        a=float(abs(raw-direct).max());c=float(abs(raw.mean(-1)-centered.mean(-1)-bias).max());max_chain=max(max_chain,a,c)
        assert max(a,c)<2e-12
        truth=np.tile(np.arange(5).repeat(5),(512,1)) if split=='source' else arrays['validation_focal_local'][:,None]*np.ones((192,224),dtype=int)
        result[split]={}
        for i,n in enumerate(conditions):
            norms=np.linalg.norm(dqc.reshape(len(dqc),-1),axis=1)*np.linalg.norm(dlc[i].reshape(len(dlc[i]),-1),axis=1)
            numer=(dqc*dlc[i]).sum((1,2));valid=norms>1e-12
            result[split][n]=dict(cross_minus_matched_KL=float(raw[i].mean()),image_specific_coupling=float(centered[i].mean()),
                query_independent_offset=float(bias[i].mean()),response_cosine=float((numer[valid]/norms[valid]).mean()) if valid.any() else None,
                nonzero_response_tasks=int(valid.sum()),tasks=len(dqc),student_response_norm=float(np.linalg.norm(dlc[i].reshape(len(dqc),-1),axis=1).mean()),
                correct_A=int((sa[i].argmax(-1)==truth).sum()),correct_B=int((sb[i].argmax(-1)==truth).sum()),allocations=int(truth.size))
        contributions[split+'_image_specific']=centered;contributions[split+'_total']=raw
    counts=np.zeros((16,224,3))
    for j,t in enumerate(tasks):counts[t['focal_class']]+=contributions['validation_image_specific'][:,j].T
    assert all(sum(t['focal_class']==c for t in tasks)==12 for c in range(16))
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    boot=np.zeros((4000,3))
    for cl in range(16):boot+=counts[cl][draws[cl]].sum(1)/43008
    contrasts={}
    for j in [1,2]:
        delta=boot[:,0]-boot[:,j];label=conditions[0]+'__minus__'+conditions[j]
        contrasts[label]=dict(mean=float(counts[:,:,0].sum()-counts[:,:,j].sum())/43008,
            conditional_image_CI95=np.quantile(delta,[.025,.975]).tolist())
    np.savez_compressed(run/'paired_response_contributions.npz',**contributions,per_image_coupling=counts)
    create(run/'response.json',dict(status='paired_reference_responses_complete',UTC=datetime.now(timezone.utc).isoformat(),
        summaries=result,novel_image_specific_contrasts=contrasts,independent_B_SVD_heads=svds,max_B_score_error=err,
        direct_KL_and_centering_identity_max_error=max_chain,arrays_sha256=sha(run/'paired_response_arrays.npz'),
        contributions_sha256=sha(run/'paired_response_contributions.npz'),CPU_seconds=time.monotonic()-begin,
        peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=0,
        interpretation='Diagnostic support-response correspondence,not correctness or causal mediation. Probability scale can affect coupling;cosine and amplitude are separately reported. Bheads use no new image bank or labels beyond fixedsourcevalidation support.',
        source_validation_exposed=True,independent_confirmation=False,new_method_claim=False,goal_complete=False))
    print(dict(status='paired_reference_responses_complete',CPU_seconds=time.monotonic()-begin),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();main((ROOT/args.run).resolve())
