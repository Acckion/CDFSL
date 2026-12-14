"""Fixed independent-reference response probe, separate from accuracy contrasts."""
import argparse
from datetime import datetime,timezone
import os
import resource
import time
import numpy as np
from source_ce_kl_objective_control import ROOT,read,create,sha,check,timer
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal
from source_independent_support_control import M,X,N,prob

def lp(z):
    z=z-z.max(-1,keepdims=True);return z-np.log(np.exp(z).sum(-1,keepdims=True))
def main(run):
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';cfg=check(run,full=True)['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'analysis.json')['status']=='completed_independent_support_controls'
    parent=ROOT/cfg['parent_run'];bp=ROOT/cfg['binding_run'];ev=ROOT/cfg['evaluation_run'];oldnames=['raw_ce_kd_support_matched','raw_ce_kd_support_crossed'];fresh=[M,X,N];names=oldnames+fresh
    with np.load(parent/'paired_response_arrays.npz') as z:old={k:z[k].copy() for k in z.files}
    with np.load(run/'support_target_directions.npz') as z:source_qc=prob(4*z['independent_C'].astype(np.float64))
    with np.load(run/'source_context_assignments.npz') as z:C=z['C'].copy()
    tasks=[t for t in read(ev/'tasks.json') if t['mode']=='uniform'];contexts=read(run/'novel_C_contexts.json');assert len(tasks)==len(contexts)==192
    arrays=dict(source_qA=old['source_qA'],source_qC=source_qc,validation_qA=old['validation_qA'],validation_qC=np.load(run/'novel_C_teacher_probability.npy'),
        source_query_ids=old['source_query_ids'],validation_query_ids=old['validation_query_ids'],validation_focal_class=old['validation_focal_class'],validation_focal_local=old['validation_focal_local'])
    solutions=0;error=0.
    for split in ['source','validation']:
        aa=[];cc=[]
        with np.load(run/'seen_comparison_scores.npz') as seen,np.load(run/'scores.npz') as scores:
            for j,n in enumerate(names):
                folder=bp if j<2 else run
                if split=='source':
                    record=read(folder/f'source_{n}_record.json');path=folder/f'source_{n}_features.npz';assert sha(path)==record['output_hashes'][path.name]
                    with np.load(path) as z:features=z['train'].copy()
                    a=seen[n].copy();ids=C
                    if j<2:np.testing.assert_array_equal(a,old['source_sA'][j])
                else:
                    features=np.load(folder/f'features_{n}.npy',mmap_mode='r');ids=[t['rows'] for t in contexts]
                    if j<2:a=old['validation_sA'][j].copy()
                    else:a=np.array([scores[t['task_id']+'__uniform__'+n][224*t['focal_local']:224*(t['focal_local']+1)] for t in tasks])
                values=[]
                for rows in ids:
                    v=task_numpy(features[rows]);w=primal(features[rows]);solutions+=1;error=max(error,float(abs(v-w).max()))
                    np.testing.assert_allclose(v,w,atol=1e-9,rtol=0);np.testing.assert_array_equal(v.argmax(1),w.argmax(1));values.append(v)
                aa.append(a);cc.append(np.array(values))
        arrays[split+'_sA']=np.array(aa);arrays[split+'_sC']=np.array(cc)
    assert solutions==3520;np.savez_compressed(run/'independent_response_arrays.npz',**arrays)
    create(run/'independent_response_arrays_frozen.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'independent_response_arrays.npz'),independent_C_SVD_heads=3520,max_score_error=error))
    summaries={};contributions={};identity_error=0.
    for split in ['source','validation']:
        qa,qc,sa,sc=[arrays[split+'_'+k] for k in ['qA','qC','sA','sC']];la,lc=lp(8*sa),lp(8*sc);dq=qa-qc;dl=la-lc
        total=.5*(dq[None]*dl).sum(-1);dqc=dq-dq.mean(1,keepdims=True);dlc=dl-dl.mean(2,keepdims=True);center=.5*(dqc[None]*dlc).sum(-1)
        direct=.5*((qc[None]*(np.log(qc)[None]-la)+qa[None]*(np.log(qa)[None]-lc)-qa[None]*(np.log(qa)[None]-la)-qc[None]*(np.log(qc)[None]-lc)).sum(-1))
        identity_error=max(identity_error,float(abs(total-direct).max()));assert identity_error<2e-12
        y=np.tile(np.arange(5).repeat(5),(512,1)) if split=='source' else np.broadcast_to(arrays['validation_focal_local'][:,None],(192,224))
        summaries[split]={}
        for j,n in enumerate(names):
            norms=np.linalg.norm(dqc.reshape(len(dqc),-1),axis=1)*np.linalg.norm(dlc[j].reshape(len(dqc),-1),axis=1);valid=norms>1e-12
            summaries[split][n]=dict(cross_minus_matched_KL=float(total[j].mean()),image_specific_coupling=float(center[j].mean()),
                response_cosine=float(((dqc*dlc[j]).sum((1,2))[valid]/norms[valid]).mean()),student_response_norm=float(np.linalg.norm(dlc[j].reshape(len(dqc),-1),axis=1).mean()),
                correct_A=int((sa[j].argmax(-1)==y).sum()),correct_C=int((sc[j].argmax(-1)==y).sum()),allocations=int(y.size))
        contributions[split+'_total']=total;contributions[split+'_image_specific']=center
    counts=np.zeros((16,224,5));np.add.at(counts,arrays['validation_focal_class'],contributions['validation_image_specific'].transpose(1,2,0));contributions['per_image_coupling']=counts
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    boot=np.zeros((4000,5))
    for cl in range(16):boot+=counts[cl][draws[cl]].sum(1)/43008
    pairs=read(run/'registration.json')['request']['analysis']['response_contrasts'];contrasts={}
    for a,b in pairs:
        ai,bi=names.index(a),names.index(b);contrasts[a+'__minus__'+b]=dict(mean=summaries['validation'][a]['image_specific_coupling']-summaries['validation'][b]['image_specific_coupling'],conditional_image_CI95=np.quantile(boot[:,ai]-boot[:,bi],[.025,.975]).tolist())
    np.savez_compressed(run/'independent_response_contributions.npz',**contributions)
    result=dict(status='independent_support_responses_complete',UTC=datetime.now(timezone.utc).isoformat(),names=names,summaries=summaries,novel_image_specific_contrasts=contrasts,
        independent_C_SVD_heads=solutions,max_C_score_error=error,direct_KL_identity_max_error=identity_error,arrays_sha256=sha(run/'independent_response_arrays.npz'),contributions_sha256=sha(run/'independent_response_contributions.npz'),
        CPU_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=0,
        interpretation='Common8rawridge output probe,also for normalizedlabelcontrol. This isnot its normalized4trainingobjective. Csupport is independentconditional onfixedfinitepool/query/classes;both heads excludequery. Correspondence isnot semantic truth or accuracy mediation.',
        source_validation_exposed=True,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    create(run/'response.json',result);print(dict(status=result['status'],CPU_seconds=result['CPU_seconds']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();main((ROOT/a.run).resolve())
