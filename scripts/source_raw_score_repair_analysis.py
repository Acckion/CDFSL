"""Fixed seven-arm analysis with matched raw-CE cohorts and actual training probabilities."""
import argparse
from datetime import datetime, timezone
import os
import resource
import signal
import time

import numpy as np
from source_ce_kl_objective_control import ROOT, read, sha, create, check, timer
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal
from source_new_image_analysis import events, pool
from source_probability_shift_analysis import pair_account, add_accounts
from source_seen_comparison_audit import direction, logsoftmax

L='raw_ce_labels';R='raw_ce_kd_real';S='raw_ce_kd_shuffle'
P='raw_ce_kd_probability_shift';PS=P+'_shuffle'
K='raw_ce_kd_relation_preserving_repair';KS=K+'_shuffle'
PAIRS=[(R,L),(R,S),(P,L),(P,PS),(P,R),(K,L),(K,KS),(K,P),(K,R),
    (PS,S),(KS,PS),(L,'ce_labels'),(R,'ce_kd_real'),(P,'ce_kd_probability_shift'),(K,'ce_kd_relation_preserving_repair')]


def matched_events(good,selected,names):
    value=events(good,selected,names)
    b,l,t=[good[names.index(n)] for n in ['baseline',L,'Qwen']]
    cells={}
    for j in range(8):
        mask=selected&(b==j//4)&(l==j//2%2)&(t==j%2)
        cells[f'B{j//4}_L{j//2%2}_T{j%2}']=dict(n=int(mask.sum()),
            correct={n:int((mask&good[i]).sum()) for i,n in enumerate(names)})
    value['cells']=cells
    value['pairs']={a+'_minus_'+b:dict(wins=int((selected&good[names.index(a)]&~good[names.index(b)]).sum()),
        losses=int((selected&~good[names.index(a)]&good[names.index(b)]).sum())) for a,b in PAIRS}
    return value


def bootstrap_contrast(correct,membership,cellcorrect,names,draws):
    i,j=names.index(K),names.index(P);counts=correct[0,:,:,i].astype(np.int64)-correct[0,:,:,j].astype(np.int64)
    numerator=cellcorrect[0,:,:,1,i].astype(np.int64)-cellcorrect[0,:,:,1,j].astype(np.int64)
    denominator=membership[0,:,:,1].astype(np.int64)
    boot=np.zeros(4000);bn=np.zeros(4000);bd=np.zeros(4000)
    for c in range(16):
        boot+=100*counts[c][draws[c]].sum(1)/(16*224*12)
        bn+=numerator[c][draws[c]].sum(1);bd+=denominator[c][draws[c]].sum(1)
    scalar=np.zeros(4000);sn=np.zeros(4000,dtype=np.int64);sd=np.zeros(4000,dtype=np.int64)
    for k in range(4000):
        total=0
        for c in range(16):
            w=np.bincount(draws[c,k],minlength=224)
            total+=int(w@counts[c]);sn[k]+=int(w@numerator[c]);sd[k]+=int(w@denominator[c])
        scalar[k]=100*total/(16*224*12)
    np.testing.assert_array_equal(bn,sn);np.testing.assert_array_equal(bd,sd)
    err=float(abs(boot-scalar).max());assert err<1e-10
    zero=int((bd==0).sum());n=int(denominator.sum())
    cohort=dict(mean_pp=float(100*numerator.sum()/n) if n else None,
        conditional_descriptive_image_97_5CI_pp=None,fixed_rule='B0_rawCE0_Qwen1',
        allocations=n,unique_images=int((denominator>0).sum()),zero_denominator_draws=zero)
    if n and not zero:
        delta=100*bn/bd;reference=100*sn/sd
        np.testing.assert_allclose(delta,reference,atol=1e-12,rtol=0)
        cohort['conditional_descriptive_image_97_5CI_pp']=np.quantile(delta,[.0125,.9875]).tolist()
    else:cohort['interval_status']='undefined_empty_cohort_or_zero_bootstrap_denominator'
    return {'raw_keep_minus_raw_PS_focal_accuracy':dict(mean_pp=float(100*counts.sum()/(16*224*12)),
        conditional_descriptive_image_97_5CI_pp=np.quantile(boot,[.0125,.9875]).tolist()),
        'raw_keep_minus_raw_PS_matched_raw_CE_teacher_exclusive_conditional_accuracy':cohort},err


def old_correction_retention(scores,tasks,names,conditions):
    out={}
    for mode in ['uniform','similar']:
        hist=dict(cohort_n=0,original_correct=0,old_PS_lost=0,old_PS_retained=0)
        result={n:dict(retained_original=0,new_in_old_cohort=0,recovered_old_PS_lost=0,
            recovery_also_correct_raw_CE=0,recovery_beyond_raw_CE=0,lost_old_PS_retained=0) for n in conditions}
        for t in tasks:
            if t['mode']!=mode:continue
            f=t['focal_local'];sl=slice(224*f,224*(f+1))
            good={n:scores[t['task_id']+'__'+mode+'__'+n][sl].argmax(1)==f for n in names}
            cohort=~good['baseline']&~good['ce_labels']&good['Qwen']
            original=cohort&good['ce_kd_real'];lost=original&~good['ce_kd_probability_shift']
            retained=original&good['ce_kd_probability_shift']
            for key,m in [('cohort_n',cohort),('original_correct',original),('old_PS_lost',lost),('old_PS_retained',retained)]:hist[key]+=int(m.sum())
            for n in conditions:
                g=good[n];d=result[n]
                masks=dict(retained_original=original&g,new_in_old_cohort=cohort&~original&g,
                    recovered_old_PS_lost=lost&g,recovery_also_correct_raw_CE=lost&g&good[L],
                    recovery_beyond_raw_CE=lost&g&~good[L],lost_old_PS_retained=retained&~g)
                for key,m in masks.items():d[key]+=int(m.sum())
        assert (hist['cohort_n'],hist['original_correct'],hist['old_PS_lost'])==((210,52,28) if mode=='uniform' else (505,110,59))
        out[mode]=dict(historical=hist,raw_methods=result)
    return out


def acquisition(run,values,names,ids,cfg):
    with np.load(ROOT/cfg['teacher_target_audit']/'conditional_control_targets.npz') as z:
        q=z['original'].reshape(-1,5);ps=z['PS'].reshape(-1,5)
    truth=np.tile(np.arange(5).repeat(5),512);mask=np.eye(5)[truth].astype(bool);rows=np.arange(len(truth))
    logits=[]
    for i,n in enumerate(names):
        v=values[i].reshape(-1,5)
        logits.append(8*(v-v.mean(-1,keepdims=True)) if n.startswith('raw_') else 4*direction(v))
    lp=logsoftmax(np.array(logits));assert np.isfinite(lp).all()
    assert abs(np.exp(lp[names.index('Qwen')])-q).max()<1e-6
    ln=lp[:,~mask].reshape(len(names),-1,4)
    maximum=ln.max(-1,keepdims=True);otherlog=(maximum+np.log(np.exp(ln-maximum).sum(-1,keepdims=True)))[...,0]
    ln=ln-otherlog[...,None]
    r=q[~mask].reshape(-1,4);r/=r.sum(-1,keepdims=True)
    rps=ps[~mask].reshape(-1,4);rps/=rps.sum(-1,keepdims=True)
    original=(r[None]*(np.log(r)[None]-ln)).sum(-1)
    shifted=(rps[None]*(np.log(rps)[None]-ln)).sum(-1)
    A=ps[rows,truth];a=q[rows,truth];pylog=np.take_along_axis(lp,truth[None,:,None],axis=2)[...,0]
    binary=A[None]*(np.log(A)[None]-pylog)+(1-A)[None]*(np.log1p(-A)[None]-otherlog)
    full=(q[None]*(np.log(q)[None]-lp)).sum(-1)
    binary_original=a[None]*(np.log(a)[None]-pylog)+(1-a)[None]*(np.log1p(-a)[None]-otherlog)
    np.testing.assert_allclose(full,binary_original+(1-a)[None]*original,atol=1e-12,rtol=0)
    wrong=q.argmax(-1)!=truth;assert int(wrong.sum())==382
    groups={'all':np.ones(len(truth),dtype=bool),'teacher_wrong':wrong,'teacher_correct':~wrong}
    out={'groups':{}}
    for g,m in groups.items():
        out['groups'][g]=dict(n=int(m.sum()),methods={n:dict(original_conditional_KL=float(original[i,m].mean()),
            PS_conditional_KL=float(shifted[i,m].mean()),original_conditional_KL_PS_weight=float(((1-A[m])*original[i,m]).mean()),
            corrected_binary_KL=float(binary[i,m].mean()),mean_true_class_probability=float(np.exp(pylog[i,m]).mean()),
            original_teacher_KL=float(full[i,m].mean())) for i,n in enumerate(names)})
    np.savez_compressed(run/'source_acquisition_arrays.npz',logp=lp,original_conditional_KL=original,
        PS_conditional_KL=shifted,binary_KL=binary,teacher_q=q,PS_q=ps,method_names=np.array(names))
    pred=values.reshape(len(names),-1,5).argmax(-1);good=pred==truth
    B,LC,T=[good[names.index(n)] for n in ['baseline',L,'Qwen']]
    cells={}
    for k in range(8):
        m=(B==k//4)&(LC==k//2%2)&(T==k%2)
        cells[f'B{k//4}_L{k//2%2}_T{k%2}']=dict(n=int(m.sum()),correct={n:int((m&good[i]).sum()) for i,n in enumerate(names)})
    stats=dict(n_allocations=len(truth),unique_query_images=len(set(ids[:,25:].reshape(-1).tolist())),
        correct={n:int(good[i].sum()) for i,n in enumerate(names)},accuracy_percent={n:float(100*good[i].mean()) for i,n in enumerate(names)},
        matched_raw_CE_cells=cells,paired_repair={a+'_minus_'+b:pair_account(pred,truth,names,a,b) for a,b in PAIRS})
    return out,stats


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();run=(ROOT/args.run).resolve();reg=check(run,full=True);cfg=reg['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'process.json')['status']=='completed' and read(run/'state.json')['status']=='features_complete'
    parent=ROOT/cfg['parent_run'];old=read(parent/'analysis.json');ev=ROOT/cfg['evaluation_run']
    ps_parent=ROOT/read(parent/'registration.json')['config']['parent_run']
    tasks=read(ev/'tasks.json');conditions=cfg['source']['conditions'];names=list(old['summary']['uniform']['focal']['correct'])+conditions
    assert len(conditions)==7 and len(names)==17 and len(tasks)==384
    feature={};sourcefeature={}
    for rec in read(run/'features_frozen_before_correctness.json')['banks']:
        assert sha(run/rec['path'])==rec['sha256'];feature[rec['condition']]=np.load(run/rec['path'],mmap_mode='r')
    for c in conditions:
        rec=read(run/f'source_{c}_record.json')
        assert rec['successful_optimizer_steps_range']==[512,512] and rec['student_raw_gain']==8
        assert rec['frozen_parameters_exact'] and rec['merged_feature_bitexact'] and rec['deployment_base_parameters_bitexact']
        assert not rec['output_row_L2_normalization'] and rec['teacher_loss_applied']==(c!=L)
        for n,h in rec['output_hashes'].items():assert sha(run/n)==h
        with np.load(run/f'source_{c}_features.npz') as z:sourcefeature[c]=z['train'].copy()
    scores={};solutions=0;maxerror=0.
    for t in tasks:
        for c in conditions:
            raw=feature[c][t['rows']];v=task_numpy(raw);sv=primal(raw);solutions+=1
            np.testing.assert_allclose(v,sv,atol=1e-9,rtol=0);np.testing.assert_array_equal(v.argmax(1),sv.argmax(1))
            maxerror=max(maxerror,float(abs(v-sv).max()));scores[t['task_id']+'__'+t['mode']+'__'+c]=v
    assert solutions==2688
    np.savez_compressed(run/'scores.npz',**scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'scores.npz'),
        arrays=2688,independent_primal_solutions=2688,new_correctness_opened=False,target_inputs_opened=False))
    for r in [ev,ps_parent,parent]:
        with np.load(r/'scores.npz') as z:
            for n in z.files:assert n not in scores;scores[n]=z[n].copy()
    correct=np.zeros((2,16,224,17),dtype=np.int16)
    oldmem=np.zeros((2,16,224,8),dtype=np.int16);newmem=np.zeros_like(oldmem)
    oldcell=np.zeros((2,16,224,8,17),dtype=np.int16);newcell=np.zeros_like(oldcell)
    previous={(t['task_id'],t['mode']):t for t in old['rows']};truth=np.arange(5).repeat(224);rows=[];checks=0
    for t in tasks:
        pred=np.array([scores[t['task_id']+'__'+t['mode']+'__'+n].argmax(1) for n in names]);good=pred==truth
        f=t['focal_local'];sl=slice(224*f,224*(f+1));selected=np.zeros(1120,dtype=bool);selected[sl]=True
        focal=events(good,selected,names);full=events(good,np.ones(1120,dtype=bool),names)
        matched_focal=matched_events(good,selected,names);matched_full=matched_events(good,np.ones(1120,dtype=bool),names)
        oldrow=previous[t['task_id'],t['mode']]
        for scope,event in [('focal',focal),('full',full)]:
            for n in names[:10]:
                for key in ['correct','rescues','damage']:assert event[key][n]==oldrow[scope][key][n];checks+=1
        mi=['uniform','similar'].index(t['mode']);c=t['focal_class'];g=good[:,sl].T;correct[mi,c]+=g
        B,T=[g[:,names.index(n)] for n in ['baseline','Qwen']]
        for label,mem,cell in [('ce_labels',oldmem,oldcell),(L,newmem,newcell)]:
            ll=g[:,names.index(label)];idx=4*B.astype(int)+2*ll.astype(int)+T.astype(int)
            for k in range(8):m=idx==k;mem[mi,c,:,k]+=m;cell[mi,c,:,k]+=m[:,None]&g
        pairs={a+'_minus_'+b:pair_account(pred[:,sl],truth[sl],names,a,b) for a,b in PAIRS}
        rows.append(dict(task_id=t['task_id'],mode=t['mode'],focal_class=c,repetition=t['repetition'],
            focal=focal,full=full,matched_raw_CE_focal=matched_focal,matched_raw_CE_full=matched_full,paired_focal=pairs))
    assert checks==23040
    with np.load(parent/'per_unique_query_image_counts.npz') as z:
        np.testing.assert_array_equal(correct[:,:,:,:10],z['correct']);np.testing.assert_array_equal(oldmem,z['cell_membership'])
        np.testing.assert_array_equal(oldcell[:,:,:,:,:10],z['cell_correct'])
    np.savez_compressed(run/'per_unique_query_image_counts.npz',correct=correct,cell_membership_old_CE=oldmem,
        cell_correct_old_CE=oldcell,cell_membership_raw_CE=newmem,cell_correct_raw_CE=newcell)
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    primary,scalar_error=bootstrap_contrast(correct,newmem,newcell,names,draws)
    samples=np.zeros((2,4000,17))
    for c in range(16):
        for mi in range(2):samples[mi]+=correct[mi,c][draws[c]].mean(1)*100/(16*12)
    summary={}
    terms={a+'_minus_'+b:{names.index(a):1,names.index(b):-1} for a,b in PAIRS}
    terms['keep_vs_PS_binding_interaction']={names.index(K):1,names.index(KS):-1,names.index(P):-1,names.index(PS):1}
    terms['repair_PS_binding_interaction']={names.index(P):1,names.index(PS):-1,names.index(R):-1,names.index(S):1}
    terms['raw_vs_norm_keep_minus_PS_interaction']={names.index(K):1,names.index(P):-1,names.index('ce_kd_relation_preserving_repair'):-1,names.index('ce_kd_probability_shift'):1}
    for mi,mode in enumerate(['uniform','similar']):
        rr=[r for r in rows if r['mode']==mode]
        secondary={n:dict(mean_pp=float(sum(w*100*correct[mi,:,:,i].sum()/(16*224*12) for i,w in co.items())),
            conditional_descriptive_image_95CI_pp=np.quantile(sum(w*samples[mi,:,i] for i,w in co.items()),[.025,.975]).tolist()) for n,co in terms.items()}
        summary[mode]=dict(focal=pool([r['focal'] for r in rr],names),full=pool([r['full'] for r in rr],names),
            matched_raw_CE_focal=pool([r['matched_raw_CE_focal'] for r in rr],names),
            matched_raw_CE_full=pool([r['matched_raw_CE_full'] for r in rr],names),paired_focal=add_accounts(rr,'paired_focal'),secondary=secondary)
    with np.load(parent/'seen_comparison_scores.npz') as z:seenvalues=[z[n].copy() for n in names[:10]]
    with np.load(run/'source_schedule.npz') as z:ids=z['indices'].copy()
    for n in conditions:
        values=[]
        for selected in ids:
            raw=sourcefeature[n][selected];v=task_numpy(raw);sv=primal(raw);solutions+=1
            np.testing.assert_allclose(v,sv,atol=1e-9,rtol=0);np.testing.assert_array_equal(v.argmax(1),sv.argmax(1))
            maxerror=max(maxerror,float(abs(v-sv).max()));values.append(v)
        seenvalues.append(np.array(values))
    seenvalues=np.array(seenvalues);np.savez_compressed(run/'seen_comparison_scores.npz',**{n:seenvalues[i] for i,n in enumerate(names)})
    acq,seen=acquisition(run,seenvalues,names,ids,cfg)
    for n in names[:10]:assert seen['correct'][n]==old['seen_training_comparisons']['correct'][n]
    assert solutions==6272
    retention=old_correction_retention(scores,tasks,names,conditions)
    out=dict(status='completed_seven_common_raw_score_source_controls',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),primary_uniform_focal=primary,summary=summary,rows=rows,
        source_acquisition=acq,seen_training_comparisons=seen,historical_correction_retention=retention,
        independent_primal_solutions=solutions,new_image_primal_solutions=2688,seen_source_primal_solutions=3584,
        max_primal_dual_error=maxerror,legacy_count_rescue_damage_replays=checks,
        legacy_unique_image_counts_and_all8cells_bitexact=True,primary_bootstrap_integer_scalar_replayed=True,
        primary_overall_scalar_max_error=scalar_error,CPU_seconds=time.monotonic()-started,
        peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_validation_development=True,training_seeds=1,new_target_fits=0,target_inputs_opened=False,
        interpretation_limits=reg['request']['four_part_card']['falsifiers'],new_method_claim=False,major_progress_claim=False,goal_complete=False)
    assert out['CPU_seconds']<cfg['budget']['CPU_analysis_seconds']
    create(run/'analysis.json',out)
    create(ROOT/'experiments/results/source_raw_score_repair_control_20261025.json',{k:v for k,v in out.items() if k!='rows'})
    signal.setitimer(signal.ITIMER_REAL,0);print(dict(status=out['status'],primary=primary,CPU_seconds=out['CPU_seconds']),flush=True)


if __name__=='__main__':main()
