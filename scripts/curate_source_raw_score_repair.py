"""Scalar verification and curation of the fixed seven-arm raw-score control."""
import argparse
from datetime import datetime, timezone
import csv
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
from curate_source_probability_shift import ROOT, read, sha, create, independent_account
from source_raw_score_repair_analysis import L,R,S,P,PS,K,KS,PAIRS


def curate(run):
    started=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];a=read(run/'analysis.json');proc=read(run/'process.json')
    remaining=cfg['budget']['CPU_analysis_seconds']-a['CPU_seconds'];assert remaining>0
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('remaining curation CPU cap')))
    signal.setitimer(signal.ITIMER_REAL,min(180,remaining))
    assert proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    assert not proc.get('resource_violation') and proc['GPU_process_seconds']<=5400
    assert proc['peak_observed_GPU_MiB']<=2.75*1024 and proc['peak_child_RSS_bytes']<=6*1024**3
    assert a['independent_primal_solutions']==6272 and a['legacy_count_rescue_damage_replays']==23040
    assert a['legacy_unique_image_counts_and_all8cells_bitexact'] and a['primary_bootstrap_integer_scalar_replayed']
    for p,h in reg['source_hashes'].items():assert sha(Path(p))==h,p
    assert sha(run/'scores.npz')==read(run/'scores_frozen_before_correctness_join.json')['sha256']
    replay=read(run/'original_source_replay.json');smoke=read(run/'gpu_smoke.json')
    assert replay['status']==smoke['status']=='passed' and len(replay['rows'])==4
    assert len(smoke['all_three_conditions'])==7 and smoke['baseline_first10features_bitexact']
    for c in cfg['source']['conditions']:
        rec=read(run/f'source_{c}_record.json')
        assert rec['successful_optimizer_steps_range']==[512,512] and rec['student_raw_gain']==8
        assert rec['frozen_parameters_exact'] and rec['merged_feature_bitexact'] and rec['deployment_base_parameters_bitexact']
        assert not rec['output_row_L2_normalization'] and rec['teacher_loss_applied']==(c!=L)
        for n,h in rec['output_hashes'].items():assert sha(run/n)==h
    parent=ROOT/cfg['parent_run'];ev=ROOT/cfg['evaluation_run'];ps_parent=ROOT/read(parent/'registration.json')['config']['parent_run']
    names=list(read(parent/'analysis.json')['summary']['uniform']['focal']['correct'])+cfg['source']['conditions']
    assert len(names)==17
    cache={}
    for r in [ev,ps_parent,parent,run]:
        with np.load(r/'scores.npz') as z:
            for n in z.files:assert n not in cache;cache[n]=z[n].argmax(1)
    tasks=read(ev/'tasks.json');accounts={};cohorts={};checked=0
    for mode in ['uniform','similar']:
        preds=[];truth=[]
        for t in tasks:
            if t['mode']!=mode:continue
            f=t['focal_local'];sl=slice(224*f,224*(f+1))
            preds.append(np.array([cache[t['task_id']+'__'+mode+'__'+n][sl] for n in names]))
            truth.append(np.full(224,f))
        pred=np.concatenate(preds,1);y=np.concatenate(truth)
        accounts[mode]=independent_account(pred,y,names,PAIRS)
        assert accounts[mode]==a['summary'][mode]['paired_focal'];checked+=len(y)
        total=delta=0
        for i,yy in enumerate(y.tolist()):
            if int(pred[names.index('baseline'),i])!=yy and int(pred[names.index(L),i])!=yy and int(pred[names.index('Qwen'),i])==yy:
                total+=1;delta+=int(pred[names.index(K),i]==yy)-int(pred[names.index(P),i]==yy)
        cohorts[mode]=dict(n=total,keep_minus_PS_correct=delta)
        cell=a['summary'][mode]['matched_raw_CE_focal']['cells']['B0_L0_T1']
        assert cell['n']==total and cell['correct'][K]-cell['correct'][P]==delta
    primary=a['primary_uniform_focal']['raw_keep_minus_raw_PS_matched_raw_CE_teacher_exclusive_conditional_accuracy']
    assert primary['allocations']==cohorts['uniform']['n']
    if primary['allocations']:
        assert abs(primary['mean_pp']-100*cohorts['uniform']['keep_minus_PS_correct']/primary['allocations'])<1e-12
    with np.load(run/'seen_comparison_scores.npz') as z:seen=np.array([z[n].reshape(-1,5) for n in names])
    truth=np.tile(np.arange(5).repeat(5),512)
    accounts['seen']=independent_account(seen.argmax(-1),truth,names,PAIRS)
    assert accounts['seen']==a['seen_training_comparisons']['paired_repair'];checked+=len(truth)
    with np.load(run/'source_acquisition_arrays.npz') as z:q=z['teacher_q'].copy();ps=z['PS_q'].copy()
    wrong=np.flatnonzero(q.argmax(1)!=truth);assert len(wrong)==382
    scalar_acquisition={}
    for n in [L,R,S,P,PS,K,KS,'ce_kd_real','ce_kd_probability_shift','ce_kd_relation_preserving_repair']:
        i=names.index(n);kl=[];binary=[]
        for j in wrong:
            y=int(truth[j]);z=[float(x) for x in seen[i,j]];mean=math.fsum(z)/5;z=[x-mean for x in z]
            scale=8 if n.startswith('raw_') else 4/math.sqrt(math.fsum(x*x for x in z));z=[scale*x for x in z]
            rest=[c for c in range(5) if c!=y];den=math.fsum(q[j,c] for c in rest)
            rr=[float(q[j,c]/den) for c in rest];m=max(z[c] for c in rest)
            lr=m+math.log(math.fsum(math.exp(z[c]-m) for c in rest));m=max(z)
            la=m+math.log(math.fsum(math.exp(x-m) for x in z));A=float(ps[j,y])
            kl.append(math.fsum(rr[k]*(math.log(rr[k])-z[c]+lr) for k,c in enumerate(rest)))
            binary.append(A*(math.log(A)-z[y]+la)+(1-A)*(math.log1p(-A)-lr+la))
        got=dict(original_conditional_KL=math.fsum(kl)/382,corrected_binary_KL=math.fsum(binary)/382)
        ref=a['source_acquisition']['groups']['teacher_wrong']['methods'][n]
        for key,value in got.items():assert abs(value-ref[key])<1e-11,(n,key,value,ref[key])
        scalar_acquisition[n]=got
    for mode in ['uniform','similar']:
        rr=a['historical_correction_retention'][mode]
        for n,d in rr['raw_methods'].items():
            assert d['recovered_old_PS_lost']==d['recovery_also_correct_raw_CE']+d['recovery_beyond_raw_CE']
            assert d['retained_original']+d['new_in_old_cohort']==a['summary'][mode]['focal']['cells']['B0_L0_T1']['correct'][n]
    rows=[]
    for mode in ['uniform','similar']:
        for scope in ['focal','full']:
            s=a['summary'][mode][scope]
            for n,v in s['correct'].items():rows.append(dict(context=mode,scope=scope,method=n,correct=v,
                allocations=s['query_allocations'],accuracy_percent=100*v/s['query_allocations']))
    s=a['seen_training_comparisons']
    for n,v in s['correct'].items():rows.append(dict(context='seen_training',scope='all',method=n,correct=v,
        allocations=s['n_allocations'],accuracy_percent=100*v/s['n_allocations']))
    assert len(rows)==85 and checked==98816
    table=ROOT/'experiments/results/source_raw_score_repair_accuracy_20261025.tsv'
    with table.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    elapsed=time.monotonic()-started;assert elapsed+a['CPU_seconds']<=600
    out=dict(status='completed_and_curated_seven_raw_score_controls',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),primary_uniform_focal=a['primary_uniform_focal'],
        focal_accuracy_percent={m:a['summary'][m]['focal']['accuracy_percent'] for m in ['uniform','similar']},
        matched_raw_CE_teacher_exclusive={m:a['summary'][m]['matched_raw_CE_focal']['cells']['B0_L0_T1'] for m in ['uniform','similar']},
        historical_correction_retention=a['historical_correction_retention'],source_acquisition=a['source_acquisition'],
        seen_training_comparisons=a['seen_training_comparisons'],paired_transitions=accounts,
        independent_scalar_acquisition=scalar_acquisition,independent_scalar_matched_cohort=cohorts,
        independent_scalar_accounted_allocations=checked,
        secondary={m:a['summary'][m]['secondary'] for m in ['uniform','similar']},
        accuracy_table=str(table.relative_to(ROOT)),accuracy_table_sha256=sha(table),curator_sha256=sha(Path(__file__).resolve()),
        resources=dict(GPU_process_seconds=proc['GPU_process_seconds'],registered_GPU_seconds=5400,
            peak_GPU_MiB=proc['peak_observed_GPU_MiB'],peak_host_RSS_bytes=proc['peak_child_RSS_bytes'],
            CPU_analysis_seconds=a['CPU_seconds'],CPU_curation_seconds=elapsed,source_fits=7,new_target_fits=0),
        limits=['Same exposed development classes/images, fixed contexts and one source training seed.',
            'Conditional image-block intervals do not measure training-seed uncertainty or independent confirmation.',
            'The common source score parameterization and source-calibrated gain change CE and KD together; not unique mediation by one normalization derivative.',
            'Historical old-CE cohort corrections are not automatically incremental over the matched raw CE baseline.',
            'No target joint CoOp+LoRA gains, novel KD loss or automatic follow-up established.'],
        new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(run/'curation.json',out);create(ROOT/'experiments/results/source_raw_score_repair_interpretation_20261025.json',out)
    signal.setitimer(signal.ITIMER_REAL,0);print(dict(status=out['status'],primary=out['primary_uniform_focal'],resources=out['resources']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    curate((ROOT/args.run).resolve())
