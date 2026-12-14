"""Independent scalar accounting for the fixed matched-confidence source control."""
import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
from curate_source_probability_shift import ROOT, read, sha, create, independent_account


def curate(run):
    started=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('90s curation cap')))
    signal.alarm(90)
    reg=read(run/'registration.json');cfg=reg['config'];a=read(run/'analysis.json');proc=read(run/'process.json')
    remaining=cfg['budget']['CPU_analysis_seconds']-a['CPU_seconds']
    assert remaining>0
    signal.setitimer(signal.ITIMER_REAL,min(90,remaining))
    assert proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    assert not proc.get('resource_violation') and proc['GPU_process_seconds']<=1800
    assert proc['peak_observed_GPU_MiB']<=2.75*1024 and proc['peak_child_RSS_bytes']<=6*1024**3
    assert a['independent_primal_solutions']==1792 and a['max_primal_dual_error']<1e-9
    assert a['legacy_count_rescue_damage_replays']==18432
    assert a['legacy_unique_image_counts_and_all8cells_bitexact'] and a['primary_bootstrap_integer_scalar_replayed']
    assert read(run/'original_source_replay.json')['status']=='passed' and read(run/'gpu_smoke.json')['status']=='passed'
    for p,h in reg['source_hashes'].items(): assert sha(Path(p))==h,p
    assert sha(run/'scores.npz')==read(run/'scores_frozen_before_correctness_join.json')['sha256']
    ev=ROOT/cfg['evaluation_run'];parent=ROOT/cfg['parent_run'];old=read(parent/'analysis.json')
    conditions=cfg['source']['conditions'];names=list(old['summary']['uniform']['focal']['correct'])+conditions
    assert len(names)==10
    pairs=[(conditions[0],'ce_kd_probability_shift'),(conditions[1],'ce_kd_probability_shift_shuffle'),
        (conditions[0],conditions[1]),(conditions[0],'ce_labels'),(conditions[0],'ce_kd_real')]
    cache={}
    for r in [ev,parent,run]:
        with np.load(r/'scores.npz') as z:
            for k in z.files: assert k not in cache;cache[k]=z[k].argmax(1)
    tasks=read(ev/'tasks.json');checked=0;accounts={}
    for mode in ['uniform','similar']:
        preds=[];truth=[]
        for t in tasks:
            if t['mode']!=mode:continue
            f=t['focal_local'];sl=slice(224*f,224*(f+1))
            preds.append(np.array([cache[t['task_id']+'__'+mode+'__'+m][sl] for m in names]))
            truth.append(np.full(224,f))
        p=np.concatenate(preds,1);y=np.concatenate(truth)
        accounts[mode]=independent_account(p,y,names,pairs)
        assert accounts[mode]==a['summary'][mode]['paired_focal'];checked+=len(y)
    with np.load(run/'seen_comparison_scores.npz') as z:
        seen=np.array([z[m].reshape(-1,5) for m in names])
    truth=np.tile(np.arange(5).repeat(5),512)
    accounts['seen']=independent_account(seen.argmax(-1),truth,names,pairs)
    assert accounts['seen']==a['seen_training_comparisons']['paired_repair'];checked+=len(truth)
    # Independently verify the central source-acquisition endpoint with scalar log-sum-exp.
    with np.load(run/'source_acquisition_arrays.npz') as z:q=z['teacher_q'].copy();ps=z['PS_q'].copy()
    wrong=np.flatnonzero(q.argmax(-1)!=truth);assert len(wrong)==382
    scalar_acquisition={}
    for name in ['ce_kd_probability_shift',conditions[0]]:
        idx=names.index(name);KL=[];binary=[]
        for i in wrong:
            y=int(truth[i]);z=[float(v) for v in seen[idx,i]];mean=math.fsum(z)/5
            z=[v-mean for v in z];norm=math.sqrt(math.fsum(v*v for v in z));z=[4*v/norm for v in z]
            others=[j for j in range(5) if j!=y];den=math.fsum(q[i,j] for j in others)
            r=[float(q[i,j]/den) for j in others];m=max(z[j] for j in others)
            logrest=m+math.log(math.fsum(math.exp(z[j]-m) for j in others))
            KL.append(math.fsum(r[k]*(math.log(r[k])-z[j]+logrest) for k,j in enumerate(others)))
            m=max(z);logall=m+math.log(math.fsum(math.exp(v-m) for v in z));A=float(ps[i,y])
            binary.append(A*(math.log(A)-z[y]+logall)+(1-A)*(math.log1p(-A)-logrest+logall))
        got=dict(original_conditional_KL=math.fsum(KL)/382,corrected_binary_KL=math.fsum(binary)/382)
        ref=a['source_acquisition']['groups']['teacher_wrong']['methods'][name]
        for k,v in got.items():assert abs(v-ref[k])<1e-12,(name,k,v,ref[k])
        scalar_acquisition[name]=got
    rows=[]
    for mode in ['uniform','similar']:
        for scope in ['focal','full']:
            s=a['summary'][mode][scope]
            for m,n in s['correct'].items():rows.append(dict(context=mode,scope=scope,method=m,correct=n,
                allocations=s['query_allocations'],accuracy_percent=100*n/s['query_allocations']))
    s=a['seen_training_comparisons']
    for m,n in s['correct'].items():rows.append(dict(context='seen_training',scope='all',method=m,correct=n,
        allocations=s['n_allocations'],accuracy_percent=100*n/s['n_allocations']))
    assert len(rows)==50 and checked==98816
    table=ROOT/'experiments/results/source_relation_preserving_repair_accuracy_20261025.tsv'
    with table.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    elapsed=time.monotonic()-started;assert elapsed+a['CPU_seconds']<=300
    out=dict(status='completed_and_curated_matched_confidence_relation_control',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),primary_uniform_focal=a['primary_uniform_focal'],
        focal_accuracy_percent={m:a['summary'][m]['focal']['accuracy_percent'] for m in ['uniform','similar']},
        seen_training_accuracy_percent=a['seen_training_comparisons']['accuracy_percent'],
        correction_retention=a['correction_retention'],source_acquisition=a['source_acquisition'],
        paired_transitions=accounts,independent_scalar_acquisition=scalar_acquisition,
        independent_scalar_accounted_allocations=checked,accuracy_table=str(table.relative_to(ROOT)),
        accuracy_table_sha256=sha(table),curator_sha256=sha(Path(__file__).resolve()),
        resources=dict(GPU_process_seconds=proc['GPU_process_seconds'],registered_GPU_seconds=1800,
            peak_GPU_MiB=proc['peak_observed_GPU_MiB'],peak_host_RSS_bytes=proc['peak_child_RSS_bytes'],
            CPU_analysis_seconds=a['CPU_seconds'],CPU_curation_seconds=elapsed,source_fits=2,new_target_fits=0),
        limits=reg['request']['scope']+' Target-distribution matching does not guarantee matched student confidence or independent fit geometry. No new method or full TPRD reproduction.',
        new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(run/'curation.json',out)
    create(ROOT/'experiments/results/source_relation_preserving_repair_interpretation_20261025.json',out)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=out['status'],primary=out['primary_uniform_focal'],resources=out['resources']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    curate((ROOT/a.run).resolve())
