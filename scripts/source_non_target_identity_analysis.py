"""Fixed primary class-assignment contrast and separate acquisition/error accounting."""
import argparse
import copy
from datetime import datetime,timezone
import os
import resource
import signal
import time
import numpy as np
from source_ce_kl_objective_control import ROOT,read,create,sha,check,timer
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal
from source_support_mean_analysis import pool
from source_non_target_identity_control import X,P,probabilities


def lp(z):
    z=z-z.max(-1,keepdims=True);return z-np.log(np.exp(z).sum(-1,keepdims=True))


def main(run):
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    reg=check(run,full=True);cfg=reg['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'process.json')['status']=='completed' and read(run/'state.json')['status']=='features_complete'
    parent=ROOT/cfg['parent_run'];ev=ROOT/cfg['evaluation_run'];bp=ROOT/cfg['binding_run'];raw=ROOT/read(bp/'registration.json')['config']['parent_run']
    old=read(parent/'analysis.json');oldnames=list(old['summary']['uniform']['focal']['correct']);names=oldnames+[P];assert len(names)==26
    rec=read(run/f'source_{P}_record.json');assert rec['successful_optimizer_steps_range']==[1024,1024]
    assert rec['frozen_parameters_exact'] and rec['merged_feature_bitexact'] and rec['student_raw_gain']==8
    for f,h in rec['output_hashes'].items():assert sha(run/f)==h
    row=read(run/'features_frozen_before_correctness.json')['banks'][0];assert row['condition']==P and sha(run/row['path'])==row['sha256']
    feature=np.load(run/row['path'],mmap_mode='r')
    with np.load(run/f'source_{P}_features.npz') as z:train=z['train'].copy()
    tasks=read(ev/'tasks.json');scores={};solutions=0;error=0.
    for t in tasks:
        v=task_numpy(feature[t['rows']]);w=primal(feature[t['rows']]);solutions+=1
        np.testing.assert_allclose(v,w,atol=1e-9,rtol=0);np.testing.assert_array_equal(v.argmax(1),w.argmax(1));error=max(error,float(abs(v-w).max()))
        scores[t['task_id']+'__'+t['mode']+'__'+P]=v
    np.savez_compressed(run/'scores.npz',**scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'scores.npz'),arrays=384,independent_SVD_heads=384,query_outcomes_previously_exposed=True))
    with np.load(parent/'per_unique_query_image_counts.npz') as z:
        counts=np.zeros((2,16,224,26),dtype=np.int16);counts[:,:,:,:25]=z['correct'];membership=z['cell_membership'].copy()
        cell=np.zeros((2,16,224,8,26),dtype=np.int16);cell[:,:,:,:,:25]=z['cell_correct']
    previous={(t['task_id'],t['mode']):t for t in old['rows']};rows=[];truth=np.arange(5).repeat(224)
    retention={m:dict(cohort_n=0,original_R_correct=0,correct=0,retained_original=0,lost_original=0,new_in_cohort=0) for m in ['uniform','similar']}
    with np.load(ev/'scores.npz') as base,np.load(raw/'scores.npz') as rs:
        for t in tasks:
            prefix=t['task_id']+'__'+t['mode']+'__';f=t['focal_local'];sl=slice(224*f,224*(f+1));mi=['uniform','similar'].index(t['mode'])
            b=base[prefix+'baseline'].argmax(1)==truth;q=base[prefix+'Qwen'].argmax(1)==truth
            l=rs[prefix+'raw_ce_labels'].argmax(1)==truth;rr=rs[prefix+'raw_ce_kd_real'].argmax(1)==truth
            g=scores[prefix+P].argmax(1)==truth;ci=4*b.astype(int)+2*l.astype(int)+q.astype(int);r=copy.deepcopy(previous[t['task_id'],t['mode']])
            for scope,idx in [('focal',np.arange(224*f,224*(f+1))),('full',np.arange(1120))]:
                dest=r[scope];dest['correct'][P]=int(g[idx].sum());dest['rescues'][P]=int((g[idx]&~b[idx]).sum());dest['damage'][P]=int((~g[idx]&b[idx]).sum())
                for k in range(8):
                    mask=idx[ci[idx]==k];key=f'B{k//4}_L{k//2%2}_T{k%2}';assert len(mask)==dest['cells'][key]['n'];dest['cells'][key]['correct'][P]=int(g[mask].sum())
            counts[mi,t['focal_class'],:,25]+=g[sl]
            for k in range(8):cell[mi,t['focal_class'],:,k,25]+=(ci[sl]==k)&g[sl]
            cohort=(~b&~l&q)[sl];original=cohort&rr[sl];dest=retention[t['mode']]
            for key,value in dict(cohort_n=cohort,original_R_correct=original,correct=cohort&g[sl],retained_original=original&g[sl],lost_original=original&~g[sl],new_in_cohort=cohort&~original&g[sl]).items():dest[key]+=int(value.sum())
            rows.append(r)
    assert retention['uniform']['cohort_n']==262 and retention['uniform']['original_R_correct']==74
    np.savez_compressed(run/'per_unique_query_image_counts.npz',correct=counts,cell_membership=membership,cell_correct=cell)
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws']
    boot=np.zeros((2,4000,26))
    for cl in range(16):
        for mi in range(2):boot[mi]+=counts[mi,cl][draws[cl]].sum(1)*100/43008
    comparisons={'real_independent_crossed_minus_permuted_non_target':{X:1,P:-1},'permuted_minus_normalized_labels':{P:1,'ce_independent_labels':-1}}
    summary={}
    for mi,mode in enumerate(['uniform','similar']):
        rr=[r for r in rows if r['mode']==mode];focal=pool([r['focal'] for r in rr],names);full=pool([r['full'] for r in rr],names);contrasts={}
        for key,weights in comparisons.items():
            d=sum(w*boot[mi,:,names.index(n)] for n,w in weights.items());mean=sum(w*focal['accuracy_percent'][n] for n,w in weights.items())
            contrasts[key]=dict(mean_pp=mean,weights=weights,conditional_image_CI95=np.quantile(d,[.025,.975]).tolist())
        summary[mode]=dict(focal=focal,full=full,comparisons=contrasts)
    partitions={}
    cells=summary['uniform']['focal']['cells']
    for label,last in [('teacher_correct','1'),('teacher_wrong','0')]:
        keys=[k for k in cells if k[-1]==last];partitions[label]=dict(n=sum(cells[k]['n'] for k in keys),correct={n:sum(cells[k]['correct'][n] for k in keys) for n in names})
    assert partitions['teacher_wrong']['n']==1289
    with np.load(run/'source_original_schedule.npz') as z:assign=z['indices']
    seen=[]
    for indices in assign:
        v=task_numpy(train[indices]);w=primal(train[indices]);solutions+=1
        np.testing.assert_allclose(v,w,atol=1e-9,rtol=0);error=max(error,float(abs(v-w).max()));seen.append(v)
    assert solutions==896;seen=np.array(seen);np.save(run/'source_A_scores.npy',seen)
    with np.load(run/'non_target_assignments.npz') as z:
        positions=2*np.arange(512)+(z['frames'].reshape(512,2)!=0).argmin(1)
        assert np.array_equal(z['frames'][positions],np.zeros(512))
        refs={'real_crossed_for_student_A':probabilities(z['original_directions'][positions]),'permuted_crossed_for_student_A':probabilities(z['permuted_directions'][positions])}
    sy=np.tile(np.arange(5).repeat(5),512);acquisition={}
    with np.load(parent/'seen_comparison_scores.npz') as z:source_banks={n:z[n] for n in [X,'raw_ce_kd_independent_matched','ce_independent_labels']}
    source_banks[P]=seen
    for n,s in source_banks.items():
        logits=8*s.reshape(-1,5);logp=lp(logits);acquisition[n]=dict(source_A_correct=int((s.argmax(-1).reshape(-1)==sy).sum()),references={})
        for key,qq in refs.items():
            q=qq.reshape(-1,5);acquisition[n]['references'][key]=dict(full_KL=float((q*(np.log(q)-logp)).sum(1).mean()),same_wrong_teacher=int(((s.argmax(-1).reshape(-1)==q.argmax(-1))&(q.argmax(-1)!=sy)).sum()))
    output=dict(status='completed_source_non_target_identity_control',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        primary_uniform_focal=summary['uniform']['comparisons'][reg['request']['analysis']['primary']],summary=summary,rows=rows,
        teacher_exclusive_retention=retention,fixed_teacher_error_partitions=partitions,source_A_acquisition=acquisition,
        source_acquisition_probe='Common8rawscores for allbanks;not the normalizedlabel actual4unit training objective.',
        independent_SVD_heads=solutions,max_primal_dual_error=error,source_A_scores_sha256=sha(run/'source_A_scores.npy'),
        CPU_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        limits=reg['request']['four_part_card']['falsifiers_and_boundaries'],independent_confirmation=False,new_method_claim=False,new_target_fits=0,goal_complete=False)
    create(run/'analysis.json',output);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=output['status'],primary=output['primary_uniform_focal'],CPU_seconds=output['CPU_seconds']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();main((ROOT/args.run).resolve())
