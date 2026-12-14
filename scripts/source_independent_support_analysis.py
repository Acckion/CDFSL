"""Prespecified independent-pair accuracy, interaction and strong-label contrasts."""
import argparse
import copy
from datetime import datetime,timezone
import os
import resource
import signal
import time
import numpy as np
from source_ce_kl_objective_control import ROOT,read,create,sha,check,timer,unit
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal
from source_support_mean_analysis import pool
from source_independent_support_control import M,X,N,prob

def lp(z):
    z=z-z.max(-1,keepdims=True);return z-np.log(np.exp(z).sum(-1,keepdims=True))
def main(run):
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';reg=check(run,full=True);cfg=reg['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'process.json')['status']=='completed' and read(run/'state.json')['status']=='features_complete'
    parent=ROOT/cfg['parent_run'];bp=ROOT/cfg['binding_run'];ev=ROOT/cfg['evaluation_run'];old=read(parent/'analysis.json');raw=ROOT/read(bp/'registration.json')['config']['parent_run']
    fresh=[M,X,N];oldnames=list(old['summary']['uniform']['focal']['correct']);names=oldnames+fresh;assert len(oldnames)==22 and len(names)==25
    features={};source={}
    for row in read(run/'features_frozen_before_correctness.json')['banks']:
        assert sha(run/row['path'])==row['sha256'];features[row['condition']]=np.load(run/row['path'],mmap_mode='r')
    for n in fresh:
        r=read(run/f'source_{n}_record.json');assert r['steps']==1024 and r['teacher_loss_applied']==(n!=N)
        assert r['frozen_parameters_exact'] and r['merged_feature_bitexact']
        for f,h in r['output_hashes'].items():assert sha(run/f)==h
        with np.load(run/f'source_{n}_features.npz') as z:source[n]=z['train'].copy()
    tasks=read(ev/'tasks.json');scores={};solutions=0;error=0.
    for t in tasks:
        for n in fresh:
            v=task_numpy(features[n][t['rows']]);w=primal(features[n][t['rows']]);solutions+=1
            np.testing.assert_allclose(v,w,atol=1e-9,rtol=0);np.testing.assert_array_equal(v.argmax(1),w.argmax(1));error=max(error,float(abs(v-w).max()))
            scores[t['task_id']+'__'+t['mode']+'__'+n]=v
    np.savez_compressed(run/'scores.npz',**scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'scores.npz'),arrays=1152,independent_primal_solutions=1152))
    with np.load(parent/'per_unique_query_image_counts.npz') as z:
        counts=np.zeros((2,16,224,25),dtype=np.int16);counts[:,:,:,:22]=z['correct']
        membership=z['cell_membership'].copy();cell=np.zeros((2,16,224,8,25),dtype=np.int16);cell[:,:,:,:,:22]=z['cell_correct']
    previous={(t['task_id'],t['mode']):t for t in old['rows']};rows=[];focal_good={k:[] for k in ['uniform','similar']};cohorts={k:[] for k in focal_good};oldR={k:[] for k in focal_good};focal_ids={k:[] for k in focal_good};teacher_good=[]
    truth=np.arange(5).repeat(224)
    with np.load(ev/'scores.npz') as base,np.load(raw/'scores.npz') as rawscore:
        for t in tasks:
            prefix=t['task_id']+'__'+t['mode']+'__';f=t['focal_local'];sl=slice(224*f,224*(f+1));mi=['uniform','similar'].index(t['mode'])
            b=base[prefix+'baseline'].argmax(1)==truth;q=base[prefix+'Qwen'].argmax(1)==truth;l=rawscore[prefix+'raw_ce_labels'].argmax(1)==truth
            rr=rawscore[prefix+'raw_ce_kd_real'].argmax(1)==truth;good=np.array([scores[prefix+n].argmax(1)==truth for n in fresh]);row=copy.deepcopy(previous[t['task_id'],t['mode']])
            ci=4*b.astype(int)+2*l.astype(int)+q.astype(int)
            for scope,selector in [('focal',np.arange(224*f,224*(f+1))),('full',np.arange(1120))]:
                dest=row[scope]
                for j,n in enumerate(fresh):
                    dest['correct'][n]=int(good[j,selector].sum());dest['rescues'][n]=int((good[j,selector]&~b[selector]).sum());dest['damage'][n]=int((~good[j,selector]&b[selector]).sum())
                for k in range(8):
                    mask=selector[ci[selector]==k];key=f'B{k//4}_L{k//2%2}_T{k%2}';assert len(mask)==dest['cells'][key]['n']
                    for j,n in enumerate(fresh):dest['cells'][key]['correct'][n]=int(good[j,mask].sum())
            g=good[:,sl].T;cl=t['focal_class'];counts[mi,cl,:,22:]+=g
            for k in range(8):cell[mi,cl,:,k,22:]+=(ci[sl]==k)[:,None]&g
            focal_good[t['mode']].append(good[:,sl]);cohorts[t['mode']].append(~b[sl]&~l[sl]&q[sl]);oldR[t['mode']].append(rr[sl]);focal_ids[t['mode']].extend(t['query'][f]);rows.append(row)
            if t['mode']=='uniform':teacher_good.extend(q[sl])
    np.savez_compressed(run/'per_unique_query_image_counts.npz',correct=counts,cell_membership=membership,cell_correct=cell)
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    boot=np.zeros((2,4000,25))
    for cl in range(16):
        for mi in range(2):boot[mi]+=counts[mi,cl][draws[cl]].sum(1)*100/43008
    contrasts=reg['request']['analysis']['primary_uniform_focal'];summary={};primary={};retention={};partitions={};new_good={}
    with np.load(parent/'paired_response_arrays.npz') as z:old_md_xd=z['validation_sA'][:2].argmax(-1)
    for mi,mode in enumerate(['uniform','similar']):
        rr=[r for r in rows if r['mode']==mode];focal=pool([r['focal'] for r in rr],names);full=pool([r['full'] for r in rr],names);comparisons={}
        for contrast in contrasts:
            weights=contrast['weights'];delta=sum(w*boot[mi,:,names.index(n)] for n,w in weights.items());mean=sum(w*focal['accuracy_percent'][n] for n,w in weights.items())
            comparisons[contrast['name']]=dict(mean_pp=mean,weights=weights,conditional_image_CI95=np.quantile(delta,[.025,.975]).tolist())
            if mi==0:primary[contrast['name']]=dict(mean_pp=mean,weights=weights,conditional_image_CI98_75=np.quantile(delta,[.00625,.99375]).tolist())
        summary[mode]=dict(focal=focal,full=full,comparisons=comparisons);good=np.concatenate(focal_good[mode],axis=1);new_good[mode]=good
        cohort=np.concatenate(cohorts[mode]);original=cohort&np.concatenate(oldR[mode])
        retention[mode]=dict(cohort_n=int(cohort.sum()),unique_cohort_images=len(set(np.array(focal_ids[mode])[cohort].tolist())),original_R_correct=int(original.sum()),
            new_students={n:dict(correct=int((cohort&good[j]).sum()),retained_original=int((original&good[j]).sum()),lost_original=int((original&~good[j]).sum()),new_in_cohort=int((cohort&~original&good[j]).sum())) for j,n in enumerate(fresh)})
    assert retention['uniform']['cohort_n']==262 and retention['uniform']['original_R_correct']==74
    y=np.concatenate([np.full(224,t['focal_local']) for t in tasks if t['mode']=='uniform']);old_good=old_md_xd.reshape(2,-1)==y;good=np.concatenate([old_good,new_good['uniform']]);pn=['raw_ce_kd_support_matched','raw_ce_kd_support_crossed']+fresh
    tg=np.array(teacher_good);assert tg.sum()==41719
    for key,mask in [('teacher_correct',tg),('teacher_wrong',~tg)]:partitions[key]=dict(n=int(mask.sum()),correct={n:int((v&mask).sum()) for n,v in zip(pn,good)})
    with np.load(parent/'seen_comparison_scores.npz') as z:seen={n:z[n].copy() for n in oldnames}
    with np.load(run/'source_original_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    for n in fresh:
        values=[]
        for row in schedule['indices']:
            v=task_numpy(source[n][row]);w=primal(source[n][row]);solutions+=1;error=max(error,float(abs(v-w).max()))
            np.testing.assert_allclose(v,w,atol=1e-9,rtol=0);np.testing.assert_array_equal(v.argmax(1),w.argmax(1));values.append(v)
        seen[n]=np.array(values)
    assert solutions==2688;np.savez_compressed(run/'seen_comparison_scores.npz',**seen)
    with np.load(run/'support_target_directions.npz') as z:directions={'Qwen_A':z['original_A'],'Qwen_independent_C':z['independent_C']}
    sy=np.tile(np.arange(5).repeat(5),512);refs={k:prob(4*d.astype(np.float64).reshape(-1,5)) for k,d in directions.items()};acquisition={};source_fit={}
    for n in pn:
        s=seen[n].reshape(-1,5);l=lp(8*s);acquisition[n]={k:dict(common_raw8_full_KL=float((q*(np.log(q)-l)).sum(1).mean()),same_wrong_teacher=int(((s.argmax(1)==q.argmax(1))&(s.argmax(1)!=sy)).sum())) for k,q in refs.items()}
        actual=lp(4*unit(s)) if n==N else l;source_fit[n]=dict(correct=int((s.argmax(1)==sy).sum()),source_A_query_CE_under_actual_training_parameterization=float(-actual[np.arange(12800),sy].mean()))
    output=dict(status='completed_independent_support_controls',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),primary_uniform_focal=primary,
        summary=summary,rows=rows,teacher_exclusive_retention=retention,fixed_teacher_error_partitions=partitions,source_acquisition=acquisition,source_fit=source_fit,
        source_correct_counts={n:int((s.argmax(2)==np.arange(5).repeat(5)).sum()) for n,s in seen.items()},independent_primal_solutions=solutions,max_primal_dual_error=error,
        CPU_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_validation_development=True,source_test_used=False,new_target_fits=0,training_seeds=1,limits=reg['request']['four_part_card']['falsifiers_and_boundaries'],independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(run/'analysis.json',output);signal.setitimer(signal.ITIMER_REAL,0);print(dict(status=output['status'],primary=primary,CPU_seconds=output['CPU_seconds']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();main((ROOT/args.run).resolve())
