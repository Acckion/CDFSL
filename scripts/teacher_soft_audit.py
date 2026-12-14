"""Does score information inside hard audit ties predict independent corrections?"""
import argparse
from datetime import datetime,timezone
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
from teacher_reference_span import unit_logit,probability,hwm

CONFIG=ROOT/'experiments/configs/teacher_soft_audit.json'
POLICIES=['hard_priority','brier_tie','shuffle_expected_tie']


def first_min(value,eligible,tolerance):
    best=np.min(value[eligible]);return int(np.flatnonzero(eligible&(value<=best+tolerance))[0])


def select(actions,probs,labels,regions,tolerance):
    choices=np.zeros((10,3),dtype=int);records=[]
    for g in range(10):
        ids=np.flatnonzero(regions==g);n=len(ids)
        if n==0:
            records.append(dict(region=g,n=0,hard_counts=[0]*7,eligible=[True]*7,choices=[0]*3,observed_Brier=[0.]*7,shuffle_expected_Brier=[0.]*7,binding_difference=[0.]*7,hard_informative=0,label_counts=[0]*5));continue
        aa=actions[ids];p=probs[ids];y=labels[ids];correct=aa==y[:,None]
        counts=correct.sum(0);eligible=counts==counts.max();norm=np.sum(p*p,axis=-1).sum(0)
        py=(p*np.eye(5)[y,None,:]).sum(-1).sum(0)
        observed=n+norm-2*py;nc=np.bincount(y,minlength=5);expected=n+norm-2*(p.mean(0)@nc)
        onehot=np.eye(5)[y];cov=((onehot-onehot.mean(0))[:,None,:]*(p-p.mean(0)[None,:,:])).sum((0,2))
        np.testing.assert_allclose(observed-expected,-2*cov,atol=1e-12,rtol=0)
        choices[g]=[int(counts.argmax()),first_min(observed,eligible,tolerance),first_min(expected,eligible,tolerance)]
        assert len(set(counts[choices[g]]))==1
        if np.count_nonzero(nc)==1:np.testing.assert_allclose(observed,expected,atol=1e-12,rtol=0)
        records.append(dict(region=g,n=n,hard_counts=counts.tolist(),eligible=eligible.tolist(),choices=choices[g].tolist(),
            observed_Brier=observed.tolist(),shuffle_expected_Brier=expected.tolist(),binding_difference=(observed-expected).tolist(),
            hard_informative=int((correct!=correct[:,0,None]).any(1).sum()),label_counts=nc.tolist()))
    return choices,records


def action_probabilities(heads,joint):
    n=unit_logit(joint);p=unit_logit(np.log(probability(heads).mean(0)));h=unit_logit(heads)
    scores=np.stack([n+p,n,*[n+x for x in h]],axis=1)
    equal=unit_logit(scores);probs=probability(equal)
    np.testing.assert_array_equal(scores.argmax(-1),equal.argmax(-1))
    return probs,equal.argmax(-1)


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    context=ROOT/cfg['context_run'];src=ROOT/cfg['score_run']
    assert read(context/'audit.json')['status']=='passed' and read(context/'final_integrity_audit.json')['status']=='passed'
    assert read(src/'audit.json')['status']=='passed'
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_soft_audit');run.mkdir();(run/'source').mkdir()
    sources=[Path(__file__),ROOT/'scripts/audit_teacher_soft_audit.py',CONFIG,ROOT/cfg['literature'],ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/teacher_reference_span.py',ROOT/'docs/EXPERIMENT_RULES.md']
    inputs=[context/n for n in ['tasks.json','predictions.npz','summary.json','audit.json','final_integrity_audit.json']]+[src/'scores.npz',src/'registration.json',src/'audit.json']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    write(run/'registration.json',dict(status='registered_before_soft_policy_outcomes',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        source_hashes={str(p):sha(p) for p in sources},input_hashes={str(p):sha(p) for p in inputs},command=[sys.executable,*sys.argv],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        previous_goal_turn='progress: context control and hard-signal sparsity audited',old_development=True,extra_audit_labels=True,query_label_fitting=False))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    # Exact expected permutation score on a three-image toy,not a query-conditioned randomization.
    rng=np.random.default_rng(20261023);pp=probability(rng.normal(size=(3,7,5)));yy=np.array([0,1,2]);toy=pp.argmax(-1)
    _,recs=select(toy,pp,yy,np.zeros(3,dtype=int),cfg['selection']['numeric_tie_absolute_tolerance'])
    enumerated=np.mean([np.sum((pp-np.eye(5)[list(perm),None,:])**2,axis=(0,2)) for perm in itertools.permutations(yy)],axis=0)
    np.testing.assert_allclose(enumerated,recs[0]['shuffle_expected_Brier'],atol=1e-12,rtol=0)
    bank={};tasks=[]
    with np.load(src/'scores.npz') as z,np.load(context/'predictions.npz') as old:
        for t in read(context/'tasks.json'):
            tid=t['task_id'];probs,actions=action_probabilities(z[tid+'__teacher_heads'],z[tid+'__native_logits'])
            np.testing.assert_array_equal(actions,old[tid+'__actions']);regions=old[tid+'__regions'];directions={}
            for direction,start in [('B_to_C',0),('C_to_B',25)]:
                ids=np.arange(start,start+25);choices,records=select(actions[ids],probs[ids],np.repeat(np.arange(5),5),regions[ids],cfg['selection']['numeric_tie_absolute_tolerance'])
                np.testing.assert_array_equal(choices[:,0],t['choices'][direction]['native_pair'])
                directions[direction]=dict(choices=choices.tolist(),audit_regions=records)
                for name,idx in [('heldout',np.arange(25,50) if start==0 else np.arange(25)),('query',np.arange(50,125))]:
                    acts=choices[regions[idx]];pred=actions[idx[:,None],acts]
                    np.testing.assert_array_equal(pred[:,0],old[tid+'__'+direction+'__'+name+'__policies'][:,2])
                    bank[tid+'__'+direction+'__'+name+'__actions']=acts;bank[tid+'__'+direction+'__'+name+'__predictions']=pred
            bank[tid+'__probabilities']=probs;bank[tid+'__hard_actions']=actions;bank[tid+'__regions']=regions
            tasks.append(dict(task_id=tid,dataset=t['dataset'],directions=directions,image_keys=t['image_keys']))
    np.savez_compressed(run/'predictions.npz',**bank);write(run/'tasks.json',tasks)
    write(run/'smoke.json',dict(status='passed',all1000image_action_vectors_replay=True,toy6permutations_expected_score_exact=True,
        hard_eligibility_unchanged=True,original_hard_policy_replayed=True,CPU_only=True))
    write(run/'predictions_frozen_before_outcomes.json',dict(UTC=datetime.now(timezone.utc).isoformat(),predictions_sha256=sha(run/'predictions.npz'),tasks_sha256=sha(run/'tasks.json'),
        CPU_prepare_seconds=time.monotonic()-begin,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_neural_fits=0,new_readout_fits=0,new_visual_forwards=0))
    assert hwm()<cfg['budget']['host_memory_MiB']*1024**2;signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)))


def analyze(run):
    begin=time.monotonic();cfg=read(run/'registration.json')['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    marker=read(run/'predictions_frozen_before_outcomes.json');assert sha(run/'predictions.npz')==marker['predictions_sha256'] and sha(run/'tasks.json')==marker['tasks_sha256']
    tasks=read(run/'tasks.json');rows=[]
    with np.load(run/'predictions.npz') as z:
        for t in tasks:
            tid=t['task_id'];a=z[tid+'__hard_actions'];rr=z[tid+'__regions'];p=z[tid+'__probabilities'];ds={}
            for direction,start in [('B_to_C',0),('C_to_B',25)]:
                reg=t['directions'][direction]['audit_regions'];no_info=np.array([r['hard_informative']==0 for r in reg]);data={}
                for pool,idx in [('heldout',np.arange(25,50) if start==0 else np.arange(25)),('query',np.arange(50,125))]:
                    y=np.repeat(np.arange(5),len(idx)//5);acts=z[tid+'__'+direction+'__'+pool+'__actions'];pred=z[tid+'__'+direction+'__'+pool+'__predictions'];base=pred[:,0]
                    out=dict(n=len(idx),pooled_correct=int((a[idx,0]==y).sum()),native_correct=int((a[idx,1]==y).sum()),policies={})
                    for pi,name in enumerate(POLICIES):
                        q=pred[:,pi];cq=q==y;cb=base==y;hist=np.bincount(acts[:,pi],minlength=7);allcorrect=a[idx]==y[:,None]
                        chosen_prob=p[idx,acts[:,pi]];brier=((chosen_prob-np.eye(5)[y])**2).sum(1)
                        groups={}
                        for label,mask in [('no_hard_information',no_info[rr[idx]]),('other',~no_info[rr[idx]])]:
                            groups[label]=dict(n=int(mask.sum()),correct=int((mask&cq).sum()),base_correct=int((mask&cb).sum()),
                                rescues=int((mask&~cb&cq).sum()),breaks=int((mask&cb&~cq).sum()))
                        out['policies'][name]=dict(correct=int(cq.sum()),rescues=int((~cb&cq).sum()),breaks=int((cb&~cq).sum()),
                            prediction_changes=int((q!=base).sum()),action_changes=int((acts[:,pi]!=acts[:,0]).sum()),
                            Brier_sum=float(brier.sum()),action_histogram=hist.tolist(),
                            matched_random_expected_correct=float(hist@allcorrect.sum(0)/len(idx)),groups=groups)
                    pooled_prob=p[idx,0];out['pooled_Brier_sum']=float(((pooled_prob-np.eye(5)[y])**2).sum())
                    data[pool]=out
                ds[direction]=data
            rows.append(dict(task_id=tid,dataset=t['dataset'],directions=ds))
    aggregate={};statistics={}
    for dataset in cfg['datasets']+['target_all']:
        rr=sorted([r for r in rows if dataset=='target_all' or r['dataset']==dataset],key=lambda r:(cfg['datasets'].index(r['dataset']),r['task_id']))
        aggregate[dataset]={};statistics[dataset]={}
        B=cfg['statistics']['bootstrap_draws'];rng=np.random.default_rng(cfg['statistics']['seed'])
        draws=np.concatenate([rng.integers(2*g,2*g+2,(B,2)) for g in range(4)],1) if dataset=='target_all' else rng.integers(0,2,(B,2))
        tail=cfg['statistics']['alpha']/(2*cfg['statistics']['family_comparisons_per_evaluation_pool'])
        for pool in ['heldout','query']:
            factor=1 if pool=='heldout' else .5;ds=[r['directions'][d][pool] for r in rr for d in ['B_to_C','C_to_B']]
            out={f:factor*sum(v[f] for v in ds) for f in ['n','native_correct','pooled_correct','pooled_Brier_sum']};out['policies']={}
            for name in POLICIES:
                pp=[v['policies'][name] for v in ds]
                out['policies'][name]={f:factor*sum(v[f] for v in pp) for f in ['correct','rescues','breaks','prediction_changes','action_changes','Brier_sum','matched_random_expected_correct']}
                out['policies'][name]['groups']={g:{f:factor*sum(v['groups'][g][f] for v in pp) for f in ['n','correct','base_correct','rescues','breaks']} for g in ['no_hard_information','other']}
            aggregate[dataset][pool]=out
            value=np.array([[factor*sum(r['directions'][d][pool]['n'] for d in ['B_to_C','C_to_B']),*[factor*sum(r['directions'][d][pool]['policies'][name]['correct'] for d in ['B_to_C','C_to_B']) for name in POLICIES],factor*sum(r['directions'][d][pool]['pooled_correct'] for d in ['B_to_C','C_to_B'])] for r in rr])
            boot=value[draws].sum(1);total=value.sum(0);stats={}
            for label,col in [('soft_minus_hard',1),('soft_minus_shuffle_expected',3),('soft_minus_pooled',4)]:
                stats[label]=dict(mean_pp=float((total[2]-total[col])*100/total[0]),family_adjusted_descriptive_CI_pp=np.quantile((boot[:,2]-boot[:,col])*100/boot[:,0],[tail,1-tail]).tolist())
            statistics[dataset][pool]=stats
    write(run/'summary.json',dict(status='completed_pending_audit',aggregate=aggregate,statistics=statistics,episodes=rows,
        GPU_seconds=0,new_neural_fits=0,new_readout_fits=0,new_visual_forwards=0,old_development=True,extra_audit_labels_diagnostic_only=True,query_label_fitting=False,
        CPU_analysis_seconds=time.monotonic()-begin,command=[sys.executable,*sys.argv],new_method_claim=False,goal_complete=False))
    signal.setitimer(signal.ITIMER_REAL,0);print({'aggregate':aggregate['target_all'],'statistics':statistics['target_all']})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','analyze']);p.add_argument('--run');a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if a.stage=='prepare':prepare()
    else:analyze(ROOT/a.run)
