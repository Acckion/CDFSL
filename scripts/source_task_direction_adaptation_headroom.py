"""Post-hoc paired adaptation accounting,conditioning both frozen decisions.

Tests the arithmetic headroom explanation,not a causal optimization mechanism.
No new fits,features,hyperparameters or outcome-based method choices.
"""
import argparse
from datetime import datetime,timezone
import itertools
import os
from pathlib import Path
import sys
import time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha,timer

ARMS=['labels','teacher','within_class_shuffle']

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','analyze']);p.add_argument('--run',required=True);a=p.parse_args();run=(ROOT/a.run).resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    regpath=run/'adaptation_headroom_registration.json'
    if a.mode=='register':
        assert not regpath.exists()
        files=[Path(__file__),run/'analysis.json',run/'analysis_predictions.npz',run/'audit.json',run/'canonical_recovery_audit.json',run/'tasks.json',run/'completed_research_unit_receipt.json']
        write(regpath,dict(status='registered_after_aggregate_outcomes_before_cross_arm_headroom_accounting',UTC=datetime.now(timezone.utc).isoformat(),
            question='Can smaller headroom from improved frozen predictions alone explain the lower net adaptation gain,or does a gap remain on images with identical initial correctness?',
            design='All3source arms versus native,all16patterns(initial native frozen S0,initial arm frozen S1,final native visual ridge V0,final arm visual ridge V1),all4domains and pooled. Also retain final native/arm text comparison as secondary;no selected subgroup.',
            input_hashes={str(p):sha(p) for p in files},command=[sys.executable,*sys.argv],
            falsifier='If all deficit is confined to differing initial states,initial decision composition remains sufficient. A deficit within common initial-correctness states rules out a pure count-of-available-errors explanation,but doesnot identify capacity,interference,trajectory or feature destruction.',
            prior_exposure='All80target tasks and aggregate outcomes exposed;posthoc descriptive conditional accounting,not independent confirmation. No new causal claim or hypothesis test.',
            CPU_seconds_cap=120,new_GPU_seconds=0,new_neural_fits=0,new_method_claim=False,goal_complete=False))
        print('Paired initial-state headroom accounting registered.');return
    start=time.monotonic();timer(120);reg=read(regpath)
    for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    assert not (run/'adaptation_headroom.json').exists()
    a0=read(run/'analysis.json');tasks=read(run/'tasks.json');truth=np.repeat(np.arange(5),15)
    with np.load(run/'analysis_predictions.npz') as z:pred={k:z[k].copy() for k in z.files}
    rows=[];keys=[''.join(map(str,b)) for b in itertools.product([0,1],repeat=4)]
    for task in tasks:
        tid=task['task_id'];ns=pred[tid+'__baseline_frozen_ridge']==truth
        nv=pred[tid+'__baseline_joint_ridge']==truth;nj=pred[tid+'__baseline_joint_text']==truth
        for arm in ARMS:
            ss=pred[tid+'__'+arm+'_frozen_ridge']==truth
            sv=pred[tid+'__'+arm+'_joint_ridge']==truth;sj=pred[tid+'__'+arm+'_joint_text']==truth
            patterns={k:0 for k in keys};vector={k:0 for k in keys}
            for i in range(75):patterns[''.join(str(int(x[i])) for x in [ns,ss,nv,sv])]+=1
            for k in keys:
                bits=np.array(list(map(int,k)),bool)
                vector[k]=int(np.all(np.stack([ns,ss,nv,sv],1)==bits,1).sum())
            assert patterns==vector
            cohorts={}
            for x,y in itertools.product([0,1],repeat=2):
                m=(ns==x)&(ss==y)
                cohorts[f'S0{x}_S1{y}']=dict(n=int(m.sum()),native_visual_correct=int((nv&m).sum()),arm_visual_correct=int((sv&m).sum()),
                     visual_gap=int((sv&m).sum()-(nv&m).sum()),native_text_correct=int((nj&m).sum()),arm_text_correct=int((sj&m).sum()),
                     text_gap=int((sj&m).sum()-(nj&m).sum()))
            rows.append(dict(task_id=tid,dataset=task['dataset'],arm=arm,patterns=patterns,cohorts=cohorts))
    def summary(rows):
        out={}
        for arm in ARMS:
            rr=[r for r in rows if r['arm']==arm];pat={k:sum(r['patterns'][k] for r in rr) for k in keys}
            n=sum(pat.values());cohorts={}
            for name in rr[0]['cohorts']:
                cohorts[name]={k:sum(r['cohorts'][name][k] for r in rr) for k in rr[0]['cohorts'][name]}
            marginal={name:sum(v for k,v in pat.items() if k[i]=='1') for i,name in enumerate(['native_frozen','arm_frozen','native_final_visual','arm_final_visual'])}
            gap=marginal['arm_final_visual']-marginal['native_final_visual']
            frozen_gap=marginal['arm_frozen']-marginal['native_frozen']
            adapt_gap=(marginal['arm_final_visual']-marginal['arm_frozen'])-(marginal['native_final_visual']-marginal['native_frozen'])
            assert frozen_gap+adapt_gap==gap==sum(v['visual_gap'] for v in cohorts.values())
            common=cohorts['S00_S10']['visual_gap']+cohorts['S01_S11']['visual_gap']
            different=cohorts['S00_S11']['visual_gap']+cohorts['S01_S10']['visual_gap']
            assert common+different==gap
            out[arm]=dict(nquery=n,marginals=marginal,patterns=pat,cohorts=cohorts,
                visual_gap=gap,initial_frozen_gap=frozen_gap,adaptation_net_gain_difference=adapt_gap,
                visual_gap_with_common_initial_correctness=common,visual_gap_with_different_initial_correctness=different)
        return out
    pooled=summary(rows);domains={d:summary([r for r in rows if r['dataset']==d]) for d in a0['config']['datasets']}
    for arm,v in pooled.items():
        assert v['marginals']['native_frozen']==a0['target_counts']['baseline_frozen_ridge']
        assert v['marginals']['arm_frozen']==a0['target_counts'][arm+'_frozen_ridge']
        assert v['marginals']['native_final_visual']==a0['target_counts']['baseline_joint_ridge']
        assert v['marginals']['arm_final_visual']==a0['target_counts'][arm+'_joint_ridge']
        assert sum(c['text_gap'] for c in v['cohorts'].values())==a0['target_counts'][arm+'_joint_text']-a0['target_counts']['baseline_joint_text']
        for m in v['marginals']:assert sum(x[arm]['marginals'][m] for x in domains.values())==v['marginals'][m]
    result=dict(status='completed_scalar_vector_and_all_legacy_marginals_reconciled',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
          pooled=pooled,by_dataset=domains,rows=rows,bit_order=['native_frozen','arm_frozen','native_final_visual','arm_final_visual'],
          registration_sha256=sha(regpath),CPU_seconds=time.monotonic()-start,new_GPU_seconds=0,new_neural_fits=0,
          boundary='Posthoc endpoint-conditioned descriptive accounting. Equal frozen correctness isnot equal features,margins or difficulty,nor a causal intervention. Not a proof of irreversible information loss or unlearnability. All tasks exposed.',
          primary_contrasts_changed=False,new_method_claim=False,independent_confirmation=False,goal_complete=False)
    write(run/'adaptation_headroom.json',result)
    write(ROOT/'experiments/results/source_task_direction_adaptation_headroom_20261024.json',{k:v for k,v in result.items() if k!='rows'})
    print({'status':result['status'],'teacher':pooled['teacher'],'CPU_seconds':result['CPU_seconds']})

if __name__=='__main__':main()
