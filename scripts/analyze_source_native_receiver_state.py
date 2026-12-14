"""Source-only outcome accounting after all fixed predictions have been saved."""
from datetime import datetime, timezone
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer

RECEIVERS=['ridge','initial','joint']; MODELS=['C_class','X_class']


def outcome(a,b,y):
    changed=a!=b
    return dict(n=len(y),baseline_correct=int((a==y).sum()),fusion_correct=int((b==y).sum()),
        changed=int(changed.sum()),rescues=int(((a!=y)&(b==y)).sum()),
        breaks=int(((a==y)&changed).sum()),both_wrong=int(((a!=y)&(b!=y)&changed).sum()))


def count_task(task,bank):
    key=task['task_id'];y=np.arange(25)//5;tp=bank[key+'__teacher'][25:]
    r=dict(task_id=key,mode=task['mode'],focal_class=task['focal_class'],teacher_correct=int((tp.argmax(1)==y).sum()),receivers={})
    for receiver in RECEIVERS:
        stem=key+'__'+receiver;a=bank[stem+'__A'][25:];b=bank[stem+'__B'][25:];use=a!=b
        z=outcome(a,b,y);z['methods']={}
        target=np.where(a==y,0,np.where(b==y,1,2))
        for method in MODELS:
            risk=bank[stem+'__'+method+'__risk'][25:];pred=bank[stem+'__'+method+'__decision'][25:]
            accepted=pred!=a;h=int(((a!=y)&(pred==y)).sum());d=int(((a==y)&accepted).sum())
            score=((risk-np.eye(3)[target])**2).sum(1);nll=-np.log(np.maximum(risk[np.arange(25),target],1e-15))
            m=dict(correct=int((pred==y).sum()),accepted=int(accepted.sum()),rescues=h,breaks=d,
                random_same_count_expected_net=float(accepted.sum()*(z['rescues']-z['breaks'])/use.sum()) if use.any() else 0.,
                changed_Brier_sum=float(score[use].sum()),changed_NLL_sum=float(nll[use].sum()),
                predicted_changed_net_sum=float((risk[:,1]-risk[:,0])[use].sum()),actual_changed_net=z['rescues']-z['breaks'],
                changed_Awrong_sum=float((1-risk[:,0])[use].sum()),actual_changed_Awrong=int(((a!=y)&use).sum()))
            z['methods'][method]=m
        r['receivers'][receiver]=z
    r['transitions']={}
    for old,new in [('ridge','initial'),('initial','joint')]:
        aa=bank[key+'__'+old+'__A'][25:];ab=bank[key+'__'+old+'__B'][25:]
        ba=bank[key+'__'+new+'__A'][25:];bb=bank[key+'__'+new+'__B'][25:]
        ca=aa!=ab;cb=ba!=bb;same=ca&cb&(aa==ba)&(ab==bb)
        def category(a,b):return np.where(a==b,0,np.where(a==y,2,np.where(b==y,1,3)))
        mat=np.zeros((4,4),int);np.add.at(mat,(category(aa,ab),category(ba,bb)),1)
        row=dict(n=25,category_order=['unchanged','rescue','break','changed_both_wrong'],transition_matrix=mat.tolist(),
            initial_wrong_new_correct=int(((aa!=y)&(ba==y)).sum()),initial_correct_new_wrong=int(((aa==y)&(ba!=y)).sum()),
            both_changed=int((ca&cb).sum()),old_only_changed=int((ca&~cb).sum()),new_only_changed=int((~ca&cb).sum()),
            same_ordered_changed_pair=int(same.sum()),different_ordered_pair_among_union=int(((ca|cb)&~same).sum()),methods={})
        for method in MODELS:
            p0=bank[key+'__'+old+'__'+method+'__risk'][25:];p1=bank[key+'__'+new+'__'+method+'__risk'][25:]
            target=np.where(aa==y,0,np.where(ab==y,1,2));truth=np.eye(3)[target]
            row['methods'][method]=dict(same_pair_Brier_old_sum=float(((p0-truth)**2).sum(1)[same].sum()),
                same_pair_Brier_new_sum=float(((p1-truth)**2).sum(1)[same].sum()),
                same_pair_target_invariant=True,
                old_accepted_same_pair=int(((p0[:,1]>p0[:,0])&same).sum()),new_accepted_same_pair=int(((p1[:,1]>p1[:,0])&same).sum()))
        r['transitions'][old+'_to_'+new]=row
    return r


def aggregate(rows):
    result={}
    for mode in ['all','uniform','similar']:
        rr=rows if mode=='all' else [r for r in rows if r['mode']==mode];n=25*len(rr)
        item=dict(tasks=len(rr),n=n,teacher_correct=sum(r['teacher_correct'] for r in rr),receivers={},transitions={})
        for receiver in RECEIVERS:
            z={k:sum(r['receivers'][receiver][k] for r in rr) for k in ['baseline_correct','fusion_correct','changed','rescues','breaks','both_wrong']}
            z.update(baseline_accuracy=100*z['baseline_correct']/n,fusion_accuracy=100*z['fusion_correct']/n,
                     fusion_gain_pp=100*(z['rescues']-z['breaks'])/n,methods={})
            for method in MODELS:
                fields=list(rr[0]['receivers'][receiver]['methods'][method])
                m={k:sum(r['receivers'][receiver]['methods'][method][k] for r in rr) for k in fields}
                m.update(accuracy=100*m['correct']/n,gain_vs_native_pp=100*(m['rescues']-m['breaks'])/n,
                    gain_vs_fusion_pp=100*(m['correct']-z['fusion_correct'])/n,
                    random_excess_correct=m['rescues']-m['breaks']-m['random_same_count_expected_net'],
                    changed_Brier=m['changed_Brier_sum']/z['changed'] if z['changed'] else None,
                    changed_NLL=m['changed_NLL_sum']/z['changed'] if z['changed'] else None,
                    predicted_changed_net_rate=m['predicted_changed_net_sum']/z['changed'] if z['changed'] else None,
                    actual_changed_net_rate=m['actual_changed_net']/z['changed'] if z['changed'] else None)
                z['methods'][method]=m
            item['receivers'][receiver]=z
        for contrast in ['ridge_to_initial','initial_to_joint']:
            cc=[r['transitions'][contrast] for r in rr];a={}
            for k in ['initial_wrong_new_correct','initial_correct_new_wrong','both_changed','old_only_changed','new_only_changed','same_ordered_changed_pair','different_ordered_pair_among_union']:
                a[k]=sum(c[k] for c in cc)
            a['transition_matrix']=np.sum([c['transition_matrix'] for c in cc],0).tolist();a['methods']={}
            for method in MODELS:
                mm={k:sum(c['methods'][method][k] for c in cc) for k in ['same_pair_Brier_old_sum','same_pair_Brier_new_sum','old_accepted_same_pair','new_accepted_same_pair']}
                den=a['same_ordered_changed_pair'];mm['same_pair_Brier_new_minus_old']=(mm['same_pair_Brier_new_sum']-mm['same_pair_Brier_old_sum'])/den if den else None
                a['methods'][method]=mm
            item['transitions'][contrast]=a
        result[mode]=item
    return result


def contrasts(rows):
    rng=np.random.default_rng(20261023);draws=rng.integers(0,16,(4000,16));out={}
    for mode in ['all','uniform','similar']:
        rr=rows if mode=='all' else [r for r in rows if r['mode']==mode];z={}
        for old,new in [('ridge','initial'),('initial','joint')]:
            for quantity in ['baseline_correct','fusion_correct','X_correct','X_minus_fusion','fusion_net','X_Brier_sum']:
                values=[]
                for focal in range(16):
                    dif=[]
                    for r in rr:
                        if r['focal_class']!=focal:continue
                        def f(receiver):
                            x=r['receivers'][receiver]
                            if quantity in ['baseline_correct','fusion_correct']:return x[quantity]
                            if quantity=='X_correct':return x['methods']['X_class']['correct']
                            if quantity=='X_minus_fusion':return x['methods']['X_class']['correct']-x['fusion_correct']
                            if quantity=='fusion_net':return x['rescues']-x['breaks']
                            return x['methods']['X_class']['changed_Brier_sum']
                        dif.append(f(new)-f(old))
                    values.append(np.mean(dif))
                values=np.array(values);scale=1 if quantity=='X_Brier_sum' else 100/25
                z[old+'_to_'+new+'__'+quantity]=dict(mean=float(values.mean()*scale),
                    descriptive_CI95=np.quantile(values[draws].mean(1)*scale,[.025,.975]).tolist(),
                    units='summed_conditional_Brier_per_task_not_matched_denominators' if quantity=='X_Brier_sum' else 'percentage_points')
        out[mode]=z
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';start=time.monotonic();timer(120)
    reg=read(run/'registration.json');marker=read(run/'predictions_frozen_before_source_query_recount.json')
    assert marker['predictions_sha256']==sha(run/'predictions.npz') and marker['rows_sha256']==sha(run/'prediction_rows.json')
    write(run/'analysis_registration.json',dict(command=[sys.executable,*sys.argv],UTC=datetime.now(timezone.utc).isoformat(),
        analysis_source_sha256=sha(__file__),frozen_config_sha256=sha(ROOT/'experiments/configs/source_native_receiver_state.json'),
        predictions_sha256=sha(run/'predictions.npz'),target_outcomes_read=False,new_fits=0))
    shutil.copy2(__file__,run/'source'/Path(__file__).name)
    with np.load(run/'predictions.npz') as z:bank={k:z[k] for k in z.files}
    rows=[count_task(t,bank) for t in read(run/'tasks.json')];agg=aggregate(rows)
    summary=dict(status='completed_pending_independent_audit',aggregate=agg,episodes=rows,contrasts=contrasts(rows),
        protocol=reg['config'],resources=dict(GPU_seconds=0,CPU_analysis_seconds=time.monotonic()-start,new_risk_fits=0),
        target_outcomes_read=False,source_development=True,confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',summary);signal_module=__import__('signal');signal_module.setitimer(signal_module.ITIMER_REAL,0)
    print({r:{k:z[k] for k in ['baseline_correct','fusion_correct','changed','rescues','breaks']} for r,z in agg['all']['receivers'].items()})
    print({r:{k:z['methods']['X_class'][k] for k in ['correct','accepted','changed_Brier','gain_vs_fusion_pp']} for r,z in agg['all']['receivers'].items()})


if __name__=='__main__':main()
