"""Same-function held-support/query and fixed-query native4/native5 accounting."""
from pathlib import Path
import os,shutil,sys,time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from teacher_reference_span import unit_logit,probability,hwm
from native_receiver_context import metrics,aggregate


def gain(r):return 100*(r['methods']['point_fusion']['correct']-r['base_correct'])/r['n']


def main():
    start=time.monotonic();timer(120);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    run=ROOT/sys.argv[1];state=read(run/'state.json');assert state['status']=='completed' and state['completed']==40
    cfg=read(run/'registration.json')['config'];nr=ROOT/cfg['native_fold_run'];ob=ROOT/cfg['score_run'];old=ROOT/cfg['readout_run'];ctx=ROOT/cfg['receiver_context_run']
    tasks=read(nr/'tasks.json');records=read(run/'records.json');profiles=read(ctx/'support_profiles.json')
    inputs=[nr/'tasks.json',ob/'profiles_and_scores.npz',old/'predictions.npz',ctx/'support_profiles.json',run/'records.json',run/'state.json']
    inputs.extend(run/r['output'] for r in records);pins={str(p):sha(p) for p in inputs}
    shutil.copy2(Path(__file__),run/'analysis_source.py')
    write(run/'analysis_registration.json',dict(command=[sys.executable,*sys.argv],source_sha256=sha(Path(__file__)),input_hashes=pins,new_fits=0,old_tasks_development=True))
    predictions={};scores={};descs=[]
    with np.load(ob/'profiles_and_scores.npz') as bank,np.load(old/'predictions.npz') as prior:
        for t in tasks:
            tid=t['task_id'];q=np.array(bank[tid+'__teacher_logits'],float);s4=np.zeros((25,5));q4=[]
            for fold in range(5):
                r=next(r for r in records if r['task_id']==tid and r['fold']==fold);p=run/r['output'];assert sha(p)==r['output_sha256']
                with np.load(p) as z:s4[np.arange(5)*5+fold]=z['held_logits'];q4.append(np.array(z['query_logits'],float))
            q4=np.array(q4);n5=np.array(bank[tid+'__native_logits'][25:],float);j=np.arange(25)
            ts=unit_logit(np.log(probability(q[j%5,j])));tq=unit_logit(np.log(probability(q[:,25:])))
            tm=unit_logit(np.log(probability(q[:,25:]).mean(0)))
            scores[tid+'__native4_query']=q4;scores[tid+'__native4_support']=s4
            a=s4.argmax(1);b=(unit_logit(s4)+ts).argmax(1);key=tid+'__support_N4_Tsingle';predictions[key+'__A']=a;predictions[key+'__B']=b
            descs.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],key=key,path='support_N4_Tsingle',n=25))
            for native,n in [('N4',q4),('N5',np.broadcast_to(n5,(5,75,5)))]:
                for teacher,tt in [('Tsingle',tq),('Tmean',np.broadcast_to(tm,(5,75,5)))]:
                    a=n.argmax(-1).reshape(-1);b=(unit_logit(n)+tt).argmax(-1).reshape(-1);key=tid+'__query_'+native+'_'+teacher
                    predictions[key+'__A']=a;predictions[key+'__B']=b
                    descs.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],key=key,path='query_'+native+'_'+teacher,n=375))
                    if native=='N5':
                        pk=tid+'__target_joint__'+('single_head_expectation' if teacher=='Tsingle' else 'probability_mean')
                        expected_a=prior[pk+'__A'];expected_b=prior[pk+'__B']
                        if teacher=='Tmean':expected_a=np.tile(expected_a,5);expected_b=np.tile(expected_b,5)
                        np.testing.assert_array_equal(a,expected_a);np.testing.assert_array_equal(b,expected_b)
    np.savez_compressed(run/'analysis_predictions.npz',**predictions);np.savez_compressed(run/'native_score_bank.npz',**scores);write(run/'analysis_descriptors.json',descs)
    write(run/'analysis_predictions_frozen_before_truth_join.json',dict(predictions_sha256=sha(run/'analysis_predictions.npz'),new_training_steps=0,old_tasks_development=True))
    rows=[]
    for d in descs:
        yy=np.arange(25)//5 if d['path'].startswith('support') else np.tile(np.arange(75)//15,5)
        m=metrics(predictions[d['key']+'__A'],predictions[d['key']+'__B'],yy,{})
        rows.append(dict(**{k:v for k,v in d.items() if k!='n'},**m))
    episodes=[];classrows=[]
    for t in tasks:
        tid=t['task_id'];rr={r['path']:r for r in rows if r['task_id']==tid};ss=rr['support_N4_Tsingle'];q4s=rr['query_N4_Tsingle'];q5s=rr['query_N5_Tsingle'];q4m=rr['query_N4_Tmean'];q5m=rr['query_N5_Tmean']
        assert ss['base_correct']==profiles[tid]['support_fusion']['native']['base_correct']
        for k in ['rescues','breaks','correct']:assert ss['methods']['point_fusion'][k]==profiles[tid]['support_fusion']['native']['fusion_correct' if k=='correct' else k]
        paths={k:gain(v) for k,v in rr.items()}
        decomp=dict(total_support_to_deployed_gain_delta_pp=paths['query_N5_Tmean']-paths['support_N4_Tsingle'],
            same_N4_single_support_to_query_pp=paths['query_N4_Tsingle']-paths['support_N4_Tsingle'],
            receiver_change_at_single_pp=paths['query_N5_Tsingle']-paths['query_N4_Tsingle'],teacher_change_at_N5_pp=paths['query_N5_Tmean']-paths['query_N5_Tsingle'],
            teacher_change_at_N4_pp=paths['query_N4_Tmean']-paths['query_N4_Tsingle'],receiver_change_at_mean_pp=paths['query_N5_Tmean']-paths['query_N4_Tmean'])
        decomp['query_interaction_pp']=decomp['teacher_change_at_N5_pp']-decomp['teacher_change_at_N4_pp']
        for path in [('same_N4_single_support_to_query_pp','receiver_change_at_single_pp','teacher_change_at_N5_pp'),('same_N4_single_support_to_query_pp','teacher_change_at_N4_pp','receiver_change_at_mean_pp')]:np.testing.assert_allclose(sum(decomp[k] for k in path),decomp['total_support_to_deployed_gain_delta_pp'],atol=1e-12,rtol=0)
        a4=predictions[tid+'__query_N4_Tsingle__A'];a5=predictions[tid+'__query_N5_Tsingle__A'];y=np.tile(np.arange(75)//15,5)
        episodes.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],support_native4_accuracy=ss['base_correct']/25,
            query_native4_accuracy=q4s['base_correct']/375,query_native5_accuracy=q5s['base_correct']/375,fusion_gains_pp=paths,decomposition=decomp,
            receiver_changes=dict(native4_wrong_native5_correct=int(np.sum((a4!=y)&(a5==y))),native4_correct_native5_wrong=int(np.sum((a4==y)&(a5!=y))))))
        for c in range(5):
            ix=np.flatnonzero(y==c);sp=np.arange(c*5,(c+1)*5);sy=np.arange(25)//5
            classrows.append(dict(task_id=tid,dataset=t['dataset'],class_position=c,native4_support_correct=int((predictions[tid+'__support_N4_Tsingle__A'][sp]==c).sum()),
                native4_support_n=5,native4_query_correct=int((a4[ix]==c).sum()),native4_query_head_assignments=75,native5_query_correct=int((a5[ix]==c).sum()),native5_query_head_assignments=75))
    aggs={path:aggregate([r for r in rows if r['path']==path]) for path in ['support_N4_Tsingle','query_N4_Tsingle','query_N4_Tmean','query_N5_Tsingle','query_N5_Tmean']}
    ordered=sorted(episodes,key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']));draw=np.random.default_rng(20261023).integers(0,2,(4000,4,2));draw=(draw+np.arange(4)[None,:,None]*2).reshape(4000,8)
    ci={}
    for readout in ['Tsingle','Tmean']:
        for metric in ['native_accuracy','fusion_gain']:
            vals=[]
            for e in ordered:
                if metric=='native_accuracy':v=100*(e['query_native4_accuracy']-e['query_native5_accuracy'])
                else:v=e['fusion_gains_pp']['query_N4_'+readout]-e['fusion_gains_pp']['query_N5_'+readout]
                vals.append(v)
            vals=np.array(vals);ci[metric+'__'+readout]=dict(native4_minus_native5_pp=float(vals.mean()),descriptive_CI95_pp=np.quantile(vals[draw].mean(1),[.025,.975]).tolist())
    assert pins=={p:sha(Path(p)) for p in pins}
    write(run/'summary.json',dict(status='completed_checked',aggregate=aggs,episodes=episodes,paths=rows,class_records=classrows,contrasts=ci,
        resources=dict(GPU=state,CPU_analysis_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),new_training_steps=0,new_risk_fits=0),
        target_query_labels_for_fitting=False,confirmation=False,new_method_claim=False,goal_complete=False))
    print(str(run.relative_to(ROOT)));print({path:dict(native=a['base_correct']/a['n'],fusion=a['methods']['point_fusion']['correct']/a['n']) for path,a in aggs.items()})
    print(next(e for e in episodes if e['task_id']=='ISIC_ep01'))


if __name__=='__main__':main()
