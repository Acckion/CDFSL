"""Audit all finite states and component losses before new outcome accounting."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import math
import time
import numpy as np
import torch
from teacher_head_transport import ROOT,read,write,sha,data,unit_log,counts
from student_evidence_response import softmax
from run_atha_specificity import state_hash
import candidate_partition_intervention as runner


def scalar_parts(z,carrier,mode):
    qt=carrier[:5];qn=carrier[5:10];pair=np.flatnonzero(carrier[10:15]>1.5);other=np.flatnonzero(carrier[10:15]<=1.5)
    qp=qt if mode[0]=='T' else qn;qr=qt if mode[1]=='T' else qn
    zz=np.asarray(z,float);ep=np.exp(zz-zz.max());p=ep/ep.sum()
    def conditional(ids):
        a=(qp if len(ids)==2 else qr)[ids];a=a/a.sum();b=p[ids]/p[ids].sum()
        return sum(float(x)*(math.log(float(x))-math.log(float(y))) for x,y in zip(a,b))
    a=conditional(pair);b=conditional(other);gm=np.array([qr[pair].sum(),qr[other].sum()]);pm=np.array([p[pair].sum(),p[other].sum()])
    mass=sum(float(x)*(math.log(float(x))-math.log(float(y))) for x,y in zip(gm,pm))
    return np.array([qt[pair].sum()*a,qt[other].sum()*b,mass])


def main(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed';runner.legacy.verify(run,m)
    assert all(v['status']=='completed' for v in m['stages'].values())
    gpu_seconds=sum(v['elapsed_seconds'] for v in m['stages'].values());assert gpu_seconds<=cfg['budget']['GPU_total_seconds_including_all_attempts']
    tasks=read(run/'tasks.json');inputs={i['task_id']:i for i in read(run/'inputs.json')};splits=read(run/'splits.json');target=data(run/'targets.npz')
    parent=ROOT/cfg['parent'];source=data(parent/'scores.npz');original=data(parent/'targets.npz')
    rows={stage:[__import__('json').loads(x) for x in (run/(stage+'_conditions.jsonl')).read_text().splitlines()] for stage in ['smoke','replay','full']}
    assert [len(rows[s]) for s in ['smoke','replay','full']]==[6,2,12]
    steps=0;maxloss=0.;frozen={};traces={}
    for stage,rr in rows.items():
        for r in rr:
            tid=r['task_id'];condition=r['condition'];split=splits[tid]
            for key in ['output','adapters','trajectory']:assert sha(run/r[key])==r[key+'_sha256']
            state=torch.load(run/r['adapters'],map_location='cpu',weights_only=True);names=list(state['trained']);assert len(names)==145
            assert state_hash(state['initial'],names)==r['initial_adapters_sha256'] and state_hash(state['trained'],names)==r['trained_adapters_sha256'];del state
            trace=read(run/r['trajectory']);assert len(trace['trajectory'])==r['steps'] and trace['response_weight']==0 and trace['anchor_weight']==1
            assert r['frozen_parameters_exact'] and not r['heldout_E_used_for_adaptation']
            mode='direct_TT_replay' if stage=='replay' else condition
            dispatch=trace['partition_loss_dispatch'];assert dispatch['calls']==3*r['steps'] and dispatch['modes']==[mode]
            assert dispatch['original_training_code_object_unchanged'] and dispatch['global_torch_functional_unmodified']
            for j,line in enumerate(trace['trajectory']):
                assert line['step']==j and line['auxiliary_indices']==split['schedules']['U40'][j] and line['auxiliary_RNG_unchanged']
                assert not set(line['auxiliary_indices'])&set(split['E']);steps+=1
                if stage!='replay':
                    z=np.array(line['auxiliary_logits'])[:,0,:];ii=line['auxiliary_indices'];q=target[tid+'__'+condition][ii].astype(np.float32)
                    value=sum(scalar_parts(v,t,condition).sum() for v,t in zip(z[10:],q[10:]))/15
                    err=abs(float(value)-line['anchor_loss']);maxloss=max(maxloss,err);assert err<2e-5,(tid,condition,j,err)
            if stage=='replay':
                ref=inputs[tid]['controls']['anchor_only'];assert r['trained_adapters_sha256']==ref['trained_hash']
                got=data(run/r['output']);old=data(ref['path'])
                for key in ['original','changed']:np.testing.assert_array_equal(got[key],old[key])
            if stage=='full':
                frozen[tid+'__'+condition]=softmax(data(run/r['output'])['original']);traces[tid,condition]=trace
    assert steps==1412
    for task in tasks:
        tid=task['task_id']
        for c in ['native','teacher','native_rank_teacher_confidence']:frozen[tid+'__'+c]=source[tid+'__'+c]
        frozen[tid+'__TT']=source[tid+'__teacher_reference']
    np.savez_compressed(run/'scores.npz',**frozen)
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),scores_sha256=sha(run/'scores.npz')))
    m['formal_outcomes_opened']=True;m['formal_outcomes_opened_after_prediction_freeze']=True;write(run/'metadata.json',m)
    episodes=[];conditions=['TT','TN','NT','NN','native_rank_teacher_confidence'];accuracy_events=0
    for task in tasks:
        tid=task['task_id'];pn=frozen[tid+'__native'];qt=frozen[tid+'__teacher'];native=pn.argmax(1);pairs=np.argsort(-pn,axis=1,kind='stable')[:,:2]
        gn=unit_log(np.log(pn));teacherfused=(gn+unit_log(np.log(qt))).argmax(1)
        oldstudent=(gn+unit_log(np.log(frozen[tid+'__TT']))).argmax(1)
        for split in ['U40','E']:
            ids=np.array(splits[tid][split]);truth=(ids-25)//15;pair=pairs[ids];nn=native[ids]
            tm=np.log(qt[ids,pair[:,1]])-np.log(qt[ids,pair[:,0]]);ty=pair[np.arange(len(ids)),(tm>1e-12).astype(int)]
            change=ty!=nn;helpful=(ty==truth)&(nn!=truth);harmful=(ty!=truth)&(nn==truth)
            lost=(teacherfused[ids]==truth)&(nn!=truth)&(oldstudent[ids]!=truth)
            row=dict(task_id=tid,dataset=task['dataset'],split=split,n=len(ids),native=counts(nn,truth,nn),
                     teacher_restricted=counts(ty,truth,nn),teacher_fused=counts(teacherfused[ids],truth,nn),
                     teacher_changes=int(change.sum()),helpful_teacher_changes=int(helpful.sum()),harmful_teacher_changes=int(harmful.sum()),
                     old_missing_teacher_fusion_rescues=int(lost.sum()),states={})
            for c in conditions:
                p=frozen[tid+'__'+c][ids];sm=np.log(p[np.arange(len(ids)),pair[:,1]])-np.log(p[np.arange(len(ids)),pair[:,0]])
                sy=pair[np.arange(len(ids)),(sm>1e-12).astype(int)];fused=(gn[ids]+unit_log(np.log(p))).argmax(1)
                # Readout component KL is evaluated on all U/E originals;never fitted there.
                carrier=np.concatenate([qt[ids],pn[ids],np.ones((len(ids),5)),np.ones((len(ids),1))],1)
                for j,pr in enumerate(pair):carrier[j,10+pr]=2
                parts=np.array([scalar_parts(np.log(pp),cc,'TT') for pp,cc in zip(p,carrier)])
                ss=dict(standalone=counts(p.argmax(1),truth,nn),fused=counts(fused,truth,nn),restricted=counts(sy,truth,nn),
                        changes_retained=int((change&(sy==ty)).sum()),helpful_retained=int((helpful&(sy==ty)).sum()),harmful_retained=int((harmful&(sy==ty)).sum()),
                        recovered_old_missing_rescues=int((lost&(fused==truth)).sum()),recovered_old_missing_pair_orders=int((lost&(sy==truth)).sum()),
                        teacher_component_KL=dict(pair=float(parts[:,0].mean()),other=float(parts[:,1].mean()),mass=float(parts[:,2].mean())))
                row['states'][c]=ss;accuracy_events+=3*len(ids)
            episodes.append(row)
    aggregate={}
    for split in ['U40','E']:
        rr=[r for r in episodes if r['split']==split];bank={}
        for c in conditions:
            out={k:{j:sum(r['states'][c][k][j] for r in rr) for j in ['correct','n','rescues','breaks']} for k in ['standalone','fused','restricted']}
            for k in ['changes_retained','helpful_retained','harmful_retained','recovered_old_missing_rescues','recovered_old_missing_pair_orders']:out[k]=sum(r['states'][c][k] for r in rr)
            out['teacher_component_KL']={k:float(np.mean([r['states'][c]['teacher_component_KL'][k] for r in rr])) for k in ['pair','other','mass']};bank[c]=out
        aggregate[split]=bank
    rng=np.random.default_rng(cfg['analysis']['bootstrap_seed']);draw=rng.integers(0,4,(cfg['analysis']['bootstrap_draws'],4))
    def report(v):
        v=np.asarray(v,float);return dict(mean=float(v.mean()),per_dataset={t['dataset']:float(x) for t,x in zip(tasks,v)},descriptive_task_CI95=np.quantile(v[draw].mean(1),[.025,.975]).tolist())
    er=[r for r in episodes if r['split']=='E'];effects={}
    for metric in ['helpful_retained','harmful_retained','changes_retained','fused_correct','standalone_correct']:
        def value(row,c):return row['states'][c][metric.split('_')[0]]['correct'] if metric.endswith('_correct') else row['states'][c][metric]
        effects[metric]={}
        for label,arms in [('pair_effect_with_native_rest',['TN','NN']),('pair_effect_with_teacher_rest',['TT','NT'])]:effects[metric][label]=report([value(r,arms[0])-value(r,arms[1]) for r in er])
        effects[metric]['interaction_teacher_rest_minus_native_rest']=report([(value(r,'TT')-value(r,'NT'))-(value(r,'TN')-value(r,'NN')) for r in er])
    audit=dict(status='passed',actual_tensor_states_checked=20,trajectory_steps_checked=steps,all12formal_fits_complete=True,
               replay_TT_tensor_and300view_outputs_bitexact=True,manual_scalar_auxiliary_loss_max_error=maxloss,
               imported_training_code_objects_preserved=True,all_sources_inputs_states_and_outputs_hashed=True,all_E_excluded=True,classification_events_counted=accuracy_events)
    write(run/'audit.json',audit)
    result=dict(status='completed_audited_pending_independent_execution_audit',run=str(run.relative_to(ROOT)),date=cfg['date'],config=cfg,episodes=episodes,aggregates=aggregate,effects=effects,
                resources=dict(GPU_seconds=gpu_seconds,CPU_analysis_seconds=time.monotonic()-start,new_teacher_forwards=0,new_formal_neural_fits=12),
                confirmation=False,new_method_claim=False,goal_complete=False,audit_sha256=sha(run/'audit.json'))
    write(run/'summary.json',result);m.update(status='completed_analyzed_pending_independent_audit',summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),scores_sha256=sha(run/'scores.npz'));write(run/'metadata.json',m)
    print(__import__('json').dumps(dict(run=result['run'],E=aggregate['E'],effects=effects,resources=result['resources'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args();main(args.run.resolve())
