"""Fixed final-step analysis and provenance checks for the decision-information control."""
import argparse
import json
from datetime import datetime,timezone
import time
import numpy as np
import torch
from run_kd_readout_replication import ROOT,read,write,sha
from student_evidence_response import npdata,softmax
from run_atha_specificity import state_hash


def kl(q,p):
    return float(np.mean(np.sum(q*(np.log(q)-np.log(np.maximum(p,1e-300))),-1)))


def main(run):
    begin=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed'
    assert len(m['stages'])==3 and all(s['status']=='completed' for s in m['stages'].values())
    assert sum(s['elapsed_seconds'] for s in m['stages'].values())<=cfg['budget']['GPU_total_seconds_including_all_attempts']
    for f,h in m['source_hashes'].items():assert sha(ROOT/f)==sha(run/'source'/f)==h
    for f,h in m['parent_hashes'].items():assert sha(f)==h
    for f,h in m['artifacts'].items():assert sha(run/f)==h
    targets=npdata(run/'targets.npz');splits=read(run/'splits.json');tasks=read(run/'tasks.json');inputs={r['task_id']:r for r in read(run/'inputs.json')}
    records={stage:[json.loads(s) for s in (run/(stage+'_conditions.jsonl')).read_text().splitlines()] for stage in ['smoke','replay','full']}
    assert [len(records[s]) for s in ['smoke','replay','full']]==[4,2,8]
    # Inspect every trajectory and actual saved tensor state before opening classification labels.
    trajectory_steps=0
    for stage,rows in records.items():
        for r in rows:
            for key in ['output','adapters','trajectory']:assert sha(run/r[key])==r[key+'_sha256']
            ck=torch.load(run/r['adapters'],map_location='cpu',weights_only=True)
            assert len(ck['trained'])==145 and state_hash(ck['initial'],list(ck['trained']))==r['initial_adapters_sha256']
            assert state_hash(ck['trained'],list(ck['trained']))==r['trained_adapters_sha256'];del ck
            trace=read(run/r['trajectory']);assert len(trace['trajectory'])==r['steps']
            assert trace['response_weight']==0 and trace['anchor_weight']==1
            assert trace['heldout_E_used_for_adaptation'] is False and r['frozen_parameters_exact']
            split=splits[r['task_id']]
            for step,row in enumerate(trace['trajectory']):
                assert row['step']==step and row['auxiliary_indices']==split['schedules']['U40'][step]
                assert not set(row['auxiliary_indices'])&set(split['E']) and row['auxiliary_RNG_unchanged'];trajectory_steps+=1
            if stage=='replay':
                ref=inputs[r['task_id']]['controls']['anchor_only'];assert r['trained_adapters_sha256']==ref['trained_hash']
                got=npdata(run/r['output']);old=npdata(ref['path'])
                for key in ['original','changed']:np.testing.assert_array_equal(got[key],old[key])
    frozen={};metric_rows=[];outputs={(r['task_id'],r['condition']):r for r in records['full']}
    entropy_max=0.
    for task in tasks:
        tid=task['task_id'];item=inputs[tid];split=splits[tid];teacher=npdata(item['teacher_path']);qt=softmax(teacher['original']).mean(0)
        oldstates={name:npdata(c['path']) for name,c in item['controls'].items()}
        qn=softmax(oldstates['native']['original']);a=targets[tid+'__teacher_reference'][split['U40']];b=targets[tid+'__native_rank_teacher_confidence'][split['U40']]
        np.testing.assert_array_equal(np.sort(a),np.sort(b));np.testing.assert_array_equal(np.sort(a.astype(np.float32)),np.sort(b.astype(np.float32)))
        entropy_max=max(entropy_max,float(abs(-(a*np.log(a)).sum(-1)+(b*np.log(b)).sum(-1)).max()))
        states={**oldstates,**{name:npdata(run/outputs[tid,name]['output']) for name in cfg['new_conditions']}}
        metrics={}
        for name,z in states.items():
            q=softmax(z['original']);frozen[tid+'__'+name]=q
            metrics[name]={}
            for splitname,ids in [('S',list(range(25))),('U',split['U40']),('E',split['E'])]:
                teacher_q=targets[tid+'__point_q'] if splitname=='S' else qt[ids]
                metrics[name][splitname]=dict(teacher_KL=kl(teacher_q,q[ids]),native_KL=kl(qn[ids],q[ids]),mean_entropy=float(-(q[ids]*np.log(np.maximum(q[ids],1e-300))).sum(-1).mean()))
                if name in cfg['new_conditions'] and splitname=='U':metrics[name][splitname]['actual_target_KL']=kl(targets[tid+'__'+name][ids],q[ids])
        frozen[tid+'__teacher']=qt
        metric_rows.append(dict(task_id=tid,dataset=task['dataset'],metrics=metrics))
    np.savez_compressed(run/'scores.npz',**frozen);write(run/'label_free_metrics.json',metric_rows)
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),scores_sha256=sha(run/'scores.npz'),label_free_metrics_sha256=sha(run/'label_free_metrics.json')))
    # Evaluation labels enter only after every formal final-step state/output and label-free metric is fixed.
    allrows=[];scalar_events=0
    for task,row in zip(tasks,metric_rows):
        tid=task['task_id'];split=splits[tid];truth=np.concatenate([np.arange(25)//5,np.arange(75)//15]);native=frozen[tid+'__native'].argmax(-1);teacher=frozen[tid+'__teacher'].argmax(-1)
        accuracy={}
        for name in [*inputs[tid]['controls'],*cfg['new_conditions'],'teacher']:
            pred=frozen[tid+'__'+name].argmax(-1);accuracy[name]={}
            for key,ids in [('S',list(range(25))),('U',split['U40']),('E',split['E'])]:
                ids=np.array(ids);correct=pred[ids]==truth[ids];nc=native[ids]==truth[ids];tc=teacher[ids]==truth[ids]
                # Independent scalar recount of correct/rescue/break events.
                counts=dict(correct=int(correct.sum()),n=len(ids),accuracy_pp=float(correct.mean()*100),native_rescues=int((correct&~nc).sum()),native_breaks=int((~correct&nc).sum()),
                            native_wrong_teacher_correct_n=int((~nc&tc).sum()),native_wrong_teacher_correct_now_right=int((~nc&tc&correct).sum()),native_right_teacher_wrong_n=int((nc&~tc).sum()),native_right_teacher_wrong_now_wrong=int((nc&~tc&~correct).sum()))
                expected=sum(int(int(pred[i])==int(truth[i])) for i in ids);assert expected==counts['correct'];scalar_events+=len(ids)
                accuracy[name][key]=counts
            discord=np.array(split['U40'])[teacher[split['U40']]!=native[split['U40']]]
            accuracy[name]['U_disagreements']=dict(n=len(discord),matches_teacher=int((pred[discord]==teacher[discord]).sum()),matches_native=int((pred[discord]==native[discord]).sum()))
        allrows.append(dict(**row,accuracy=accuracy))
    rng=np.random.default_rng(cfg['analysis']['bootstrap_seed']);draw=rng.integers(4,size=(cfg['analysis']['bootstrap_draws'],4))
    def report(values):
        v=np.array(values);return dict(mean=float(v.mean()),per_dataset={r['dataset']:float(x) for r,x in zip(allrows,v)},
                                     descriptive_task_bootstrap_95=np.quantile(v[draw].mean(1),[.025,.975]).tolist(),
                                     limitation='One episode per domain; no within-domain episode CI or independent confirmation. Bootstrap resamples the four development tasks.')
    effects={}
    for control in ['native_rank_teacher_confidence','native','anchor_only','real_response_anchor','point_only']:
        key='teacher_reference_minus_'+control
        effects[key]=dict(E_accuracy_pp=report([r['accuracy']['teacher_reference']['E']['accuracy_pp']-r['accuracy'][control]['E']['accuracy_pp'] for r in allrows]),
                         U_teacher_KL=report([r['metrics']['teacher_reference']['U']['teacher_KL']-r['metrics'][control]['U']['teacher_KL'] for r in allrows]),
                         E_teacher_KL=report([r['metrics']['teacher_reference']['E']['teacher_KL']-r['metrics'][control]['E']['teacher_KL'] for r in allrows]))
    audit=dict(status='passed',full_fits=8,replay_fits=2,smoke_fits=4,trajectory_steps_checked=trajectory_steps,actual145tensor_states_checked=14,
               native_replay_bitexact=True,probability_multisets_bitexact=True,entropy_max_error=entropy_max,scalar_classification_events_recounted=scalar_events,
               all_E_excluded_from_adaptation=True,all_sources_data_and_outputs_hash_verified=True,analysis_source_sha256=sha(__file__))
    write(run/'audit.json',audit)
    result=dict(status='completed_audited_pending_interpretation',config=cfg,episodes=allrows,contrasts=effects,confirmation=False,new_method_claim=False,goal_complete=False,
                GPU_seconds=sum(s['elapsed_seconds'] for s in m['stages'].values()),CPU_analysis_audit_seconds=time.monotonic()-begin,audit_sha256=sha(run/'audit.json'))
    write(run/'summary.json',result);m.update(status='completed_audited',summary_sha256=sha(run/'summary.json'),audit_sha256=sha(run/'audit.json'),scores_sha256=sha(run/'scores.npz'),CPU_analysis_audit_seconds=result['CPU_analysis_audit_seconds'])
    m.update(formal_outcomes_opened=True,formal_outcomes_opened_after_prediction_freeze=True)
    write(run/'metadata.json',m);print(json.dumps(dict(status=m['status'],GPU_seconds=result['GPU_seconds'],contrasts=effects)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=lambda s:(ROOT/s).resolve());main(p.parse_args().run)
