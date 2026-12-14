"""Separate ideal target quality from actual acquisition after prediction freeze."""
from datetime import datetime,timezone
from pathlib import Path
import json
import math
import os
import shutil
import sys
import time
import numpy as np
from teacher_head_transport import ROOT,read,write,sha,data,unit_log,counts


def divergence(q,p):
    return np.sum(q*(np.log(q)-np.log(p)),axis=1)


def component_values(native,teacher,student,pair,mode):
    mask=np.zeros_like(native,dtype=bool);mask[np.arange(len(mask))[:,None],pair]=True
    R=teacher if mode[1]=='T' else native;P=teacher if mode[0]=='T' else native
    cp=student[mask].reshape(len(mask),2);cp/=cp.sum(1,keepdims=True)
    op=student[~mask].reshape(len(mask),3);op/=op.sum(1,keepdims=True)
    cq=P[mask].reshape(len(mask),2);cq/=cq.sum(1,keepdims=True)
    oq=R[~mask].reshape(len(mask),3);oq/=oq.sum(1,keepdims=True)
    tm=np.sum(np.where(mask,teacher,0),1);other=np.sum(np.where(mask,0,teacher),1)
    rm=np.stack([np.sum(np.where(mask,R,0),1),np.sum(np.where(mask,0,R),1)],1)
    pm=np.stack([np.sum(np.where(mask,student,0),1),np.sum(np.where(mask,0,student),1)],1)
    shared=teacher[mask].reshape(len(mask),2);shared/=shared.sum(1,keepdims=True)
    return dict(actual_pair=divergence(cq,cp),actual_other=divergence(oq,op),actual_mass=divergence(rm,pm),
                actual_weighted_objective=tm*divergence(cq,cp)+other*divergence(oq,op)+divergence(rm,pm),
                shared_teacher_pair=divergence(shared,cp))


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();m=read(run/'metadata.json');assert m['status'] in ['completed_analyzed_pending_independent_audit','completed_audited']
    frozen=read(run/'predictions_frozen_before_accuracy.json');assert sha(run/'scores.npz')==frozen['scores_sha256']
    out=run/'objective_contract';contract=read(out/'result.json');assert contract['no_query_labels'] and contract['no_classification_accuracy']
    assert sha(out/'ideal_targets.npz')==contract['ideal_targets_sha256']==read(out/'ideal_targets_frozen_before_accuracy.json')['sha256']
    source='scripts/account_candidate_partition_targets.py';shutil.copy2(ROOT/source,out/'accounting_source.py')
    registration=dict(status='registered_before_supplementary_target_accounting',UTC=datetime.now(timezone.utc).isoformat(),
                      contract_registration_sha256=sha(out/'registration.json'),ideal_targets_sha256=sha(out/'ideal_targets.npz'),
                      actual_scores_sha256=sha(run/'scores.npz'),source_sha256=sha(ROOT/source),
                      scope='Supplementary descriptive bookkeeping specified before formal outcomes. No target changes,model fitting,gate,hyperparameter,checkpoint selection or primary-contrast change.',
                      distinction='Ideal hybrid functions change withP/R. Compare their value separately from actual student fidelity. Own-target KL values across arms are not equal-difficulty tasks;shared teacher-pair fidelity has the same target forTTandTN.',
                      CPU_cap_seconds=30,GPU_seconds=0,command=[sys.executable,*sys.argv])
    write(out/'target_accounting_registration.json',registration)
    actual=data(run/'scores.npz');ideal=data(out/'ideal_targets.npz');tasks=read(run/'tasks.json');splits=read(run/'splits.json');rows=[];endpoint_checks=0
    for task in tasks:
        tid=task['task_id'];native=actual[tid+'__native'];teacher=actual[tid+'__teacher'];pair=ideal[tid+'__pair'];gn=unit_log(np.log(native));nn=native.argmax(1)
        np.testing.assert_array_equal(ideal[tid+'__NN'].argmax(1),nn)
        np.testing.assert_array_equal((gn+unit_log(np.log(ideal[tid+'__NN']))).argmax(1),nn);endpoint_checks+=2
        np.testing.assert_array_equal(ideal[tid+'__TT'].argmax(1),teacher.argmax(1));endpoint_checks+=1
        for split in ['U40','E']:
            ids=np.array(splits[tid][split]);truth=(ids-25)//15;base=nn[ids]
            for mode in ['TT','TN','NT','NN']:
                target=ideal[tid+'__'+mode];student=actual[tid+'__'+mode]
                target_fused=(gn+unit_log(np.log(target))).argmax(1)[ids]
                student_fused=(gn+unit_log(np.log(student))).argmax(1)[ids]
                target_right=target_fused==truth;student_right=student_fused==truth;native_right=base==truth
                values=component_values(native[ids],teacher[ids],student[ids],pair[ids],mode)
                optimum=component_values(native[ids],teacher[ids],target[ids],pair[ids],mode)
                assert abs(optimum['actual_weighted_objective']).max()<2e-12
                assert np.isfinite(divergence(target[ids],student[ids])).all()
                row=dict(task_id=tid,dataset=task['dataset'],split=split,mode=mode,n=len(ids),
                         ideal_standalone=counts(target[ids].argmax(1),truth,base),ideal_fused=counts(target_fused,truth,base),
                         actual_standalone=counts(student[ids].argmax(1),truth,base),actual_fused=counts(student_fused,truth,base),
                         actual_to_own_target_KL=float(divergence(target[ids],student[ids]).mean()),
                         actual_component_values={k:float(v.mean()) for k,v in values.items()},
                         ideal_fused_rescues_not_acquired=int((target_right&~native_right&~student_right).sum()),
                         actual_fused_rescues_outside_ideal=int((~target_right&~native_right&student_right).sum()),
                         ideal_fused_harms_adopted=int((~target_right&native_right&~student_right).sum()),
                         ideal_fused_harms_avoided=int((~target_right&native_right&student_right).sum()))
                rows.append(row)
                assert time.monotonic()-start<30
    aggregate={}
    for split in ['U40','E']:
        aggregate[split]={}
        for mode in ['TT','TN','NT','NN']:
            rr=[r for r in rows if r['split']==split and r['mode']==mode]
            item={kind:{k:sum(r[kind][k] for r in rr) for k in ['correct','n','rescues','breaks']} for kind in ['ideal_standalone','ideal_fused','actual_standalone','actual_fused']}
            for kind in ['actual_to_own_target_KL','ideal_fused_rescues_not_acquired','actual_fused_rescues_outside_ideal','ideal_fused_harms_adopted','ideal_fused_harms_avoided']:
                item[kind]=float(np.mean([r[kind] for r in rr])) if kind.endswith('_KL') else sum(r[kind] for r in rr)
            item['actual_component_values']={k:float(np.mean([r['actual_component_values'][k] for r in rr])) for k in rr[0]['actual_component_values']}
            aggregate[split][mode]=item
    assert aggregate['E']['TT']['ideal_fused']['correct']==95 and aggregate['E']['NN']['ideal_fused']['correct']==89
    result=dict(status='completed_supplementary_target_accounting',CPU_seconds=time.monotonic()-start,GPU_seconds=0,episodes=rows,aggregates=aggregate,
                algebraic_optimum_controls=32,teacher_and_native_endpoint_controls=endpoint_checks,all_parent_predictions_frozen=True,
                no_new_fit=True,no_scientific_selection=True,registration_sha256=sha(out/'target_accounting_registration.json'))
    write(out/'target_accounting.json',result);print(json.dumps(dict(status=result['status'],aggregates=aggregate,CPU_seconds=result['CPU_seconds'])),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
