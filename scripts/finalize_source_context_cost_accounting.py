"""Close the cache accounting with interpretation and preserved failed attempt."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261025T001315_492160Z_source_context_cost_accounting'
RESULTS=ROOT/'experiments/results'


def read(p): return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,d):
    with p.open('x') as f: json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    begin=time.monotonic();assert not (RUN/'completed_research_unit_receipt.json').exists()
    reg,result,audit,joint,jreg,page=[read(RUN/f) for f in ['registration.json','result.json','curation.json',
        'joint_target_accounting.json','joint_target_accounting_registration.json','page_receipt.json']]
    assert audit['status']=='independently_curated' and audit['result_sha256']==sha(RUN/'result.json')
    assert audit['scalar_classification_rows']==613888 and audit['independent_group_count_transition_cells']==208
    assert page['readback_exact']
    for manifest in [reg['input_and_code_sha256'],jreg['input_and_code_sha256']]:
        for path,h in manifest.items(): assert sha(ROOT/path)==h,path
    assert sha(RUN/'measurements.npz')==result['measurements_sha256']
    for cfg_key,res_key in [('CPU_main_seconds','CPU_seconds')]: assert result[res_key]<reg['config']['budget'][cfg_key]==40
    assert audit['CPU_seconds']<40 and joint['CPU_seconds']<10
    failed=ROOT/'experiments/runs/20261025T001154_825919Z_source_context_cost_accounting'
    original=read(failed/'registration.json')
    for relative in ['scripts/source_context_cost_accounting.py','experiments/configs/source_context_cost_accounting.json']:
        assert sha(failed/Path(relative).name)==original['input_and_code_sha256'][relative]
    assert not (failed/'result.json').exists()
    live=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(Path(a).name in ['source_context_cost_accounting.py','account_source_context_joint_target.py'] for a in args):live.append(p.name)
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    assert not live
    now=datetime.now(timezone.utc).isoformat(); v=result['summaries']['validation'];s=result['summaries']['source']
    Q='raw_ce_kd_Qwen27';R='raw_ce_kd_real'
    for policy,negative in [('Qwen28_fixed_sum',-55),('Qwen28_fixed_mean',-56)]:
        assert v['groups'][policy]['both_correct']['transitions'][Q+'__minus__'+R]['net']==negative
        assert v['old_teacher_correct_losses'][policy]['losses_with_rich_teacher_correct']==165
    resources=dict(successful_compute_seconds=result['CPU_seconds'],independent_audit_seconds=audit['CPU_seconds'],
        additional_joint_target_algebra_seconds=joint['CPU_seconds'], failed_attempt_seconds=None,
        failed_attempt_enforced_upper_seconds=90, sum_of_scientific_phase_timer_upper_bounds_seconds=180,
        failed_attempt_record='experiments/runtime/source_context_cost_accounting_failure_20261025.json',
        no_exact_cumulative_runtime_claim=True,GPU_seconds=0,new_fits=0,new_visual_forwards=0,no_live_workers=True)
    note=dict(UTC=now,status='teacher_error_replacement_insufficient_and_joint_target_fidelity_distinguished',run=str(RUN.relative_to(ROOT)),
        observed=dict(losses_on_old_teacher_correct_cases=v['old_teacher_correct_losses'],
            both_correct_group_net_changes={p:v['groups'][p]['both_correct']['transitions'][Q+'__minus__'+R] for p in v['groups']},
            real_shuffle_contrast_change=v['real_shuffle_contrast_change'],
            source_fixed_Qwen27_fidelity={n:s['fixed_reference_fidelity']['Qwen27'][n] for n in [R,Q]},
            new_image_fixed_Qwen28_mean_fidelity={n:v['fixed_reference_fidelity']['Qwen28_fixed_mean'][n] for n in [R,Q]},
            source_joint_target_formula_on_deployment_readout={n:joint['summaries']['Qwen27'][n] for n in [R,Q]}),
        interpretation=[
            'Among174oldstudent-correct to newstudent-wrong allocations with oldQwen5correct,165also have correctQwen28top1 under each regularization policy. Net55or56losses lie in the both-correct groups;newteacher-error groups instead net+1or+2. New errors of these diagnostic teacher heads cannot alone account for the old-teacher-correct cost.',
            'At the fixedQwen27source reference,newstudent teacherKL is worse(.060161versus.052186),but the actualCE+KD formula applied to archiveddeploymentreadouts is better(.101081versus.106566),becauseCE improves(.040920versus.054381). Teacher-onlyfidelity is not the joint optimized criterion. This is not an exact replay of FP32/dropout training losses or evidence of convergence.',
            'The joint target is exactly(onehot(source_y)+q_teacher)/2;it always ranks source truth first. The algebra and direct-probability check clarify the objective,not a new method or a global shared-encoder feasibility proof.',
            'New-image fidelity to fixed28reference teachers is worse as well;mean-policy fullKL .066946to.073355. This does not support a claim that stronger teacher-function acquisition was achieved and then merely lost through a classification gate. New-image actualclassification remains the previously reported small,inconclusive result.',
            'Real-versus-shuffle netdifference grows4to78allocations,an interactionof74. The realstudent gains10while the shuffledstudent loses64. It would overstate the actual gain to attribute the entire larger contrast to improved realstudent accuracy.',
            'All allocations are repeated image-context observations on already exposed development data. Common teacher correctness does not locate a source-training cause;these28reference validation heads are diagnostic functions,not the originalsource27targets on the same training images.',
            'Binaryconfidence/non-targetcoupling and weightrestoration are knownDKD mechanisms and were already investigated in earlier normalizedscore controls. Those earlier finite results do not adjudicate everyrawscore setting,but they block treating anothergeneric weighting variant as a fresh idea.'
        ],
        research_state=dict(specific_failure='Richer source teacher references improve the common combined criterion on source deployment scores without improving fixed-teacher fidelity or establishing extra new-image corrections;most oldteacher-correct losses occur where both diagnostic teachers still select truth.',
            competing_explanations=['Changed confidence/conditional-weight regularization,already known and partly controlled earlier.',
                'Different class-comparison content and teacher/student reference-program compatibility.',
                'Finite shared optimization,source-only classfit,seed effects or deployment/readout behavior;not identified by endpoint summaries.'],
            targeted_modification=None,qualified_new_idea=False,
            next_safe_action='Before another fit,compare richer-reference changes in confidence and conditional class relationships with the existing probability-factor/weight controls and source/test scope. State a distinguishable mechanism and remedy;do not infer unlearnability,forgetting,novelty or fourtargetgain from this accounting.'),
        previous_control_overlap=['experiments/results/source_teacher_binding_mechanism_note_20261024.json',
                                  'experiments/results/source_binary_weight_mechanism_note_20261024.json'],
        resources=resources,page_record=page,posthoc_development_analysis=True,independent_confirmation=False,
        new_method_claim=False,major_progress_claim=False,goal_complete=False)
    note_path=RESULTS/'source_context_cost_accounting_mechanism_note_20261025.json';save(note_path,note)
    curated=RESULTS/'source_context_cost_accounting_20261025.json'
    save(curated,dict(**result,independent_curation=audit,source_joint_target_check=joint,resources_with_failure=resources,page_record=page))
    artifacts=[RUN/f for f in ['registration.json','mathematical_smoke.json','measurements.npz','result.json','curation.json',
        'joint_target_accounting_registration.json','joint_target_accounting.json','page_receipt.json']]
    artifacts += [note_path,curated,ROOT/audit['table'],Path(__file__).resolve(),failed/'registration.json',
        failed/'source_context_cost_accounting.py',failed/'source_context_cost_accounting.json']
    receipt=dict(UTC=now,status='completed_and_curated',run=str(RUN.relative_to(ROOT)),evidence=str(note_path.relative_to(ROOT)),
        resources=resources,closed_successful_CPU_sessions=[55602,76961],closed_failed_CPU_sessions=[22697],
        scalar_classification_rows=613888,independently_replayed_fidelity_values=2343936,
        artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in artifacts},page_record=page,
        no_live_workers=True,independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    save(RUN/'completed_research_unit_receipt.json',receipt)
    p=RESULTS/'kd_evidence_chain_20261020.json';ledger=read(p)
    aliases={k:ledger[k] for k in ['single_main_question','active_question','single_active_question','single_active_mechanism_question']}
    assert len(set(aliases.values()))==1
    ledger['unit_before_context_cost_accounting_20261025']=ledger['active_research_unit']
    ledger['goal_audit_before_context_cost_accounting_20261025']=ledger['latest_goal_turn_audit']
    ledger['active_research_unit']=dict(name='source_context_cost_accounting',status='completed_and_curated',run=str(RUN.relative_to(ROOT)),
        CPU_session_id=None,GPU_session_id=None,no_live_workers=True,GPU_seconds=0,new_fits=0,goal_complete=False)
    ledger['latest_interpretation']=str(note_path.relative_to(ROOT))
    ledger['source_context_cost_accounting_20261025']=dict(result=str(curated.relative_to(ROOT)),evidence=str(note_path.relative_to(ROOT)),
        completion_receipt=str((RUN/'completed_research_unit_receipt.json').relative_to(ROOT)),page_record=page,goal_complete=False)
    ledger['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification='progress',
        new_evidence='Independent cacheaccounting locates165of174oldteacher-correct losses where both5/28reference teachers remaincorrect. CommonteacherKLworsens while jointCE+KD improves onsource deployment readouts;teacherfidelity must not standinfor the actualmixedobjective. Realshuffle interaction mostlyreflects a worsecontrol. ExistingDKDweightcontrols checked toavoid componentcycling.',
        evidence=str(note_path.relative_to(ROOT)),no_live_workers=True,GPU_seconds=0,new_fits=0,major_progress_claim=False,goal_complete=False)
    ledger['pending_mechanism_control'].update(status='prior_three_arm_control_and_cost_accounting_completed',no_live_workers=True,
        next_safe_action=note['research_state']['next_safe_action'],new_training_selected=False)
    assert {k:ledger[k] for k in aliases}==aliases
    p.write_text(json.dumps(ledger,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=receipt['status'],new_fits=0,GPU_seconds=0,successful_phase_seconds=result['CPU_seconds']+audit['CPU_seconds']+joint['CPU_seconds'],Page_sequence=page['new_sequence'],goal_complete=False)))


if __name__=='__main__':main()
