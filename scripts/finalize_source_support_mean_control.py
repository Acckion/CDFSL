"""Archive the two missing source controls after independent curation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'experiments/results'
MEAN='raw_ce_kd_support_mean';LABEL='raw_ce_support_labels'
MATCHED='raw_ce_kd_support_matched';CROSSED='raw_ce_kd_support_crossed';RICH='raw_ce_kd_support_rich27'


def read(path):return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def lp(score):
    score=score-score.max(-1,keepdims=True);return score-np.log(np.exp(score).sum(-1,keepdims=True))


def source_objectives(run,analysis):
    with np.load(run/'source_original_schedule.npz') as z:directions={'Qwen5':z['teacher_directions'].copy()}
    with np.load(run/'teacher_context_targets.npz') as z:
        directions.update({k:z[k].copy() for k in ['Qwen27','CLIP27','Qwen_mean']})
    names=['baseline','raw_ce_labels','raw_ce_kd_real',MATCHED,CROSSED,RICH,MEAN,LABEL]
    y=np.tile(np.arange(5).repeat(5),512);onehot=np.eye(5)[y];rows=np.arange(len(y));results={};error=0.;checks=0
    with np.load(run/'seen_comparison_scores.npz') as z:
        for reference,d in directions.items():
            lq=lp(4*d.reshape(-1,5).astype(np.float64));q=np.exp(lq);m=(onehot+q)/2;lm=np.log(m)
            assert np.array_equal(m.argmax(1),y)
            constant=(q*lq).sum(1)-2*(m*lm).sum(1);entry={}
            for name in names:
                score=z[name].reshape(-1,5);logp=lp(8*score)
                ce=-logp[rows,y];kl=(q*(lq-logp)).sum(1);mixed=(m*(lm-logp)).sum(1);joint=ce+kl
                p=np.exp(8*score-(8*score).max(1,keepdims=True));p/=p.sum(1,keepdims=True)
                alternate=-np.log(p[rows,y])+(q*np.log(q/p)).sum(1)
                np.testing.assert_allclose(joint,alternate,atol=2e-12,rtol=0)
                error=max(error,float(abs(joint-2*mixed-constant).max()),float(abs(joint-alternate).max()))
                assert abs(kl.mean()-analysis['source_acquisition'][name]['teacher_references'][reference]['full_KL'])<2e-12
                checks+=len(y);entry[name]=dict(mean_CE=float(ce.mean()),mean_teacher_KL=float(kl.mean()),
                    mean_CE_plus_teacher_KL=float(joint.mean()),mean_KL_to_mixed_target=float(mixed.mean()),correct=int((score.argmax(1)==y).sum()))
            results[reference]=entry
    assert error<2e-12
    return dict(summaries=results,max_identity_error=error,scalar_probability_checks=checks,
        source_A_contexts=512,query_allocations=12800,identity='CE(y,p)+KL(q||p)=2KL((onehot(y)+q)/2||p)+C(q,y)',
        boundary='Common originalAcontexts,canonical merged features and FP64 ridge solves. Not the exact FP32/dropout training objective or complete paired-context fitting. Mean reference uses the archived encoded target,with its recordedFP32probability error.')


def main(run):
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    reg,analysis,response,audit,process,state,page=[read(run/name) for name in [
        'registration.json','analysis.json','response.json','curation.json','process.json','state.json','page_receipt.json']]
    cap=min(10.,reg['config']['budget']['CPU_analysis_seconds']-process['CPU_analysis_total_seconds']);assert cap>0
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('remaining source analysis cap')))
    signal.setitimer(signal.ITIMER_REAL,cap)
    assert process['status']=='completed' and process['CPU_analysis_exit_code']==0
    assert state['status']=='features_complete' and state['source_conditions_completed']==[MEAN,LABEL]
    assert state['no_active_GPU_job'] and not state['failures']
    assert process['GPU_process_seconds']<=3000 and process['peak_observed_GPU_MiB']<=2816
    assert analysis['status']=='completed_support_mean_and_label_control' and response['status']=='neutral_control_paired_responses_complete'
    assert audit['status']=='independently_curated' and audit['analysis_sha256']==sha(run/'analysis.json')
    assert audit['curator_sha256']==sha(ROOT/'scripts/curate_source_support_mean_control.py')
    assert audit['response_audit']['response_sha256']==sha(run/'response.json')
    assert audit['scalar_new_query_classifications']==860160 and audit['independent_frequency_bootstrap_intervals']==36
    assert audit['independent_primal_solutions']==1792 and audit['response_audit']['independent_B_SVD_heads']==1408
    assert audit['response_audit']['all_response_values']==558080
    assert sha(ROOT/audit['table'])==audit['table_sha256']
    assert page['page_id']=='page_6ac3de6c4d6481918242dc9b30133dbe' and page['readback_exact']
    assert page['kind']=='completed_source_support_mean_control'
    assert read(run/'metadata_clarification.json')['source_fits']==2
    watched={'source_support_mean_control.py','source_support_mean_analysis.py','source_support_mean_response.py','curate_source_support_mean_control.py'}
    live=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            args=(path/'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(Path(arg).name in watched for arg in args):live.append(path.name)
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    assert not live,live
    primary=analysis['primary_uniform_focal']
    assert set(primary)=={MEAN+'__minus__'+right for right in [MATCHED,CROSSED,LABEL]}|{CROSSED+'__minus__'+LABEL}
    objective=source_objectives(run,analysis)
    paired=primary[MEAN+'__minus__'+CROSSED];interval=paired['conditional_image_CI98_75']
    resources=dict(GPU_seconds_including_smokes_and_extraction=process['GPU_process_seconds'],GPU_seconds_cap=3000,
        peak_observed_GPU_MiB=process['peak_observed_GPU_MiB'],peak_child_RSS_bytes=process['peak_child_RSS_bytes'],
        CPU_prepare_seconds=reg['CPU_prepare_seconds'],CPU_analysis_total_seconds=process['CPU_analysis_total_seconds'],
        CPU_base_analysis_seconds=analysis['CPU_seconds'],CPU_response_seconds=response['CPU_seconds'],CPU_audit_seconds=audit['CPU_seconds'],
        CPU_final_accounting_cap_seconds=cap,new_source_fits=2,updates_per_fit=1024,new_target_fits=0,no_live_workers=True)
    now=datetime.now(timezone.utc).isoformat()
    boundaries=[
        'Neutral mean and labels are missing controls,not new algorithms. Fouruniformfocal98.75percent intervals are prespecified;similar-mode comparisons and response95percent intervals are secondary.',
        'This is one source seed and exposed16-class development data with3584focalqueryimages reused12times acrosscontexts. Intervals condition on seed,classes and contexts;no independent confirmation.',
        'Bothnew controls use identical1024paired updates and images to the completed matched/crossed/rich27models. Old512update models,including normalizedCE,are descriptive anchors.',
        'Mean targets use the arithmetic mean of two archived teacherprobability vectors. The stored log-probability encoding is unnormalized in rowL2 and has an explicitFP32numerical probability tolerance5e-7. Bothcontexts receive bitidentical storedtargets. Do not claim exact real-arithmetic CPU/GPUprobabilities.',
        'A mean-crossed interval crossingzero is not equivalence. The registered[-0.2,+0.2]pp practical band refers only to these conditional development comparisons.',
        'The response metrics measure correspondence with5reference teacher changes,not correctness,semantic attributes or causal mediation. Their scale,cosine and amplitude remain separate.',
        'OriginalAcontext source fidelity/joint-objective accounting is a fixed canonical deployment readout,not exact dropout training loss,convergence or full1024context fitting.',
        'SourcevisualqkvLoRA only;CoOp/text/base frozen,SDRoff. No jointtargetCoOp+LoRA adaptation,four-target gain,source-test exposure,teacher filtering,projection,newweight or furtherseed/horizon sweep follows automatically.'
    ]
    result_path=RESULTS/'source_support_mean_control_20261025.json';note_path=RESULTS/'source_support_mean_control_mechanism_note_20261025.json'
    receipt_path=run/'completed_research_unit_receipt.json'
    assert not any(path.exists() for path in [result_path,note_path,receipt_path])
    resources['CPU_final_accounting_seconds_before_write']=time.monotonic()-begin
    result=dict(UTC=now,status='completed_and_independently_curated',run=str(run.relative_to(ROOT)),
        primary_uniform_focal=primary,summary=analysis['summary'],source_acquisition=analysis['source_acquisition'],
        source_correct_counts=analysis['source_correct_counts'],teacher_exclusive_retention=analysis['teacher_exclusive_retention'],
        fixed_teacher_error_partitions=analysis['fixed_teacher_error_partitions'],paired_reference_response=response,
        source_deployment_joint_objectives=objective,resources=resources,independent_curation=audit,page_record=page,
        boundaries=boundaries,independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    save(result_path,result)
    save(note_path,dict(UTC=now,status='neutral_response_and_teacher_benefit_controls_completed',run=str(run.relative_to(ROOT)),
        result=str(result_path.relative_to(ROOT)),paired_primary_contrasts=primary,
        new_image_accuracy_percent=analysis['summary']['uniform']['focal']['accuracy_percent'],
        mean_crossed_practical_band=dict(band_pp=[-.2,.2],conditional_interval_entirely_inside_band=interval[0]>=-.2 and interval[1]<=.2,
            meaning='Conditional practical similarity only;not broad algorithm equivalence or an extra unconditional claim.'),
        source_deployment_joint_objectives=objective,teacher_error_partitions=analysis['fixed_teacher_error_partitions'],
        teacher_exclusive_retention=analysis['teacher_exclusive_retention'],response_summaries=response['summaries'],
        secondary_response_contrasts=response['novel_image_specific_contrasts'],boundaries=boundaries,resources=resources,page_record=page,
        literature='docs/literature/source_support_mean_control_scope_20261025.json',
        independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False))
    artifacts=[run/name for name in ['registration.json','target_contract.json','gpu_smoke.json','mean_GPU_probabilities.npy',
        'metadata_clarification.json','process.json','state.json','features_frozen_before_correctness.json',
        'scores_frozen_before_correctness_join.json','analysis.json','response.json','curation.json','page_receipt.json']]
    artifacts += [run/f'source_{name}_record.json' for name in [MEAN,LABEL]]
    artifacts += [result_path,note_path,ROOT/audit['table'],Path(__file__).resolve()]
    receipt=dict(UTC=now,status='completed_and_curated',run=str(run.relative_to(ROOT)),evidence=str(note_path.relative_to(ROOT)),
        resources=resources,no_live_workers=True,source_fits=2,new_target_fits=0,command=[sys.executable,*sys.argv],
        closed_GPU_supervisor_session=read(run/'launch_receipt.json')['supervisor_session'],
        artifact_sha256={str(path.relative_to(ROOT)):sha(path) for path in artifacts},page_record=page,
        independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    save(receipt_path,receipt)
    ledger_path=RESULTS/'kd_evidence_chain_20261020.json';ledger=read(ledger_path)
    aliases={key:ledger[key] for key in ['single_main_question','active_question','single_active_question','single_active_mechanism_question']}
    assert len(set(aliases.values()))==1
    previous=ledger['latest_goal_turn_audit'];ledger['support_mean_precompletion_goal_audit_20261025']=previous
    ledger['support_mean_precompletion_state_20261025']=ledger['active_research_unit']
    unit=dict(name='source_support_mean_control',status='completed_and_curated',run=str(run.relative_to(ROOT)),
        no_live_workers=True,GPU_session_id=None,CPU_session_id=None,resources=resources,goal_complete=False)
    ledger['active_research_unit']=unit;ledger['last_completed_research_unit']={**unit,'completion_receipt':str(receipt_path.relative_to(ROOT))}
    ledger['latest_interpretation']=str(note_path.relative_to(ROOT))
    ledger['source_support_mean_control_completed_20261025']=dict(result=str(result_path.relative_to(ROOT)),mechanism_note=str(note_path.relative_to(ROOT)),
        receipt=str(receipt_path.relative_to(ROOT)),primary_contrasts=primary,page_record=page,goal_complete=False)
    ledger['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification=previous['classification'],
        new_evidence='Completed two1024update neutralmean/label source controls,768new Areadouts and1408new pairedBreadouts,with all20oldbank outcomes replayed. Fourfixed accuracy comparisons and36intervals independently audited;teacher-error costs,retention,response and common source objectives separate.',
        evidence=str(note_path.relative_to(ROOT)),no_live_workers=True,new_target_fits=0,major_progress_claim=False,goal_complete=False)
    ledger['pending_mechanism_control']={**unit,'config':'experiments/configs/source_support_mean_control.json','neural_run_launched':True,
        'next_safe_action':'Consolidate the finite neutral-mean/label contrasts and their limits before selecting any targeted remedy. No automatic extra fit,filter,coefficient,seed,horizon or target adaptation.'}
    ledger['page_record']=page;ledger['latest_page_record']=page;ledger['pending_page_sync']=None;ledger['as_of_UTC']=now
    assert {key:ledger[key] for key in aliases}==aliases
    tmp=ledger_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(ledger,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(ledger_path)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=receipt['status'],primary=primary,resources=resources,goal_complete=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();main((ROOT/args.run).resolve())
