"""Curate the fixed target comparison only after both audits and terminal success."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from run_response_target_intervention import ROOT, read, write, sha

RUN=ROOT/'experiments/runs/20261021T090520_839328Z_response_target_recovery'
RESULT=ROOT/'experiments/results/response_target_intervention_20261021.json'


def reported(stats, primary=False):
    out={k:deepcopy(stats[k]) for k in ['mean','CI95','by_dataset']}
    if primary:out['primary_CI97_5']=deepcopy(stats['family_CI97_5'])
    return out


def main():
    start=time.monotonic();m=read(RUN/'metadata.json');audit=read(RUN/'audit.json');resource=read(RUN/'resource_recovery_audit.json');handle=read(RUN/'live_process_handle.json')
    assert m['status']=='completed_audited' and audit['status']==resource['status']=='passed'
    assert sha(RUN/'audit.json')==m['audit_sha256'] and sha(RUN/'summary.json')==m['summary_sha256']
    assert handle['exit_code']==0 and handle['observed_status'] in ['terminal_from_write_stdin','terminal_verified_process_and_artifacts']
    assert resource['cumulative_GPU_seconds']<=resource['cumulative_cap_seconds']==7200
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(RUN/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(RUN/p)==h
    raw=read(RUN/'summary.json');cfg=m['config'];episodes=raw['episodes'];conditions=cfg['conditions']+cfg['archived_references']
    assert len(episodes)==16 and set(raw['primary'])=={'native','mixed_common_normmatched'}
    assert set(raw['metrics'])==set(conditions) and not raw['query_labels_used_for_new_pure_response_metrics']
    assert raw['legacy_mixed_metrics_use_query_labels_only_for_evaluation']
    profiles={}
    fields=['query_accuracy_pp','support_mixed_KL','support_pure_common_MSE','query_pure_common_MSE','query_pure_common_zero',
            'support_pure_logodds_MSE','query_pure_logodds_MSE','query_pure_logodds_zero','query_pure_logodds_gain',
            'support_pair_logodds_MSE','query_pair_logodds_MSE','query_pair_logodds_zero',
            'query_pair_logodds_supportmean_MSE','query_pair_logodds_gain_over_mean','query_pair_logodds_raw_MSE']
    for c in conditions:profiles[c]={k:reported(raw['metrics'][c][k]) for k in fields}
    primary={c:reported(raw['accuracy_contrasts'][c],primary=True) for c in raw['primary']}
    secondary={c:reported(v) for c,v in raw['accuracy_contrasts'].items() if c not in raw['primary']}
    table=[]
    for d in cfg['datasets']:
        row={'dataset':d,'episodes':4,'query_assignments':300}
        row.update({c:raw['metrics'][c]['query_accuracy_pp']['by_dataset'][d]['mean'] for c in conditions})
        row['pure_minus_native_pp']=raw['accuracy_contrasts']['native']['by_dataset'][d]['mean']
        row['pure_minus_normmatched_pp']=raw['accuracy_contrasts']['mixed_common_normmatched']['by_dataset'][d]['mean']
        table.append(row)
    changes={c:{k:sum(e['native_changes'][c][k] for e in episodes) for k in ['breaks','rescues']} for c in conditions}
    strata={}
    for group in ['teacher_preferred_correct','teacher_preferred_wrong','native_and_allteacher_correct']:
        n=sum(e['strata'][group]['n'] for e in episodes)
        counts={c:sum(e['strata'][group]['correct'][c] for e in episodes) for c in conditions}
        strata[group]=dict(n=n,correct_counts=counts,scope='Fixed common original-query stratum;descriptive counts,not causal attribution or a deployable gate.')
    assert strata['native_and_allteacher_correct']['n']==575
    assert sum(e['native_changes']['native']['breaks']+e['native_changes']['native']['rescues'] for e in episodes)==0
    old=read(RESULT);assert old['status']!='completed_audited','Use a dated interpretation addendum instead of overwriting an audited report.'
    archive=RUN/'reporting_progress_snapshot.json';assert not archive.exists();write(archive,old)
    shutil.copyfile(__file__,RUN/'reporting_source.py')
    report=dict(date='2026-10-21',as_of_UTC=datetime.now(timezone.utc).isoformat(),status='completed_audited',
        run=str(RUN.relative_to(ROOT)),configuration=old['configuration'],configuration_sha256=old['configuration_sha256'],
        original_configuration=old['original_configuration'],actual_settings=cfg,git_commit=m['git_commit'],
        data_role=cfg['statistics']['scope'],primary_accuracy_contrasts=primary,secondary_accuracy_contrasts=secondary,
        four_domain_accuracy_table=table,model_profiles=profiles,
        response_contrasts={c:{k:reported(v) for k,v in ms.items()} for c,ms in raw['response_contrasts'].items()},
        fixed_native_fusion={c:reported(v) for c,v in raw['fixed_native_fusion'].items()},pair_sign_rates=raw['pair_sign_rates'],
        native_changes=changes,fixed_original_query_strata=strata,
        prior_attempt=m['prior_attempt'],CPU_smoke=read(RUN/'CPU_smoke.json'),audit=audit,resource_recovery_audit=resource,
        resources=dict(GPU_current_attempt_seconds=sum(v['elapsed_seconds'] for v in m['stages'].values()),
            GPU_prior_attempt_seconds=m['prior_attempt']['GPU_seconds'],GPU_cumulative_seconds=resource['cumulative_GPU_seconds'],
            GPU_cumulative_cap_seconds=7200,peak_allocator_reserved_bytes=max(v['peak_GPU_reserved_bytes'] for v in m['stages'].values()),
            allocator_scope='PyTorch reserved-memory cap3GiB;CUDAcontext memory is additional.',
            peak_stage_host_RSS_bytes=max(v['peak_host_RSS_bytes'] for v in m['stages'].values()),
            CPU_prior_prepare_seconds=m['CPU_prior_prepare_seconds'],CPU_prepare_seconds=m['CPU_prepare_seconds'],
            CPU_analysis_seconds=m['CPU_analysis_seconds'],CPU_main_audit_seconds=audit['CPU_seconds']),
        reproducibility=dict(source_hashes=m['source_hashes'],parent_hashes=m['parent_hashes'],artifacts=m['artifacts'],
            source_provenance=m['source_provenance'],weights=m['weights'],weights_sha256=m['weights_sha256'],
            python=m['python'],torch=m['torch'],numpy=m['numpy'],stage_environments={stage:read(RUN/(stage+'_environment.json')) for stage in ['smoke','replay_zero','replay_common','full','analyze']}),
        artifacts=dict(raw_summary=str((RUN/'summary.json').relative_to(ROOT)),raw_summary_sha256=sha(RUN/'summary.json'),
            metadata_sha256=sha(RUN/'metadata.json'),audit_sha256=sha(RUN/'audit.json'),resource_audit_sha256=sha(RUN/'resource_recovery_audit.json'),
            reporting_source=str((RUN/'reporting_source.py').relative_to(ROOT)),reporting_source_sha256=sha(RUN/'reporting_source.py'),
            prior_progress_snapshot_sha256=sha(archive),pipeline_sha256=sha(RUN/'pipeline_command.sh')),
        preformal_interpretation_guards=old['preformal_interpretation_guards'],support_label_axis_record=old['support_label_axis_record'],
        interpretation_boundaries=dict(target='Puretargets enforce pairlog-odds changes,not pure teacher pair-probability magnitudes at another original anchor.',
            control='Normmatchedmixedcontrol contains pure-target information in its scalar;auxiliaryFP32norms,not parametergradients ortrajectories,arematched.',
            decisions='Allmodels start independently fromthe sameinitialstate. Break/rescue counts arenot sequentialforgetting.',
            cost='Bothnewmodels useextra teacher support views andauxiliaryforwards. Original queryclassification usesoneCLIPfunction;fixedfusion usestwo. Single-model inference isthisstudysetting,not a constraint ontheoverallresearchgoal.',
            intervals='Onlytwoprespecified accuracy contrasts carryprimary97.5%intervals. Otherreported95%intervals aredescriptive;the raw genericfamily_CI97_5field isnotusedasafamilywiseclaim forsecondarymetrics.',
            exposure='All16tasksaredevelopmentdata,overlap prior64and80 inventories,anddonotconstituteindependentconfirmation. Noqueryselectedtemperature,weight,checkpoint orteacherfold.'),
        new_method_claim=False,query_label_tuning=False,formal_outcomes_opened=True,goal_complete=False)
    for k in ['page_record','latest_page_record']:
        if k in old:report[k]=old[k]
    report['page_completion_note_pending']=True
    report['resources']['CPU_reporting_seconds']=time.monotonic()-start
    write(RESULT,report)
    chainpath=ROOT/'experiments/results/kd_evidence_chain_20261020.json';chain=read(chainpath)
    chain['status']='response_target_intervention_completed_audited_pending_interpretation';chain['as_of_UTC']=report['as_of_UTC']
    chain['response_target_intervention'].update(status='completed_audited',sha256=sha(RESULT),job_terminal=True,process_exit_code=0,
        primary_accuracy_contrasts=primary,model_profiles=profiles,resource_recovery_audit=resource)
    chain['next_finite_intervention'].update(status='completed_audited',job_terminal=True)
    chain['goal_complete']=False;write(chainpath,chain)
    print(json.dumps(dict(status=report['status'],primary_accuracy_contrasts=primary,
        models={c:{k:profiles[c][k]['mean'] for k in ['query_accuracy_pp','support_pure_logodds_MSE','query_pure_logodds_MSE','query_pair_logodds_gain_over_mean']} for c in conditions},
        GPU_cumulative_seconds=resource['cumulative_GPU_seconds']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
