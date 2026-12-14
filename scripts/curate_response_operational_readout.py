"""Curate the operational audit, preserving target-contract qualifications."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
from run_response_order_compatibility import read, write, sha

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261021T082613_100007Z_response_operational_readout'
RESULT=ROOT/'experiments/results/response_operational_readout_20261021.json'


def main():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not RESULT.exists()
    primary=read(RUN/'summary.json');variation=read(RUN/'variation_summary.json');reg=read(RUN/'registration.json')
    assert primary['status']==variation['status']=='completed_arithmetic_audited'
    assert primary['audit']['status']==variation['audit']['status']=='passed'
    assert sha(RUN/'episodes.json')==primary['episodes_sha256']
    assert sha(RUN/'variation_episodes.json')==variation['episodes_sha256']
    assert sha(RUN/'summary.json')==variation['registration']['primary_summary_sha256']
    eps=read(RUN/'episodes.json');old=read(ROOT/reg['config']['input_audit']/'episodes.json')
    byid={e['task_id']:e for e in old}
    # Posthoc support-only check. The pure teacher contrast is not an exact
    # zero-loss requirement of the archived mixed-endpoint objective.
    contracts=[];checks=0;max_error=0.
    for e in eps:
        o=byid[e['task_id']];t=np.asarray(o['teacher_contrast']);m=np.asarray(o['mixed_contrast']);v={}
        for c in ['native','RAW_full','response']:
            s=np.asarray(o['students'][c]['contrast']);actual=float(np.mean((s-t)**2));fit=float(np.mean((s-m)**2))
            reference=float(np.mean((m-t)**2));cross=float(2*np.mean((s-m)*(m-t)))
            err=max(abs(actual-reference-fit-cross),abs(actual-e['support_training_fit'][c]['MSE']));max_error=max(max_error,err);assert err<1e-14
            v[c]=dict(pure_teacher_MSE=actual,mixed_endpoint_MSE=fit,ideal_mixed_vs_teacher_MSE=reference,cross_term=cross)
            checks+=1
        contracts.append(dict(task_id=e['task_id'],dataset=e['dataset'],metrics=v))
    def aggregate(condition,key,dataset=None):
        selected=[e for e in contracts if dataset is None or e['dataset']==dataset]
        return float(np.mean([e['metrics'][condition][key] for e in selected]))
    fields=['pure_teacher_MSE','mixed_endpoint_MSE','ideal_mixed_vs_teacher_MSE','cross_term']
    support_contract={c:{k:aggregate(c,k) for k in fields} for c in ['native','RAW_full','response']}
    support_contract['by_dataset']={d:{c:{k:aggregate(c,k,d) for k in fields} for c in ['native','RAW_full','response']} for d in reg['config']['datasets']}
    support_contract['scope']='Posthoc descriptive check on1600support assignments only. Pure teacher contrast is an operational diagnostic,not an exact requirement of mixed-endpoint supervision. Ideal mixed error is not a lower bound at an arbitrary learned state or a neural impossibility proof. Target mismatch can affect amplitude while often preserving order.'
    support_contract['audit']=dict(status='passed',episode_condition_identities=checks,maximum_identity_and_parent_error=max_error)
    write(RUN/'support_contract.json',dict(episodes=contracts,summary=support_contract))
    interpretation={
        'primary':'On4800queries,response operationalMSE.01103297 versus episode-support-mean.00747893. Prespecified mean-reference-minus-response gain-.00355403,CI95[-.00415151,-.00293188]. Response improves over native.02922419 andRAW.01423791 at pointmeans. Zero.01084342 is statistically unresolved versus response:gain-.00018955,CI95[-.00094600,.00065125]. Do not claim significantly worse than zero in this operational coordinate.',
        'directional_prior':'On4399queries with abs(mean teacher contrast)>=.005,expected agreement withfiveactual teacher signs is64.4238% forresponse,58.5849%native,59.0287%RAW. Always-positive74.1546% andepisode-mean73.7907% illustrate the selector directional prior. These are teacher-order agreements,not original-label accuracies. Their differences were not the prespecified primary test.',
        'correct_case':'On2242native-and-allteacher-original-correct queries,responseMSE.00773631,zero.00968154,episode-mean.00673082. Response beats zero descriptively:gain.00194523,CI95[.00007559,.00444870],but gainovermean-.00100550,CI95[-.00205475,.00024337] is unresolved. This qualifies any blanket statement that even the correct-case operational response is worse than zero. The prior full5class probability-MSE result remains unchanged.',
        'variation':'Posthoc exact accounting gives response-minus-mean error .00355403 = student within-episode variance .00574469 - twice covariance .00308301 + mean-bias difference .00089236. Covariance .00154151 hasCI95[.00125547,.00184396],with positive domain pointmeans. Some teacher-aligned image variation remains;the constant reference winning does not establish absence of image-specific information. Variance is not all noise and the terms are not causal shares.',
        'support_contract':'The support-only ideal-endpoint audit is reported separately. Original mixed-target fitting does not require exact pure-teacher pair-probability magnitude,even when order is preserved. Thus support operational error must not be mislabeled optimization failure,and pure-teacher query error is not automatically a violation of the trained target. Order,amplitude,endpoint fit and class utility remain distinct.',
        'finite16':'Common-reference andnormmatched remain overlapping16task secondary descriptions. Common query operationalMSE.01120613 versus constant.00830101,oldresponse.01061979,normmatched.01063460. Strict575case intervals are undefined when the fixed bootstrap has empty domain counts;do not substitute intervals or call this independent replication.',
        'decision':'Keep one support-to-query class-comparison chain. Evidence supports partial acquisition plus unreliable operational prediction relative to a simple constant onallqueries,but does not uniquely identify the cause. Do not add a shrinkage coefficient,ranking loss,projection ornewteacher based on this audit. Any targeted intervention must distinguish objective mismatch from limited coverage and neural extension,and test original-query classification separately.'
    }
    for p,h in reg['parent_hashes'].items():assert sha(p)==h
    report=dict(primary)
    report.update(date='2026-10-21',as_of_UTC=datetime.now(timezone.utc).isoformat(),run=str(RUN.relative_to(ROOT)),
        git_commit=reg['git_commit'],source_sha256=reg['source_sha256'],summary_sha256=sha(RUN/'summary.json'),
        variation=dict(result=str((RUN/'variation_summary.json').relative_to(ROOT)),sha256=sha(RUN/'variation_summary.json'),summary=variation['cohorts'],scope=variation['registration']['scope']),
        support_contract=support_contract,support_contract_result_sha256=sha(RUN/'support_contract.json'),
        support_fit={c:{'MSE':sum(e['support_training_fit'][c]['MSE'] for e in eps)/64,'zero':sum(e['support_training_fit'][c]['zero_MSE'] for e in eps)/64} for c in ['native','RAW_full','response']},
        interpretation=interpretation,new_method_claim=False,query_label_tuning=False,goal_complete=False)
    report['resources']['CPU_variation_accounting_seconds']=variation['resources']['CPU_analysis_seconds']
    report['resources']['CPU_reporting_seconds']=time.monotonic()-begin
    report['resources']['peak_host_RSS_bytes']=max(report['resources']['peak_host_RSS_bytes'],variation['resources']['peak_host_RSS_bytes'],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    assert sum(v for k,v in report['resources'].items() if k.startswith('CPU_'))<90
    assert report['resources']['peak_host_RSS_bytes']<2*1024**3
    write(RESULT,report)
    chainpath=ROOT/'experiments/results/kd_evidence_chain_20261020.json';chain=read(chainpath)
    chain['as_of_UTC']=report['as_of_UTC'];chain['status']='operational_comparison_gap_quantified_partial_transfer_preserved'
    chain['response_operational_readout']=dict(result=str(RESULT.relative_to(ROOT)),sha256=sha(RESULT),run=report['run'],status=report['status'],interpretation=interpretation)
    chain['single_active_question']='Which support constraints identify a transferable class comparison? The operational pair contrast partly transfers but remains less predictable than a support constant onallqueries;pure-teacher amplitude isnot the exact mixed-endpoint training contract. Separate target construction,question coverage,neural extension and original-classification utility before a finite modification.'
    chain['previous_goal_turn_classification']=dict(classification='progress',basis='Completed support-only target-order audit andpreserved its local scope;Page199 andcuratedrecord verified. Currentturn adds primary operational readout anddescriptive variance/contract accounting;noGPU.')
    if reg['config']['literature'] not in chain['literature_scope_files']:chain['literature_scope_files'].append(reg['config']['literature'])
    chain['goal_complete']=False;write(chainpath,chain)
    print(json.dumps(dict(result=str(RESULT.relative_to(ROOT)),support_contract=support_contract['response'],audit=support_contract['audit'],resources=report['resources'])),flush=True)


if __name__=='__main__':main()
