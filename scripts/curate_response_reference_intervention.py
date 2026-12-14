"""Report the completed fixed intervention; no new fitting or selection."""
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261021T045611_685058Z_response_reference_intervention'
RESULT=ROOT/'experiments/results/response_reference_intervention_20261021.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('reporting CPU cap60seconds')))
    signal.setitimer(signal.ITIMER_REAL,60)
    m=read(RUN/'metadata.json');s=read(RUN/'summary.json');a=read(RUN/'audit.json');cfg=m['config']
    assert m['status']=='completed_audited' and a['status']=='passed'
    assert sha(RUN/'summary.json')==m['summary_sha256'] and sha(RUN/'audit.json')==m['audit_sha256']
    assert len(s['episodes'])==16 and all(len([e for e in s['episodes'] if e['dataset']==d])==4 for d in cfg['datasets'])
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(4,size=(8000,4,4))
    def matrix(c,k):return np.array([[e['metrics'][c][k] for e in s['episodes'] if e['dataset']==d] for d in cfg['datasets']])
    def stats(v,exponent=False):
        b=np.stack([v[i,draws[:,i]].mean(1) for i in range(4)]).mean(0)
        scalar=sum(sum(v[i,draws[:,i,j]] for j in range(4)) for i in range(4))/16
        np.testing.assert_allclose(b,scalar,atol=1e-12,rtol=0)
        f=np.exp if exponent else lambda x:x
        return dict(mean=float(f(v.mean())),CI95=f(np.quantile(b,[.025,.975])).tolist(),
             CI97_5_unadjusted=f(np.quantile(b,[.0125,.9875])).tolist(),
             by_dataset={d:dict(mean=float(f(v[i].mean())),CI95=f(v[i].mean()+np.array([-1,1])*1.96*v[i].std(ddof=1)/2).tolist()) for i,d in enumerate(cfg['datasets'])})
    for c in ['native','probability_normmatched','RAW_full','response']:
        measured=stats(matrix('common_reference','query_accuracy_pp')-matrix(c,'query_accuracy_pp'))
        np.testing.assert_allclose(measured['CI97_5_unadjusted'],s['accuracy_contrasts'][c]['family_CI97_5'],atol=1e-10,rtol=0)
    differences={c:{k:stats(matrix('common_reference',k)-matrix(c,k)) for k in ['query_probability_MSE','query_common_MSE','query_logodds_MSE']} for c in ['probability_normmatched','response']}
    gain={c:stats(matrix('common_reference','log_finite_gain_growth')-matrix(c,'log_finite_gain_growth'),True) for c in ['probability_normmatched','response']}
    fmatrix=lambda c:np.array([[e['fusion_accuracy_pp'][c] for e in s['episodes'] if e['dataset']==d] for d in cfg['datasets']])
    fusion={c:stats(fmatrix(c)-matrix('native','query_accuracy_pp')) for c in s['fixed_native_fusion']}
    changes={c:{k:sum(e['native_changes'][c][k] for e in s['episodes']) for k in ['breaks','rescues']} for c in s['metrics']}
    strata={name:dict(n=sum(e['strata'][name]['n'] for e in s['episodes']),correct={c:sum(e['strata'][name]['correct'][c] for e in s['episodes']) for c in s['metrics']}) for name in s['episodes'][0]['strata']}
    metric_keys=['query_accuracy_pp','support_probability_MSE','query_probability_MSE','query_probability_zero','support_common_MSE','query_common_MSE','query_common_zero','query_common_gain','support_logodds_MSE','query_logodds_MSE','query_logodds_zero','query_logodds_gain','support_mixed_KL']
    metrics={c:{k:ms[k] for k in metric_keys} for c,ms in s['metrics'].items()}
    for c,ms in metrics.items():
        ms['actual_finite_gain_growth']=stats(matrix(c,'log_finite_gain_growth'),True)
        ms['centered_logit_energy_growth']=stats(matrix(c,'log_centered_logit_energy_growth'),True)
        # Exact integer checks tie reported accuracy differences to original decisions.
        assert abs((changes[c]['rescues']-changes[c]['breaks'])/1200*100-(ms['query_accuracy_pp']['mean']-metrics['native']['query_accuracy_pp']['mean']))<1e-10
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;assert peak<2*1024**3
    shutil.copyfile(__file__,RUN/'reporting_source.py')
    report=dict(status='completed_arithmetic_audited',reported_UTC=datetime.now(timezone.utc).isoformat(),
        source_sha256=sha(__file__),parent_summary_sha256=sha(RUN/'summary.json'),parent_audit_sha256=sha(RUN/'audit.json'),
        derived_scope='Descriptive paired contrasts of registered endpoint metrics and fixed fusion; not additional primary tests or independent confirmation. Additional97.5percent intervals are unadjusted descriptive intervals, not a new controlled family.',
        reporting_scope_corrections='Archived reporting_v1.json and reporting_source_v1.py: completion-outcome status is separated from the preserved preformal status; extra descriptive97.5percent intervals are no longer labeled as a primary family. Original numerical outputs and scientific settings unchanged.',
        acquisition_MSE_differences=differences,actual_gain_growth_ratios=gain,fixed_fusion_minus_native=fusion,
        scalar_bootstrap_and_original_primary_intervals_verified=True,CPU_seconds=time.monotonic()-start,peak_host_RSS_bytes=peak,
        budget=dict(CPU_seconds=60,host_GiB=2,GPU_seconds=0,new_fits=0),command=[sys.executable,*sys.argv])
    write(RUN/'reporting.json',report)
    record=read(RESULT);record.update(status='completed_audited',completed_UTC=datetime.now(timezone.utc).isoformat(),
        metrics=metrics,accuracy_contrasts=s['accuracy_contrasts'],native_changes=changes,strata=strata,
        fixed_native_fusion=s['fixed_native_fusion'],derived_descriptive=report,
        audit=a,actual_resources=dict(GPU_total_seconds=a['GPU_total_seconds'],GPU_total_minutes=a['GPU_total_seconds']/60,
            GPU_stage_peak_reserved_bytes=max(v['peak_GPU_reserved_bytes'] for v in m['stages'].values()),
            GPU_stage_peak_host_RSS_bytes=max(v['peak_host_RSS_bytes'] for v in m['stages'].values()),
            CPU_prepare_seconds=m['CPU_prepare_seconds'],CPU_analysis_seconds=m['CPU_analysis_seconds'],CPU_audit_seconds=a['CPU_seconds'],CPU_reporting_seconds=report['CPU_seconds']),
        provenance=dict(git_commit=m['git_commit'],summary_sha256=sha(RUN/'summary.json'),audit_sha256=sha(RUN/'audit.json'),
            reporting_sha256=sha(RUN/'reporting.json'),reporting_source_sha256=sha(__file__),source_hashes=m['source_hashes'],tasks_sha256=m['artifacts']['tasks.json'],inputs_sha256=m['artifacts']['inputs.json']),
        interpretation=dict(
            manipulation='Common supportMSE.007883 versus normmatched.088676 and archivedresponse.153678;query1.40505 exceeds zero1.14039. Label-conditioned query zero-minus-common is-.264661,CI95[-.379519,-.148571]. Support fitting succeeds,query repair not established.',
            mechanism='Actual gain growth2.72691 versus normmatched2.18311 and response2.17058. Analytic shared-mode invariance did not reduce the observed original-state gain shift. This finite candidate doesnot validate the proposed repair;the earlier state-distribution diagnostic remains valid and not a sufficient classification explanation.',
            classification='Common65.25 versus native66.6667,normmatched65,RAW65.5833,response66.1667. Primary common-minus-native-1.41667pp,97.5CI[-3.33333,.58333];common-minus-normmatched+.25,[-1,1.41667]. No superiority,equivalence or confidently negative native effect established. The+.5pp practical reference is not excluded by the native interval.',
            decision_preservation='Common breaks80native-correct andrescues63native-wrong decisions. Among575native-and-allteacher-correct queries,it breaks21 versus13normmatched,18response,15RAW. Parallel initializations,not sequentialforgetting;descriptive counts do not uniquely identify parameter interference.',
            cohort='All16previously inspected development tasks. Do not compare their means directly with the prior64task macro or promote ChestX pointgain as confirmed four-domain benefit.',
            research_decision='No automatic expansion or tuning of this fixed coordinate candidate. Retain one question: why support-fitted evidence-change constraints fail to generalize. Do not infer that fully acquired useful knowledge was merely unused,or reject the broad comparative-learning route. No new finite intervention registered.'))
    record['preformal_checks']['formal_outcomes_opened']=False
    record['formal_outcomes_opened']=True
    write(RESULT,record)
    m.update(reporting_sha256=sha(RUN/'reporting.json'));write(RUN/'metadata.json',m)
    state=read(ROOT/'experiments/results/kd_evidence_chain_20261020.json')
    state['status']='common_reference_finite_audited_query_gap_persists'
    state['next_finite_intervention'].update(status='completed_audited',job_terminal=True)
    state['response_reference_intervention'].update(status='completed_audited',sha256=sha(RESULT),interpretation=record['interpretation'])
    state['single_active_question']='Why do support-fitted evidence-change constraints fail to predict new-image changes? Common-reference invariance and matched output strength have now been tested without repairing that gap. Consolidate the behavior and supervision contract before another finite intervention.'
    write(ROOT/'experiments/results/kd_evidence_chain_20261020.json',state)
    write(RUN/'live_process_handle.json',dict(exec_session_id=61265,status='terminal_exit0',observed_UTC=datetime.now(timezone.utc).isoformat(),all_stages_completed=True,audit_passed=True))
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=record['status'],acquisition_MSE_differences=differences,actual_gain_growth_ratios=gain,resources=record['actual_resources']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
