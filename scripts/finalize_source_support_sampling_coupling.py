"""Archive the verified sampler mechanism without selecting another intervention."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261025T034034_411817Z_source_support_sampling_coupling'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def main():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('ten second metadata cap')))
    signal.setitimer(signal.ITIMER_REAL,10)
    r,a,p,reg,env=[read(RUN/n) for n in ['result.json','curation.json','page_receipt.json','registration.json','environment_clarification.json']]
    assert a['status']=='independently_curated' and a['result_sha256']==sha(RUN/'result.json')
    assert a['curator_sha256']==sha(ROOT/'scripts/curate_source_support_sampling_coupling.py')
    assert a['independent_SVD_heads']==9216 and a['bootstrap_intervals_independently_replayed']==6
    assert a['four_view_Gram_covariance_max_error']<2e-12
    assert r['resources']['CPU_seconds']<120 and a['CPU_seconds']<120 and r['resources']['GPU_seconds']==0
    assert a['peak_RSS_bytes']<=3*1024**3 and r['resources']['peak_RSS_bytes']<=3*1024**3
    assert p['page_id']=='page_6ac3de6c4d6481918242dc9b30133dbe' and p['readback_exact'] and p['kind']=='completed_source_support_sampling_coupling'
    for rel,h in env['actual_parent_environment_files_sha256'].items():assert sha(ROOT/rel)==h
    watched={'source_support_sampling_coupling.py','curate_source_support_sampling_coupling.py'};live=[]
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            args=(entry/'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(Path(arg).name in watched for arg in args):live.append(entry.name)
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    assert not live,live
    now=datetime.now(timezone.utc).isoformat();d=r['summaries']['Qwen_self']['disjoint'];i=r['summaries']['Qwen_self']['independent']
    note=dict(UTC=now,status='finite_pool_dependence_verified_accuracy_mediation_unresolved',
        evidence=str((RUN/'result.json').relative_to(ROOT)),literature='docs/literature/support_sampling_coupling_scope_20261025.json',
        exact_identity='For fixed finite pool N,uniform disjoint k-subsets: E[mean(B)|A]-mu=-k/(N-k)*(mean(A)-mu); Cov(mean(A),mean(B))/Var(mean(A))=-k/(N-k),when variance is nonzero.',
        actual_source_setting=dict(pool_after_excluding_query=27,shots=5,centroid_ratio=-5/22,all512tasks_verified=r['exact_checks']),
        teacher_probability_result=dict(primary=r['primary'],disjoint_normalized_cross_covariance=d['cross_over_same'],
            independent_normalized_cross_covariance=i['cross_over_same'],
            probability_pair_mean_variance_disjoint=d['pair_mean_covariance'],probability_pair_mean_variance_independent=i['pair_mean_covariance']),
        findings=[
            'Forced disjoint support does not implement independent teacher/student reference estimation,conditional on the same finite pool. Actual nonlinear teacher probabilities show negative cross-covariance under exclusion;the independent-set control is close to zero.',
            'This property persists in teacher/student output covariance for the frozenbaseline and allfourselected trainedstudents. The matched>mean>crossed response-coupling ordering remains in both sampling policies on these16source tasks;the sampling result does not explain that ordering away.',
            'The completed matched-versus-crossed classification contrast remains a valid comparison under its fixed disjoint sampling law. Sampling is an effect-modifying candidate,not a newly discovered imbalance between those original arms.',
            'The diagnosis establishes dependence of the supervision/response statistic,not that teacher fluctuations are errors relative to truth,that crossing caused its accuracy gain through this dependence,or that averaging must improve classification.',
            'Independent support draws can overlap each other by chance while both exclude every query. Independence here is conditional on the fixed finite image pool;shared pretrained bias and superpopulation uncertainty are not removed.',
            'The raw1024label-only source fit and its lower novel accuracy leave ordinary regularization a live competitor. Teacher-specific improvement over a strong matched label baseline remains unestablished.',
            'The finite-population identity is standard sampling algebra. The diffusion paper supplies a dependence-versus-marginal analogy;its Gaussian symmetry/variance theorems are not applied to ridge classification. A positive nonlinear toy covariance explicitly prevents claiming that all disjoint-set statistics are negatively correlated.'
        ],
        implication='Before attributing crossed-supervision accuracy to removing uselesssupport dependence,the relevant causal check is whether its advantage survives independently sampled support pairs. No such training is launched or selected as a new method here;strong-label-baseline and target-adaptation gaps remain.',
        boundaries=[r['boundary'],r['uncertainty'],'Source test20classes remain untouched. No additional validation/target images,teacher forwards,new modules,filters,coefficients or checkpoint selection.'],
        resources=dict(compute_CPU_seconds=r['resources']['CPU_seconds'],audit_CPU_seconds=a['CPU_seconds'],GPU_seconds=0,new_neural_fits=0,new_target_fits=0,no_live_workers=True),
        page_record=p,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    dest=ROOT/'experiments/results/source_support_sampling_coupling_20261025.json';npth=ROOT/'experiments/results/source_support_sampling_coupling_mechanism_note_20261025.json'
    save(dest,dict(**r,independent_curation=a,page_record=p,metadata_clarification=env));save(npth,note)
    artifacts=[RUN/n for n in ['registration.json','sampling_frozen.json','responses_frozen_before_summaries.json','smoke.json','result.json','curation.json','page_receipt.json','environment_clarification.json']]
    artifacts += [dest,npth,ROOT/a['table'],Path(__file__).resolve()]
    receipt=dict(UTC=now,status='completed_and_curated',run=str(RUN.relative_to(ROOT)),evidence=str(npth.relative_to(ROOT)),
        command=[sys.executable,*sys.argv],resources=note['resources'],metadata_CPU_cap_seconds=10,
        metadata_CPU_seconds_before_write=time.monotonic()-begin,closed_compute_session=1227,closed_audit_session=61691,
        artifact_sha256={str(path.relative_to(ROOT)):sha(path) for path in artifacts},page_record=p,no_live_workers=True,goal_complete=False)
    save(RUN/'completed_research_unit_receipt.json',receipt)
    path=ROOT/'experiments/results/kd_evidence_chain_20261020.json';ledger=read(path)
    aliases={k:ledger[k] for k in ['single_main_question','active_question','single_active_question','single_active_mechanism_question']};assert len(set(aliases.values()))==1
    previous=ledger['latest_goal_turn_audit'];ledger['sampling_coupling_precompletion_goal_audit_20261025']=previous
    unit=dict(name='source_support_sampling_coupling',status='completed_and_curated',run=str(RUN.relative_to(ROOT)),resources=note['resources'],
        no_live_workers=True,GPU_session_id=None,CPU_session_id=None,goal_complete=False)
    ledger['active_research_unit']=unit;ledger['last_completed_research_unit']={**unit,'completion_receipt':str((RUN/'completed_research_unit_receipt.json').relative_to(ROOT))}
    ledger['latest_interpretation']=str(npth.relative_to(ROOT))
    ledger['source_support_sampling_coupling_completed_20261025']=dict(result=str(dest.relative_to(ROOT)),mechanism_note=str(npth.relative_to(ROOT)),
        receipt=str((RUN/'completed_research_unit_receipt.json').relative_to(ROOT)),primary=r['primary'],page_record=p,goal_complete=False)
    ledger['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification=previous['classification'],
        new_evidence='Verified finitepoolcentroidanti-dependence in all512source contexts and measured its propagation to realteacher probabilities against independentlydrawn support,using9216independentSVDhead checks. This changes the required causalcontrol before any accuracy-mechanism attribution.',
        evidence=str(npth.relative_to(ROOT)),new_target_fits=0,no_live_workers=True,major_progress_claim=False,goal_complete=False)
    ledger['pending_mechanism_control']={**unit,'config':'experiments/configs/source_support_sampling_coupling.json',
        'neural_run_launched':False,'next_safe_action':'Consolidate the sampling effect modifier with the stronglabelbaseline issue. Any independentpair finite-training contrast requires a separate fourpartcard,frozen protocol and resource budget;no automatic coefficient,filter,module,seed or horizon sweep.'}
    ledger['page_record']=p;ledger['latest_page_record']=p;ledger['pending_page_sync']=None;ledger['as_of_UTC']=now
    assert {k:ledger[k] for k in aliases}==aliases
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(ledger,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(status='completed_and_curated',primary=r['primary'],resources=note['resources'],goal_complete=False)))

if __name__=='__main__':main()
