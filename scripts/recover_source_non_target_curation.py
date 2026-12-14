"""Bounded CPU-only repair of an auditor integer overflow; all experiment outputs immutable."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261025T054134_079082Z_source_non_target_identity_control'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_text())


def save(p,d):
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';cap=60.
    reg=read(RUN/'registration.json');process=read(RUN/'process.json');assert process['status']=='completed' and process['CPU_analysis_exit_code']==0
    assert not (RUN/'curation.json').exists() and not (ROOT/'experiments/results/source_non_target_identity_accuracy_20261025.tsv').exists()
    original=ROOT/'scripts/curate_source_non_target_identity.py';safe=ROOT/'scripts/curate_source_non_target_identity_int64.py'
    assert sha(original)==reg['source_hashes'][str(original)]
    old='frequency=np.zeros((4000,224),dtype=np.int16)';new='frequency=np.zeros((4000,224),dtype=np.int64)'
    code=original.read_text();assert code.count(old)==1
    with safe.open('x') as f:f.write(code.replace(old,new))
    assert safe.read_text().replace(new,old)==code
    immutable=[RUN/n for n in ['registration.json','process.json','state.json','analysis.json','scores.npz','source_A_scores.npy',
        'per_unique_query_image_counts.npz','source_schedule.npz','non_target_assignments.npz','features_frozen_before_correctness.json','scores_frozen_before_correctness_join.json']]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in immutable}
    stamp=datetime.now(timezone.utc).isoformat()
    command=[sys.executable,str(safe),'--run',str(RUN)]
    recovery=dict(UTC=stamp,status='registered_before_CPU_curation_repair',original_auditor=str(original.relative_to(ROOT)),original_auditor_sha256=sha(original),
        safe_auditor=str(safe.relative_to(ROOT)),safe_auditor_sha256=sha(safe),repair_driver_sha256=sha(Path(__file__).resolve()),
        observed_original_failure=dict(session_id=76477,exit_code=1,location='line63 interval assertion',
            actual_error_excerpt='Max absolute difference: 1.39133417; x: array([-0.593029, 1.423886]); y: array([-0.518566, 0.032552])',
            mechanism='int16 frequency@int16 counts remains int16,so multiplying by100 canoverflow before division. Perclass2688correct*100wraps to6656 ratherthan268800.'),
        exact_code_change=dict(old=old,new=new,other_code_changes=False),immutable_artifact_sha256=hashes,
        original_audit_actual_seconds=None,original_audit_conservative_charge_seconds=reg['config']['budget']['CPU_audit_seconds'],
        recovery_CPU_total_seconds_cap=cap,resource_scope='A separatelybounded60second CPU-only auditor repair,including registration/import/checks. Originalfailedaudit charged itsfull180secondcap because exactruntimewasnotrecorded. No extraGPUbudget,sourcefit,readout,bootstrapdraw,interval,threshold,toleranceor scientificsetting change.',
        command=command,new_GPU_seconds=0,new_fits=0,goal_complete=False)
    save(RUN/'curation_recovery_registration.json',recovery)
    remaining=cap-(time.monotonic()-begin);assert remaining>0
    with (RUN/'curation_recovery_stdout.log').open('x') as log:
        try:result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=remaining)
        except subprocess.TimeoutExpired:
            save(RUN/'curation_recovery.json',dict(status='failed_resource_cap',CPU_wall_seconds=time.monotonic()-begin,GPU_seconds=0,new_fits=0));raise
    assert result.returncode==0,(result.returncode,str(RUN/'curation_recovery_stdout.log'))
    for name,h in hashes.items():assert sha(ROOT/name)==h,name
    cur=read(RUN/'curation.json');assert cur['curator_sha256']==sha(safe) and cur['intervals_replayed']==4
    elapsed=time.monotonic()-begin;assert elapsed<=cap
    save(RUN/'curation_recovery.json',dict(status='passed_CPU_auditor_dtype_repair',UTC=datetime.now(timezone.utc).isoformat(),
        recovery_registration_sha256=sha(RUN/'curation_recovery_registration.json'),safe_auditor_sha256=sha(safe),
        original_auditor_unchanged=sha(original)==reg['source_hashes'][str(original)],all_immutable_artifacts_unchanged=True,
        CPU_wall_seconds=elapsed,CPU_seconds_cap=cap,original_audit_actual_seconds=None,original_audit_conservative_charge_seconds=180,
        new_GPU_seconds=0,new_fits=0,original_scientific_settings_changed=False,goal_complete=False))
    print(json.dumps(dict(status='passed_CPU_auditor_dtype_repair',CPU_wall_seconds=elapsed,all_original_outputs_unchanged=True,curation=cur)),flush=True)


if __name__=='__main__':main()
