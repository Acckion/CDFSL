"""Finish the CPU audit after a metadata NameError, preserving the verified partial table."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import runpy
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
    begin=time.monotonic();cap=60.;assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    first=read(RUN/'curation_recovery_registration.json');reg=read(RUN/'registration.json')
    assert read(RUN/'process.json')['status']=='completed' and not (RUN/'curation.json').exists()
    for name,h in first['immutable_artifact_sha256'].items():assert sha(ROOT/name)==h,name
    original=ROOT/first['original_auditor'];previous=ROOT/first['safe_auditor'];safe=ROOT/'scripts/curate_source_non_target_identity_int64_complete.py'
    assert sha(original)==first['original_auditor_sha256']==reg['source_hashes'][str(original)]
    assert sha(previous)==first['safe_auditor_sha256']
    failure_log=RUN/'curation_recovery_stdout.log';assert 'NameError: name \'Path\' is not defined' in failure_log.read_text()
    save(RUN/'curation_recovery_failure.json',dict(UTC=datetime.now(timezone.utc).isoformat(),status='failed_at_audit_receipt_metadata',
        supervisor_session=73868,exit_code=1,child_error="NameError: name 'Path' is not defined",location='line73 after allfourintervalassertions and tablewrite',
        failure_stdout_path=str(failure_log.relative_to(ROOT)),failure_stdout_sha256=sha(failure_log),
        original_recovery_actual_seconds=None,original_recovery_conservative_charge_seconds=60,
        source_or_prediction_failure=False,new_GPU_seconds=0,new_fits=0))
    code=previous.read_text();old="assert not table.exists();table.write_text('\\n'.join(rows)+'\\n')"
    new="expected_table='\\n'.join(rows)+'\\n'\n    if table.exists():assert table.read_text()==expected_table\n    else:table.write_text(expected_table)"
    assert code.count('import resource\n')==1 and code.count(old)==1
    fixed=code.replace('import resource\n','import resource\nfrom pathlib import Path\n').replace(old,new)
    with safe.open('x') as f:f.write(fixed)
    assert safe.read_text().replace('import resource\nfrom pathlib import Path\n','import resource\n').replace(new,old)==code
    namespace=runpy.run_path(str(safe),run_name='audit_import_smoke');assert namespace['Path'] is Path
    table=ROOT/'experiments/results/source_non_target_identity_accuracy_20261025.tsv';assert table.exists()
    immutable={**first['immutable_artifact_sha256'],str(table.relative_to(ROOT)):sha(table)}
    command=[sys.executable,str(safe),'--run',str(RUN)]
    rr=dict(UTC=datetime.now(timezone.utc).isoformat(),status='registered_before_audit_receipt_completion',
        original_auditor=str(original.relative_to(ROOT)),original_auditor_sha256=sha(original),
        safe_auditor=str(safe.relative_to(ROOT)),safe_auditor_sha256=sha(safe),prior_dtype_safe_auditor=str(previous.relative_to(ROOT)),prior_dtype_safe_auditor_sha256=sha(previous),
        completion_driver_sha256=sha(Path(__file__).resolve()),prior_registration_sha256=sha(RUN/'curation_recovery_registration.json'),
        prior_failure_receipt_sha256=sha(RUN/'curation_recovery_failure.json'),
        code_changes=[dict(old='import resource\n',new='import resource\nfrom pathlib import Path\n'),dict(old=old,new=new)],
        scientific_arithmetic_unchanged_from_int64_repair=True,partial_table_will_be_verified_not_overwritten=True,immutable_artifact_sha256=immutable,
        CPU_total_seconds_cap=cap,original_audit_conservative_charge_seconds=180,failed_prior_recovery_conservative_charge_seconds=60,
        scope='CPU-only metadata/import and partial-table recovery. Repeat alloriginalauditchecks with the sameint64arithmetic. No scientificoutput,tolerance,bootstrap,trainingorGPUchange.',
        command=command,new_GPU_seconds=0,new_fits=0,goal_complete=False)
    save(RUN/'curation_completion_registration.json',rr)
    remaining=cap-(time.monotonic()-begin);assert remaining>0
    with (RUN/'curation_completion_stdout.log').open('x') as log:proc=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=remaining)
    assert proc.returncode==0,(proc.returncode,str(RUN/'curation_completion_stdout.log'))
    for name,h in immutable.items():assert sha(ROOT/name)==h,name
    cur=read(RUN/'curation.json');assert cur['curator_sha256']==sha(safe) and cur['intervals_replayed']==4
    elapsed=time.monotonic()-begin;assert elapsed<=cap
    save(RUN/'curation_recovery.json',dict(status='passed_CPU_auditor_dtype_repair',UTC=datetime.now(timezone.utc).isoformat(),
        recovery_registration_path='curation_completion_registration.json',recovery_registration_sha256=sha(RUN/'curation_completion_registration.json'),
        safe_auditor_sha256=sha(safe),original_auditor_unchanged=True,all_immutable_artifacts_unchanged=True,
        partial_table_unchanged=True,import_smoke_passed=True,CPU_wall_seconds=elapsed,CPU_seconds_cap=cap,
        original_audit_actual_seconds=None,original_audit_conservative_charge_seconds=180,failed_first_recovery_actual_seconds=None,failed_first_recovery_conservative_charge_seconds=60,
        new_GPU_seconds=0,new_fits=0,original_scientific_settings_changed=False,goal_complete=False))
    print(json.dumps(dict(status='passed_CPU_audit_and_metadata_completion',CPU_wall_seconds=elapsed,all_original_outputs_unchanged=True,curation=cur)),flush=True)


if __name__=='__main__':main()
