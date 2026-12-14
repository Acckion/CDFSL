"""Preserve a terminal OOM attempt and register one budgeted allocator retry."""
from copy import deepcopy
from datetime import datetime,timezone
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from run_response_target_intervention import ROOT,read,write,sha


if __name__=='__main__':
    started=time.monotonic();parent=ROOT/'experiments/runs/20261021T085325_503627Z_response_target_intervention';old=read(parent/'metadata.json')
    assert old['status']=='technical_failure' and not old['formal_outcomes_opened'] and not (parent/'full_conditions.jsonl').exists()
    assert old['stages']['smoke']['status']=='completed' and old['stages']['replay_zero']['status']=='failed'
    assert old['stages']['replay_zero']['completed_fits']==0 and old['failures'][-1]['type']=='OutOfMemoryError'
    # The observed tool session is terminal with exit1; never infer this from metadata alone.
    handle=read(parent/'live_process_handle.json');assert handle['session_id']==87418
    handle.update(observed_status='terminal_from_write_stdin',exit_code=1);write(parent/'live_process_handle.json',handle)
    for p,h in old['source_hashes'].items():assert sha(ROOT/p)==sha(parent/'source'/p)==h
    for p,h in old['parent_hashes'].items():assert sha(p)==h
    for p,h in old['artifacts'].items():assert sha(parent/p)==h
    total=sum(v['elapsed_seconds'] for v in old['stages'].values());assert 0<total<7200
    resultpath=ROOT/'experiments/results/response_target_intervention_20261021.json';prior_report=read(resultpath);write(parent/'curated_before_recovery.json',prior_report)
    initial=deepcopy(old);initial.update(status='registered',stages={},failures=[])
    write(parent/'registered_metadata_reconstructed.json',initial);assert sha(parent/'registered_metadata_reconstructed.json')==prior_report['initial_metadata_sha256']
    cfg=deepcopy(old['config']);cfg['budget']['GPU_total_seconds_including_smoke_replay_full']=7200-total
    cfg['runtime_allocator_config']='expandable_segments:True'
    cfg['recovery']=dict(parent_run=str(parent.relative_to(ROOT)),parent_metadata_sha256=sha(parent/'metadata.json'),prior_GPU_seconds=total,cumulative_all_attempts_cap_seconds=7200,
        reason='Default allocator OOM at3GiB cap during zero-weight replay. Retain scientific settings,3GiB cap andfull replay gates. Rerun checks with expandable segments;allpast GPUtime remains charged. Noformal query outcomes opened.')
    cfgpath=ROOT/'experiments/configs/response_target_intervention_recovery.json';assert not cfgpath.exists();write(cfgpath,cfg)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_target_recovery');run.mkdir()
    shutil.copytree(parent/'source',run/'source');shutil.copytree(parent/'teacher',run/'teacher')
    for name in old['artifacts']:shutil.copyfile(parent/name,run/name)
    m=deepcopy(old);m.update(status='registered_recovery_CPU_reused',registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,stages={},failures=[],formal_outcomes_opened=False,
        CPU_prior_prepare_seconds=old['CPU_prepare_seconds'],CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv],prior_attempt=dict(run=str(parent.relative_to(ROOT)),metadata_sha256=sha(parent/'metadata.json'),GPU_seconds=total,terminal_exit_code=1),
        CPU_validation_reused_exact=True)
    additions=['scripts/register_response_target_recovery.py','scripts/run_response_target_recovery.py','scripts/audit_response_target_recovery.py',str(cfgpath.relative_to(ROOT))]
    for name in additions:
        dst=run/'source'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst);m['source_hashes'][name]=sha(ROOT/name)
    m['parent_hashes'][str(parent/'metadata.json')]=sha(parent/'metadata.json')
    write(run/'metadata.json',m);shutil.copyfile(run/'metadata.json',run/'registered_metadata.json')
    commands=['#!/usr/bin/env bash','set -euo pipefail','cd /home2/fbohan/CDFSL']
    for stage in ['smoke','replay_zero','replay_common','full']:
        commands.append('env CUDA_VISIBLE_DEVICES=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 bash scripts/run_python.sh scripts/run_response_target_recovery.py --run '+str(run.relative_to(ROOT))+' --stage '+stage)
    commands += ["env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 bash scripts/run_python.sh scripts/run_response_target_recovery.py --run "+str(run.relative_to(ROOT))+" --stage analyze",
        "env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 bash scripts/run_python.sh scripts/audit_response_target_intervention.py --run "+str(run.relative_to(ROOT)),
        "env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 bash scripts/run_python.sh scripts/audit_response_target_recovery.py --run "+str(run.relative_to(ROOT))]
    (run/'pipeline_command.sh').write_text('\n'.join(commands)+'\n')
    report=deepcopy(prior_report);report.update(status=m['status'],run=str(run.relative_to(ROOT)),configuration=str(cfgpath.relative_to(ROOT)),configuration_sha256=sha(cfgpath),initial_metadata_sha256=sha(run/'registered_metadata.json'),new_GPU_job_launched=False,
        original_configuration='experiments/configs/response_target_intervention.json',actual_settings=cfg,prior_attempt=m['prior_attempt'],CPU_prepare_seconds=m['CPU_prepare_seconds'],CPU_prior_prepare_seconds=m['CPU_prior_prepare_seconds'],
        pipeline=str((run/'pipeline_command.sh').relative_to(ROOT)),pipeline_sha256=sha(run/'pipeline_command.sh'),last_observed_stages={},formal_outcomes_opened=False)
    report.pop('process_session_id',None);write(resultpath,report)
    cpath=ROOT/'experiments/results/kd_evidence_chain_20261020.json';c=read(cpath);c['status']='response_target_allocator_recovery_registered';c['response_target_intervention'].update(run=report['run'],status=report['status'],sha256=sha(resultpath),new_GPU_job_launched=False,prior_attempt=m['prior_attempt']);c['response_target_intervention'].pop('process_session_id',None)
    c['next_finite_intervention'].update(path=report['configuration'],sha256=report['configuration_sha256'],run=report['run'],status=report['status'],new_GPU_job_launched=False,job_terminal=False);c['next_finite_intervention'].pop('process_session_id',None);write(cpath,c)
    print(json.dumps(dict(run=report['run'],status=m['status'],prior_GPU_seconds=total,remaining_GPU_seconds=7200-total,scientific_settings_unchanged=True)),flush=True)
