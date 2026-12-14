"""Recover only statistics after a recorded JSON scalar serialization error."""
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from source_teacher_state_coverage import summarize_task, aggregate
from teacher_reference_span import hwm


def main():
    start=time.monotonic();timer(120);run=Path(sys.argv[1]);reg=read(run/'registration.json');cfg=reg['config']
    failure=read(run/'technical_failure.json');assert failure['type']=='TypeError' and 'int64' in failure['message']
    assert not (run/'summary.json').exists()
    for p,s in reg['input_hashes'].items():assert sha(p)==s
    for p,s in reg['source_hashes'].items():assert sha(run/'source'/Path(p).name)==s
    assert sha(run/'scores.npz')==read(run/'scores_frozen_before_source_query_outcomes.json')['scores_sha256']
    sources=[Path(__file__),ROOT/'scripts/source_teacher_state_coverage.py',ROOT/'scripts/audit_source_teacher_state_coverage.py']
    (run/'recovery_source').mkdir()
    for p in sources:shutil.copy2(p,run/'recovery_source'/p.name)
    write(run/'recovery_registration.json',dict(reason=failure,command=[sys.executable,*sys.argv],
        source_hashes={str(p):sha(p) for p in sources},new_readout_fits=0,new_features=0,new_target_query_outcomes=0,
        original_sources_retained=True,explanation='Only convert NumPy count scalar to Python int; reuse saved score arrays without refitting.'))
    tasks=read(ROOT/cfg['paired_tasks_run']/'tasks.json')
    parent=read(ROOT/cfg['target_profiles_result']);tr=ROOT/parent['run'];profiles=read(tr/'support_profiles.json')
    with np.load(run/'scores.npz',allow_pickle=False) as z:bank={k:z[k] for k in z.files}
    rows=[]
    for t in tasks:
        for mode in ['uniform','similar']:
            k=t['task_id']+'__'+mode
            rows.append(summarize_task(t,mode,bank[k+'__teacher'],bank[k+'__frozen'],bank[k+'__full']))
    agg=aggregate(rows,profiles,cfg['datasets'])
    for split,expected in [('train',[82,60,17,5]),('validation',[41,30,5,6])]:
        a=agg[split]['modes']['uniform']['full_query']
        assert [a[k] for k in ['changes','rescues','breaks','outside_pair']]==expected
    start_registered=datetime.fromisoformat(reg['UTC']).timestamp()
    result=dict(status='completed_checked_after_serialization_recovery',aggregate=agg,episodes=rows,
        registration_sha256=sha(run/'registration.json'),scores_sha256=sha(run/'scores.npz'),
        target_support_profile_source=str(tr/'support_profiles.json'),
        resources=dict(CPU_wall_seconds=None,failed_original_CPU_wall_seconds='Not instrumented at exception; original120s timer cap applied.',
            registered_until_failure_artifact_elapsed_seconds=(run/'technical_failure.json').stat().st_mtime-start_registered,
            recovery_CPU_wall_seconds=time.monotonic()-start,recovery_peak_host_RSS_bytes=hwm(),
            original_real_teacher_heads=2240,original_real_frozen_heads=2688,recovery_head_fits=0,
            GPU_seconds=0,new_visual_forwards=0,new_neural_fits=0,new_risk_fits=0),
        recovery_registration_sha256=sha(run/'recovery_registration.json'),target_query_outcomes_read=False,
        confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',result);print(str(run.relative_to(ROOT)));print(agg)


if __name__=='__main__':main()
