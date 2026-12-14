"""User-approved resource continuation; preserve every completed forward output."""
import inspect
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

import source_target_bundle_crossing as original
from source_visual_relation_kd import ROOT, read, write, sha
from resume_source_visual_relation_kd import is_live

RUN=ROOT/'experiments/runs/20261024T083330_256324Z_source_target_bundle_crossing'


def patched_source():
    source=inspect.getsource(original.gpu)
    changes=[
        ('    output_records={};smoke=[]',
         "    output_records={(r['task_id'],r['corner']):r for r in read(run/'pre_resume_records.json')};smoke=[]\n"
         "    replay_key=(tasks[0]['task_id'],'S0_A0');replayed=set()"),
        ('        if key in output_records:return',
         '        if key in output_records and (key!=replay_key or key in replayed):return'),
        ("        path=run/'outputs'/", 
         "        if key in output_records:\n"
         "            with np.load(run/output_records[key]['output']) as prior:\n"
         "                np.testing.assert_array_equal(logits,prior['joint_logits'])\n"
         "                np.testing.assert_array_equal(features,prior['joint_features'])\n"
         "            replayed.add(key)\n"
         "            write(run/'resume_gpu_smoke.json',dict(status='native_completed_corner_replayed_bitexact',task_id=task['task_id'],corner=corner,new_training_fits=0))\n"
         "            return\n"
         "        path=run/'outputs'/"),
        ("write(run/'gpu_smoke.json',", "write(run/'resume_inherited_diagonal_proof.json',"),
        ("status='all8diagonal_outputs_bitexact_before_crossed_forwards'",
         "status='original8diagonal_proofs_inherited_and_native_corner_replayed'"),
        ('    for task in tasks:\n        pixels=pixels_for(task);bundles=bundles_for(task)\n        for s in [0,1]:',
         "    assert replay_key in replayed\n"
         "    for task in [t for t in tasks if any((t['task_id'],c) not in output_records for c in CORNERS)]:\n"
         "        pixels=pixels_for(task);bundles=bundles_for(task)\n"
         "        for s in [0,1]:\n"
         "            if all((task['task_id'],f'S{s}_A{a}') in output_records for a in [0,1]):continue")
    ]
    for old,new in changes:
        assert source.count(old)==1,old
        source=source.replace(old,new)
    return source


def register():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    original.check(RUN);process=read(RUN/'process.json')
    assert process['status']=='GPU_failed' and process['resource_violation']=='process_wall_time'
    assert not is_live(process['child_pid']) and not is_live(process['supervisor_pid'])
    assert read(RUN/'gpu_smoke.json')['status']=='all8diagonal_outputs_bitexact_before_crossed_forwards'
    assert not (RUN/'resume_registration.json').exists()
    records=read(RUN/'records.json')
    for row in records:assert sha(RUN/row['output'])==row['output_sha256']
    write(RUN/'pre_resume_records.json',records);write(RUN/'pre_resume_state.json',read(RUN/'state.json'))
    orphans=[];known={str((RUN/r['output']).resolve()) for r in records}
    for path in (RUN/'outputs').glob('*.npz'):
        if str(path.resolve()) in known:continue
        dest=RUN/'interrupted_unrecorded_outputs'/path.name;dest.parent.mkdir(exist_ok=True);assert not dest.exists()
        orphans.append(dict(path=str(path.relative_to(RUN)),sha256=sha(path),bytes=path.stat().st_size))
        shutil.move(path,dest)
    source=patched_source();(RUN/'source_code/resumed_GPU_function.py').write_text(source)
    shutil.copy2(__file__,RUN/'source_code/resume_bundle_crossing.py')
    write(RUN/'resume_registration.json',dict(status='registered_user_approved_budget_continuation',UTC=datetime.now(timezone.utc).isoformat(),
        authority='User:追加最多15分钟，补齐80个任务（推荐）',approved_total_GPU_process_seconds=1500,
        prior_GPU_process_seconds=process['wall_seconds'],remaining_GPU_process_seconds=1500-process['wall_seconds'],
        original_process=process,preserved_corners=len(records),original_smoke_proof_sha256=sha(RUN/'gpu_smoke.json'),
        prefix_sha256=sha(RUN/'pre_resume_records.json'),resumer_sha256=sha(__file__),
        rewritten_function_sha256=sha(RUN/'source_code/resumed_GPU_function.py'),
        original_script_sha256=sha(Path(original.__file__)),orphans_preserved=orphans,
        changes='Loadandverifycompletedrecords,skiptheirforwards,replayonenativediagonalbitexact;reuseoriginal8diagonalproofs. '
                'OriginalGPUcomputation,source/adapters,pixels,readoutsandfixedCPUanalysisunchanged.',
        live_guard_handoff_attempt='Notstarted:originalguardwasalreadyterminal;noGPUorprotocolmutationoccurred.',
        new_training_fits=0,partial_query_outcomes_opened=False,goal_complete=False))
    write(RUN/'state.json',dict(status='approved_resume_registered',corners_completed=len(records),planned_corners=320,new_training_fits=0))
    print(dict(preserved_corners=len(records),remaining_GPU_process_seconds=1500-process['wall_seconds']),flush=True)


def verify():
    reg=read(RUN/'resume_registration.json')
    assert sha(__file__)==reg['resumer_sha256']
    assert sha(Path(original.__file__))==reg['original_script_sha256']
    assert sha(RUN/'pre_resume_records.json')==reg['prefix_sha256']
    assert sha(RUN/'gpu_smoke.json')==reg['original_smoke_proof_sha256']
    assert sha(RUN/'source_code/resumed_GPU_function.py')==reg['rewritten_function_sha256']
    for row in read(RUN/'pre_resume_records.json'):assert sha(RUN/row['output'])==row['output_sha256']
    return reg


def gpu():
    verify();namespace=dict(original.__dict__)
    # Execute a saved, audited copy of our own pinned function. This changes
    # only completed-output reuse and resource continuation, never model math.
    exec(compile((RUN/'source_code/resumed_GPU_function.py').read_text(),str(RUN/'source_code/resumed_GPU_function.py'),'exec'),namespace)
    namespace['gpu'](RUN)


def supervise():
    reg=verify();assert not (RUN/'resume_process.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'gpu']
    with (RUN/'resume_GPU_stdout.log').open('x') as log:
        started=time.monotonic();child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        result=dict(status='GPU_running',child_pid=child.pid,supervisor_pid=os.getpid(),command=command,
            started_unix=time.time(),peak_child_RSS_bytes=0,wall_seconds_cap=reg['remaining_GPU_process_seconds'],
            approved_total_GPU_process_seconds=1500,preserved_corners=reg['preserved_corners'])
        write(RUN/'resume_process.json',result)
        while child.poll() is None:
            path=Path(f'/proc/{child.pid}/status')
            if path.exists():
                rss=next((int(x.split()[1])*1024 for x in path.read_text().splitlines() if x.startswith('VmRSS:')),0)
                result['peak_child_RSS_bytes']=max(result['peak_child_RSS_bytes'],rss)
                if rss>6*1024**3:result['resource_violation']='host_RSS'
            if time.monotonic()-started>=reg['remaining_GPU_process_seconds']-1:result['resource_violation']='amended_cumulative_GPU_time'
            if 'resource_violation' in result:
                os.killpg(child.pid,signal.SIGKILL);child.wait();break
            time.sleep(.25)
        result.update(status='GPU_completed' if child.returncode==0 else 'GPU_failed',exit_code=child.returncode,
            wall_seconds=time.monotonic()-started,total_GPU_process_seconds=reg['prior_GPU_process_seconds']+time.monotonic()-started)
        write(RUN/'resume_process.json',result)
    if child.returncode:raise RuntimeError('ResumedGPUworkerfailed;noautomaticretry')
    assert result['total_GPU_process_seconds']<=1500
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
    with (RUN/'resume_CPU_analysis.log').open('x') as log:
        rc=subprocess.run([sys.executable,str(Path(original.__file__).resolve()),'evaluate','--run',str(RUN)],
                          env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120).returncode
    result.update(status='completed_fixed_analysis' if rc==0 else 'CPU_analysis_failed',CPU_analysis_exit_code=rc)
    write(RUN/'resume_process.json',result)
    if rc:raise RuntimeError('Originalfixedanalysisfailed;noautomaticretry')
    final=read(RUN/'records.json');prefix=read(RUN/'pre_resume_records.json');index={(r['task_id'],r['corner']):r for r in final}
    assert len(final)==320 and all(index[r['task_id'],r['corner']]==r for r in prefix)
    result['all_preserved_records_exact']=True;write(RUN/'resume_process.json',result);print(result,flush=True)


if __name__=='__main__':
    {'register':register,'supervise':supervise,'gpu':gpu}[sys.argv[1]]()
