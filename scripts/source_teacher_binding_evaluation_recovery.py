"""Extract/evaluate already trained binding checkpoints; no training entrypoint."""
import argparse
import copy
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import source_teacher_binding_recovery as binding
ROOT=binding.ROOT
read,sha,create,put,check=binding.read,binding.sha,binding.create,binding.put,binding.check
PARENT=ROOT/'experiments/runs/20261024T134922_680027Z_source_teacher_binding_recovery'


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    begin=time.monotonic();old=check(PARENT,full=True);proc=read(PARENT/'process.json')
    assert proc['status']=='failed' and proc['stages'][-1]['stage']=='extract'
    assert proc['stages'][-2]['stage']=='fit' and proc['stages'][-2]['exit_code']==0
    assert not list(PARENT.glob('features_*.npy'))
    state=read(PARENT/'state.json');conditions=old['config']['source']['conditions']
    assert state['source_conditions_completed']==conditions
    prior_runs=[read(PARENT/'recovery_registration.json')['original_run'],str(PARENT.relative_to(ROOT))]
    processes=[read(ROOT/p/'process.json') for p in prior_runs]
    spent=sum(p['GPU_process_seconds'] for p in processes);assert 0<spent<1800
    for p in processes:
        for pid in [p['supervisor_pid'],*[s['pid'] for s in p['stages']]]:
            assert not Path('/proc',str(pid)).exists(),pid
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s extraction recovery preparation cap')))
    signal.alarm(120)
    import compare_adaptation
    from data.datamgr import TransformLoader
    transform=TransformLoader(224).get_composed_transform(aug=False)
    source_files=[]
    for c in conditions:
        rec=read(PARENT/f'source_{c}_record.json')
        assert rec['successful_optimizer_steps_range']==[512,512]
        assert rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
        source_files.append(f'source_{c}_record.json')
        for name,h in rec['output_hashes'].items():
            assert sha(PARENT/name)==h;source_files.append(name)
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_teacher_binding_evaluation_recovery')
    run.mkdir();(run/'source_code').mkdir()
    for name in ['source_schedule.npz','source_images.json','source_tasks.json','original_source_replay.json','gpu_smoke.json','metadata_erratum.json',*source_files]:
        os.link(PARENT/name,run/name)
    cfg=copy.deepcopy(old['config']);cfg['budget']['GPU_total_seconds']=1800-spent
    cfg['budget']['source_stage_seconds']=1800-spent;cfg['budget']['source_fits']=0
    sources=dict(old['source_hashes']);sources[str(Path(__file__).resolve())]=sha(Path(__file__))
    for i,p in enumerate(sources):shutil.copy2(p,run/'source_code'/f'{i:02d}_{Path(p).name}')
    inputs=dict(old['input_hashes'])
    for name in ['registration.json','process.json','state.json','recovery_registration.json','extract_stdout.log',*source_files]:
        inputs[str(PARENT/name)]=sha(PARENT/name)
    recovery=dict(UTC=datetime.now(timezone.utc).isoformat(),original_run=prior_runs[0],prior_runs=prior_runs,
        trained_parent_run=str(PARENT.relative_to(ROOT)),prior_GPU_seconds=spent,
        remaining_GPU_seconds=1800-spent,original_total_GPU_cap_seconds=1800,
        failure='Fresh extraction process missed clip_baseline/data import initialization;both512step fits had completed. No new4096image feature existed.',
        correction='Import the unchanged compare_adaptation module before TransformLoader,as the established CLIP extraction driver does. CPUimport check passed. Reuse byteidentical trained checkpoint files via hardlinks;no training entrypoint in this wrapper.',
        scientific_method_data_seeds_checkpoint_unchanged=True,new_source_fits=0,new_target_fits=0,
        original_pre_registration_config_sha256=sha(ROOT/'experiments/configs/source_teacher_binding_control.json'),
        reused_records_and_checkpoint_files=source_files,new_accuracy_outcomes_opened=False,
        no_automatic_retry_or_budget_extension=True)
    create(run/'recovery_registration.json',recovery)
    inputs[str(run/'recovery_registration.json')]=sha(run/'recovery_registration.json')
    (run/'git_status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    (run/'pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    reg=copy.deepcopy(old);reg.update(UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        source_hashes=sources,input_hashes=inputs,
        manifest_hashes={n:sha(run/n) for n in ['source_schedule.npz','source_images.json','source_tasks.json']},
        command=[sys.executable,*sys.argv],CPU_prepare_seconds=old['CPU_prepare_seconds']+time.monotonic()-begin,
        trained_parent_run=str(PARENT.relative_to(ROOT)),recovery_registration_sha256=sha(run/'recovery_registration.json'))
    create(run/'registration.json',reg)
    create(run/'state.json',dict(status='source_complete',source_conditions_completed=conditions,
        feature_banks_completed=[],failures=[],GPU_seconds=0,no_active_GPU_job=True,
        trained_checkpoints_reused=True,new_source_fits=0))
    signal.alarm(0);print(str(run.relative_to(ROOT)),flush=True)


def extract(run):
    import compare_adaptation
    binding.extract(run)

def supervise(run):
    cfg=check(run,full=True)['config']; assert read(run/'state.json')['status']=='source_complete'
    assert not (run/'process.json').exists(); b=cfg['budget']; begin=time.monotonic()
    rec=dict(status='running',supervisor_pid=os.getpid(),started_unix=time.time(),
        GPU_process_seconds_cap=b['GPU_total_seconds'],stages=[],peak_child_RSS_bytes=0,
        peak_observed_GPU_MiB=0,GPU_monitor_failures=0)
    create(run/'process.json',rec)
    for stage in ['extract']:
        cmd=[sys.executable,str(Path(__file__).resolve()),stage,'--run',str(run)]
        stage_begin=time.monotonic()
        with (run/f'{stage}_stdout.log').open('x') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            rec.update(active_stage=stage,child_pid=child.pid);put(run/'process.json',rec)
            print(dict(stage=stage,child_pid=child.pid,total_cap_seconds=b['GPU_total_seconds']),flush=True)
            last=0.
            while child.poll() is None:
                try:
                    s=Path(f'/proc/{child.pid}/status').read_text()
                    rss=int(next(v.split()[1] for v in s.splitlines() if v.startswith('VmRSS:')))*1024
                    rec['peak_child_RSS_bytes']=max(rec['peak_child_RSS_bytes'],rss)
                    if rss>b['host_RSS_GiB']*1024**3:rec['resource_violation']='host_RSS'
                    if time.monotonic()-last>5:
                        try:
                            out=subprocess.check_output(['nvidia-smi','-i',str(b['GPU_physical_index']),
                                '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
                            for line in out.splitlines():
                                pid,mb=[v.strip() for v in line.split(',')]
                                if pid==str(child.pid):
                                    rec['peak_observed_GPU_MiB']=max(rec['peak_observed_GPU_MiB'],int(mb))
                                    if int(mb)>b['GPU_process_cap_GiB']*1024:rec['resource_violation']='GPU_process_memory'
                        except (subprocess.SubprocessError,ValueError):rec['GPU_monitor_failures']+=1
                        last=time.monotonic()
                    if time.monotonic()-begin>=b['GPU_total_seconds']-1:rec['resource_violation']='GPU_process_wall_time'
                    if 'resource_violation' in rec:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=.5)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                except (FileNotFoundError,ProcessLookupError,StopIteration):pass
                time.sleep(.25)
            rec['stages'].append(dict(stage=stage,pid=child.pid,exit_code=child.returncode,
                                     seconds=time.monotonic()-stage_begin,command=cmd))
            rec['GPU_process_seconds']=time.monotonic()-begin
            if child.returncode:
                rec.update(status='failed',child_pid=None);put(run/'process.json',rec)
                state=read(run/'state.json');state.update(status='technical_failure',no_active_GPU_job=True)
                state['failures'].append(rec);put(run/'state.json',state)
                print(rec,flush=True);sys.exit(1)
            put(run/'process.json',rec)
    rec.update(status='completed',child_pid=None,GPU_process_seconds=time.monotonic()-begin)
    put(run/'process.json',rec);print(dict(status='GPU_completed',seconds=rec['GPU_process_seconds']),flush=True)
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=''
    result=subprocess.run([sys.executable,str(ROOT/'scripts/source_teacher_binding_analysis.py'),
        '--run',str(run)],env=env,timeout=b['CPU_analysis_seconds']+10)
    rec['CPU_analysis_exit_code']=result.returncode;put(run/'process.json',rec)
    if result.returncode:sys.exit(result.returncode)



def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','extract','supervise']);p.add_argument('--run');a=p.parse_args()
    if a.stage=='prepare':prepare();return
    run=(ROOT/a.run).resolve();{'extract':extract,'supervise':supervise}[a.stage](run)


if __name__=='__main__':main()
