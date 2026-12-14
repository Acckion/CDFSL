"""One registered memory-loading recovery, charged to the original GPU budget."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import source_new_image_runtime as runtime
from source_new_image_runtime import ROOT,QWEN_PYTHON,read,sha,put,create


def check(run,full=False):
    reg=runtime.check(run,full=full)
    recovery=read(run/'recovery_registration.json')
    for path,expected in recovery['code_hashes'].items():assert sha(path)==expected,path
    assert sha(run/'clip-smoke_receipt.json')==recovery['reused_clip_smoke_sha256']
    return reg


def prepare(original):
    started=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('80s technical recovery preparation cap')))
    signal.alarm(80)
    reg=runtime.check(original,full=True);proc=read(original/'process.json')
    assert proc['status']=='failed' and proc['resource_violation']=='host_RSS'
    assert not any(Path('/proc',str(pid)).exists() for pid in [proc['supervisor_pid'],*[s['pid'] for s in proc['stages']]])
    assert not list(original.glob('features_*.npy'))
    smoke=read(original/'stream_reader_CPU_smoke.json');assert smoke['status'].startswith('passed')
    clip=read(original/'clip-smoke_receipt.json')
    assert clip['status']=='passed' and len(clip['rows'])==5 and all(r['old10_features_bitexact'] for r in clip['rows'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_new_image_recovery')
    run.mkdir();shutil.copytree(original/'source_code',run/'source_code')
    for name in ['registration.json','execution_registration.json','candidate_images.json','roles.json','support_draws.json',
                 'uniform_tasks.json','source_images.json','frozen_models.json','CPU_smoke.json','clip-smoke_receipt.json',
                 'stream_reader_CPU_smoke.json']:
        shutil.copy2(original/name,run/name)
    import importlib.util
    spec=importlib.util.spec_from_file_location('recovery_stream_reader',ROOT/'scripts/source_streamed_safetensors.py')
    assert spec is not None
    code=[Path(__file__).resolve(),ROOT/'scripts/source_streamed_safetensors.py']
    for p in code:shutil.copy2(p,run/'source_code'/p.name)
    remaining=reg['config']['budget']['GPU_total_seconds']-proc['GPU_process_seconds']
    assert remaining>0
    cumulative=read(original/'execution_registration.json')['cumulative_CPU_prepare_seconds']+smoke['CPU_seconds']+time.monotonic()-started
    assert cumulative<reg['config']['budget']['CPU_prepare_seconds']
    create(run/'recovery_registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        original_run=str(original.relative_to(ROOT)),original_process_sha256=sha(original/'process.json'),
        failure='Host RSS during full-model loading exceeded6GiB; no new-image features existed.',
        changed_implementation='Process-local Transformers safetensors reader reopens tensor slices and releases file mappings. Same modelclass, weights, quantizer, device map, dtypes and feature function. No dependency files edited.',
        code_hashes={str(p):sha(p) for p in code},reused_clip_smoke_sha256=sha(run/'clip-smoke_receipt.json'),
        original_GPU_seconds=proc['GPU_process_seconds'],remaining_GPU_seconds=remaining,original_total_GPU_cap_seconds=1500,
        host_RSS_GiB=6,GPU_process_cap_GiB=2.75,GPU_physical_index=6,
        CPU_prepare_cumulative_seconds=cumulative,CPU_tensor_parity_smoke_sha256=sha(run/'stream_reader_CPU_smoke.json'),
        scientific_config_sha256=sha(ROOT/'experiments/configs/source_new_image_evaluation.json'),
        query_image_set_or_labels_changed=False,new_method_or_training_change=False,
        no_new_accuracy_outcomes_opened=True,no_automatic_retry=True))
    create(run/'state.json',dict(status='execution_pinned_ready_for_smokes',no_live_workers=True,
        feature_banks_completed=[],new_neural_fits=0,new_target_fits=0,goal_complete=False))
    signal.alarm(0)
    print(str(run.relative_to(ROOT)),flush=True)

def supervise(run):
    begun=time.monotonic()
    cfg=check(run,full=True)['config'];assert not (run/'process.json').exists()
    assert read(run/'state.json')['status']=='execution_pinned_ready_for_smokes'
    budget=cfg['budget'];cap=read(run/'recovery_registration.json')['remaining_GPU_seconds']
    receipt=dict(status='running',supervisor_pid=os.getpid(),started_unix=time.time(),cap_seconds=cap,
        stages=[],peak_child_RSS_bytes=0,peak_observed_GPU_MiB=0,GPU_monitor_failures=0)
    create(run/'process.json',receipt)
    for stage in ['qwen-smoke','clip-extract','qwen-extract']:
        if time.monotonic()-begun>=cap-1:
            receipt.update(status='failed',resource_violation='GPU_process_wall_time',GPU_process_seconds=time.monotonic()-begun)
            put(run/'process.json',receipt)
            state=read(run/'state.json');state.update(status='technical_failure',no_live_workers=True);put(run/'state.json',state)
            sys.exit(1)
        executable=str(QWEN_PYTHON) if stage.startswith('qwen') else sys.executable
        command=[executable,str(Path(__file__).resolve()),stage,'--run',str(run)]
        state=read(run/'state.json');state.update(status=stage,no_live_workers=False);put(run/'state.json',state)
        with (run/f'{stage}_stdout.log').open('x') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            receipt.update(active_stage=stage,child_pid=child.pid);put(run/'process.json',receipt)
            print(dict(stage=stage,child_pid=child.pid,total_cap_seconds=cap),flush=True)
            last=0.;stage_begin=time.monotonic()
            while child.poll() is None:
                try:
                    status=Path(f'/proc/{child.pid}/status').read_text()
                    rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
                    receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                    if rss>budget['host_RSS_GiB']*1024**3:receipt['resource_violation']='host_RSS'
                    if time.monotonic()-last>5:
                        try:
                            lines=subprocess.check_output(['nvidia-smi','-i',str(budget['GPU_physical_index']),
                                '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
                            for line in lines.splitlines():
                                pid,mb=[v.strip() for v in line.split(',')]
                                if pid==str(child.pid):
                                    receipt['peak_observed_GPU_MiB']=max(receipt['peak_observed_GPU_MiB'],int(mb))
                                    if int(mb)>budget['GPU_process_cap_GiB']*1024:receipt['resource_violation']='GPU_process_memory'
                        except (subprocess.SubprocessError,ValueError):receipt['GPU_monitor_failures']+=1
                        last=time.monotonic()
                    if time.monotonic()-begun>=cap-1:receipt['resource_violation']='GPU_process_wall_time'
                    if 'resource_violation' in receipt:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=.5)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                except (FileNotFoundError,ProcessLookupError,StopIteration):pass
                time.sleep(.25)
            receipt['stages'].append(dict(stage=stage,pid=child.pid,exit_code=child.returncode,seconds=time.monotonic()-stage_begin,command=command))
            receipt['GPU_process_seconds']=time.monotonic()-begun;put(run/'process.json',receipt)
            if child.returncode:
                receipt['status']='failed';put(run/'process.json',receipt)
                state=read(run/'state.json');state.update(status='technical_failure',no_live_workers=True);put(run/'state.json',state)
                print(receipt,flush=True);sys.exit(1)
        if stage=='qwen-smoke':
            assert read(run/'clip-smoke_receipt.json')['status']==read(run/'qwen-smoke_receipt.json')['status']=='passed'
            create(run/'all_model_smokes.json',dict(status='passed',all_six_banks=True,
                new_image_features_computed=False,clip_sha256=sha(run/'clip-smoke_receipt.json'),qwen_sha256=sha(run/'qwen-smoke_receipt.json')))
    receipt.update(status='completed',child_pid=None,GPU_process_seconds=time.monotonic()-begun)
    put(run/'process.json',receipt)
    files={name:dict(path=f'features_{name}.npy',sha256=sha(run/f'features_{name}.npy')) for name in cfg['banks']}
    create(run/'features_frozen_before_correctness.json',dict(UTC=datetime.now(timezone.utc).isoformat(),banks=files,
        new_query_outcomes_opened=False,target_inputs_opened=False))
    state=read(run/'state.json');state.update(status='features_complete',no_live_workers=True);put(run/'state.json',state)
    print(dict(status='features_complete',GPU_process_seconds=receipt['GPU_process_seconds']),flush=True)
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=''
    result=subprocess.run([sys.executable,str(ROOT/'scripts/source_new_image_analysis.py'),'--run',str(run)],env=env,timeout=budget['CPU_analysis_seconds']+10)
    receipt['CPU_analysis_exit_code']=result.returncode;put(run/'process.json',receipt)
    if result.returncode:sys.exit(result.returncode)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','supervise','qwen-smoke','clip-extract','qwen-extract']);p.add_argument('--run',required=True)
    args=p.parse_args();run=(ROOT/args.run).resolve()
    if args.stage=='prepare':prepare(run)
    elif args.stage=='supervise':supervise(run)
    elif args.stage=='clip-extract':
        check(run);runtime.clip(run,args.stage)
    else:
        check(run)
        from source_streamed_safetensors import streamed_transformers_loader
        with streamed_transformers_loader():runtime.qwen(run,args.stage)


if __name__=='__main__':main()
