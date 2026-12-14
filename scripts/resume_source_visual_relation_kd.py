"""Resume an RSS-interrupted fixed KD comparison without retaining mapped pixels.

Original method/config/records stay immutable. This runner may start only after
the original supervised process has exited; all work uses the same 5400s cap.
"""
import argparse
import contextlib
import copy
import ctypes
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, check, timer, new_model, encode, digest_array


class PixelRows:
    """Read unchanged NPY rows into a bounded array, without an mmap lifetime."""
    def __init__(self, path):
        self.file = Path(path).open('rb')
        version = np.lib.format.read_magic(self.file)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}[version]
        self.shape, fortran, self.dtype = reader(self.file)
        assert self.shape[1:] == (3, 224, 224) and not fortran and self.dtype == np.dtype('float32')
        self.offset = self.file.tell()
        self.row_bytes = int(np.prod(self.shape[1:])) * self.dtype.itemsize

    def rows(self, indices):
        out = np.empty((len(indices), *self.shape[1:]), dtype=self.dtype)
        for i, row in enumerate(indices):
            assert 0 <= row < self.shape[0]
            self.file.seek(self.offset + row*self.row_bytes)
            assert self.file.readinto(memoryview(out[i]).cast('B')) == self.row_bytes
        return out

    def close(self):
        self.file.close()


def is_live(pid):
    p = Path(f'/proc/{pid}/status')
    if not p.exists():
        return False
    return not next(x for x in p.read_text().splitlines() if x.startswith('State:')).split()[1] == 'Z'


def preflight(run):
    import torch
    import compare_adaptation as base
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    from run_support_seed_diagnostic import parameter_hash
    start = time.monotonic(); timer(60); assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2); reg = check(run); cfg = reg['config']
    images = read(run/'target_images.json'); tasks = [t for t in read(run/'tasks.json') if t['episode_id'] == 0]
    store = PixelRows(run/'target_pixels.npy'); mapped = np.load(run/'target_pixels.npy', mmap_mode='r')
    pixel_count = 0
    for task in tasks:
        ids = [images[k]['row'] for k in task['image_keys']]
        pixels = store.rows(ids); np.testing.assert_array_equal(pixels, mapped[ids]); pixel_count += len(ids)
        for k, x in zip(task['image_keys'], pixels):
            assert digest_array(x) == images[k]['pixel_sha256']
    store.close(); del mapped, pixels
    seed_checks = []
    for condition in ['real', 'shuffle']:
        state = torch.load(run/f'source_{condition}_canonical.pt', map_location='cpu', weights_only=True)
        for task in tasks:
            base.set_seed(task['initialization_seed']); params = base.baseline_options(5)
            with (run/'resume_preflight_build.log').open('a') as log, contextlib.redirect_stdout(log):
                backbone = build_model(copy.deepcopy(state)); apply_lora(params, backbone)
                model = CustomCLIP(params, task['class_names'], backbone, params).train()
            initial = base.snapshot(model); names = [n for n in initial if base.adaptation_group(n) is not None]
            h = parameter_hash(initial, names)
            assert h == task['cached']['initial_adapters_sha256']
            seed_checks.append(dict(task_id=task['task_id'], condition=condition, original_initial_adapter_hash=h))
            del model, backbone, initial; gc.collect()
        del state; gc.collect()
    write(run/'resume_preflight.json', dict(status='passed', UTC=datetime.now(timezone.utc).isoformat(),
          source_sha256=sha(__file__), exact_pixel_rows=pixel_count, fresh_adapter_seed_checks=seed_checks,
          CPU_seconds=time.monotonic()-start, GPU_seconds=0, target_outcomes_read=False))
    signal.setitimer(signal.ITIMER_REAL, 0)
    print('bounded reader and original adapter initializations verified', flush=True)


def register(run):
    process = read(run/'process.json'); state = read(run/'state.json'); cfg = check(run)['config']
    assert process['status'] == 'failed' and process.get('resource_violation') == 'host_RSS'
    assert not is_live(process['child_pid']) and not is_live(process['supervisor_pid'])
    assert state['source_conditions_completed'] == ['real', 'shuffle']
    assert read(run/'resume_preflight.json')['status'] == 'passed'
    assert read(run/'resume_preflight.json')['source_sha256'] == sha(__file__)
    assert not (run/'resume_registration.json').exists()
    records = read(run/'target_records.json'); tasks = read(run/'tasks.json')
    planned = [(t['task_id'], c) for t in tasks for c in cfg['source']['conditions']]
    assert [(r['task_id'], r['condition']) for r in records] == planned[:len(records)]
    for record in records:
        assert sha(run/record['output']) == record['output_sha256']
        assert sha(run/record['adapters']) == record['adapters_sha256']
    prior_seconds = process['wall_seconds']
    assert 0 < prior_seconds < cfg['budget']['GPU_total_seconds']
    files = [Path(__file__), ROOT/'scripts/source_visual_relation_kd.py', ROOT/'scripts/compare_adaptation.py',
             ROOT/'scripts/run_support_seed_diagnostic.py']
    write(run/'pre_resume_state.json', state); write(run/'pre_resume_target_records.json', records)
    write(run/'resume_registration.json', dict(status='registered_before_resume_GPU', UTC=datetime.now(timezone.utc).isoformat(),
          cause='Original supervisor exited after enforcing the registered8GiB RSS cap;mapped source/target pixels accumulated resident pages.',
          original_process=process, source_hashes={str(p):sha(p) for p in files},
          prior_target_records_sha256=sha(run/'pre_resume_target_records.json'),
          preserved_completed_target_fits=len(records), pending_pairs=planned[len(records):],
          prior_GPU_stage_seconds_conservative=prior_seconds,
          remaining_seconds=cfg['budget']['GPU_total_seconds']-prior_seconds,
          pixels='Same normalized FP32 NPY bytes;bounded seek/readinto instead of persistent mmap. No data/prompt/model/optimizer/seed/step/readout change.',
          parity_smoke='First completed real condition replayed for100steps;all four saved output arrays must match bitexact before pending fits.',
          new_source_fits=0, extra_parity_fits=1, target_outcomes_read=False, new_method=False))
    state.update(status='resume_registered', original_interruption=dict(type='host_RSS', original_process=str(run/'process.json')))
    write(run/'state.json', state); print('technical resume registered within remaining original budget', flush=True)


def clear_cpu():
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)


def fit_one(run, task, condition, weights, pixels, cfg, smoke=False):
    import torch
    import compare_adaptation as base
    from run_support_seed_diagnostic import parameter_hash
    begin = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    model, params = new_model(weights, task['initialization_seed'], task['class_names'], run/'resume_model_build.log')
    initial = base.snapshot(model); names = [n for n in initial if base.adaptation_group(n) is not None]
    initial_hash = parameter_hash(initial, names)
    assert initial_hash == task['cached']['initial_adapters_sha256']
    frozen = encode(model, params, pixels)
    initial_logits = base.predict(model, params, torch.from_numpy(pixels).cuda(), 10).numpy()
    base.restore(model, initial)
    info = base.train_support(model, params, torch.from_numpy(pixels[:25]).cuda(), torch.arange(5, device='cuda').repeat_interleave(5),
                              'joint', 100, task['optimizer_seed'])
    trained = base.snapshot(model)
    for name in initial:
        if base.adaptation_group(name) is None:
            torch.testing.assert_close(trained[name], initial[name], atol=0, rtol=0)
    logits = base.predict(model, params, torch.from_numpy(pixels).cuda(), 10).numpy()
    adapted = encode(model, params, pixels)
    arrays = dict(frozen_features=frozen, initial_logits=initial_logits, joint_logits=logits, joint_features=adapted)
    if smoke:
        old = next(r for r in read(run/'pre_resume_target_records.json') if (r['task_id'],r['condition']) == (task['task_id'],condition))
        with np.load(run/old['output']) as z:
            for key, value in arrays.items():np.testing.assert_array_equal(value, z[key])
        write(run/'resume_gpu_smoke.json', dict(status='passed', task_id=task['task_id'], condition=condition, steps=100,
              all_four_outputs_bitexact=True, initial_adapters_bitexact=True, query_labels_passed=False,
              runtime_seconds=time.monotonic()-begin, peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    else:
        out = run/'outputs'/f'{task["task_id"]}__{condition}.npz'; adapter = run/'adapters'/f'{task["task_id"]}__{condition}.pt'
        interrupted = run/'interrupted_attempts'; interrupted.mkdir(exist_ok=True)
        for path in [out, adapter]:
            if path.exists():
                archived = interrupted/path.name; assert not archived.exists(); shutil.move(path, archived)
        np.savez_compressed(out, **arrays); torch.save({n:trained[n] for n in names}, adapter)
        torch.cuda.synchronize()
        info.update(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],condition=condition,
                    initialization_seed=task['initialization_seed'],optimizer_seed=task['optimizer_seed'],
                    output=str(out.relative_to(run)),output_sha256=sha(out),adapters=str(adapter.relative_to(run)),adapters_sha256=sha(adapter),
                    initial_adapters_sha256=initial_hash, frozen_parameters_exact=True,target_adaptive_initialization_matched=True,
                    source_delta_baked_into_base=True,teacher_at_query=False,query_labels_passed=False,
                    options={k:v for k,v in vars(params).items() if k!='aux_container'},
                    runtime_seconds=time.monotonic()-begin,peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    technical_resume=True, reader='bounded byte-identical NPY rows')
    del model, params, initial, trained, frozen, initial_logits, logits, adapted, arrays
    clear_cpu(); torch.cuda.empty_cache()
    return info


def gpu(run):
    import torch
    resume = read(run/'resume_registration.json');cfg = check(run,full=True)['config'];state = read(run/'state.json')
    assert state['status']=='resume_registered' and not is_live(resume['original_process']['child_pid'])
    for path,h in resume['source_hashes'].items():assert sha(path)==h
    assert sha(run/'pre_resume_target_records.json')==resume['prior_target_records_sha256']
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(cfg['budget']['GPU_physical_index'])
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info();assert free>=cfg['budget']['minimum_free_GiB']*1024**3
    write(run/'resume_environment.json',dict(command=[sys.executable,*sys.argv],python=sys.version,torch=torch.__version__,CUDA=torch.version.cuda,GPU=torch.cuda.get_device_name(),visible=os.environ.get('CUDA_VISIBLE_DEVICES')))
    start=time.monotonic();timer(resume['remaining_seconds']);state.update(status='resume_running');write(run/'state.json',state)
    weights={}
    for condition in cfg['source']['conditions']:
        record=read(run/f'source_{condition}_record.json');path=run/f'source_{condition}_canonical.pt'
        assert sha(path)==record['output_hashes'][path.name]
        weights[condition]=torch.load(path,map_location='cpu',weights_only=True)
    records=read(run/'pre_resume_target_records.json');tasks=read(run/'tasks.json');images=read(run/'target_images.json');store=PixelRows(run/'target_pixels.npy')
    first=records[0];task=next(t for t in tasks if t['task_id']==first['task_id'])
    pixels=store.rows([images[k]['row'] for k in task['image_keys']])
    fit_one(run,task,first['condition'],weights[first['condition']],pixels,cfg,smoke=True);del pixels
    done={(r['task_id'],r['condition']) for r in records}
    for task in tasks:
        pending=[c for c in cfg['source']['conditions'] if (task['task_id'],c) not in done]
        if not pending:continue
        pixels=store.rows([images[k]['row'] for k in task['image_keys']])
        for k,x in zip(task['image_keys'],pixels):assert digest_array(x)==images[k]['pixel_sha256']
        for condition in pending:
            record=fit_one(run,task,condition,weights[condition],pixels,cfg)
            records.append(record);write(run/'target_records.json',records)
            state.update(target_fits_completed=len(records),GPU_seconds=resume['prior_GPU_stage_seconds_conservative']+time.monotonic()-start)
            write(run/'state.json',state)
            print(dict(stage='resumed_target',fits=len(records),planned=160,task=task['task_id'],condition=condition),flush=True)
        del pixels;clear_cpu()
    store.close();assert len(records)==160;check(run)
    assert all(sha(path)==h for path,h in resume['source_hashes'].items())
    state.update(status='gpu_complete',GPU_seconds=resume['prior_GPU_stage_seconds_conservative']+time.monotonic()-start,
                 technical_resume_complete=True,no_active_GPU_job=True)
    assert state['GPU_seconds']<=cfg['budget']['GPU_total_seconds']
    write(run/'state.json',state);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status='gpu_complete',cumulative_seconds=state['GPU_seconds']),flush=True)


def supervise(run):
    resume=read(run/'resume_registration.json');cfg=read(run/'registration.json')['config'];start=time.monotonic()
    assert not is_live(resume['original_process']['child_pid'])
    command=[sys.executable,str(Path(__file__).resolve()),'gpu','--run',str(run.relative_to(ROOT))]
    with (run/'resume_stdout.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=command,peak_child_RSS_bytes=0,
                     remaining_seconds=resume['remaining_seconds'],host_RSS_cap_bytes=cfg['budget']['host_RSS_GiB']*1024**3)
        write(run/'resume_process.json',receipt)
        while child.poll() is None:
            try:
                status=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(v.split()[1] for v in status.splitlines() if v.startswith('VmRSS:')))*1024
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>receipt['host_RSS_cap_bytes']:
                    receipt['resource_violation']='host_RSS';os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
            except FileNotFoundError:pass
            time.sleep(2)
        receipt.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,wall_seconds=time.monotonic()-start)
        write(run/'resume_process.json',receipt);print(receipt,flush=True)
        sys.exit(0 if child.returncode==0 else 1)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['preflight','register','supervise','gpu']);parser.add_argument('--run',required=True);args=parser.parse_args();run=ROOT/args.run
    if args.stage=='preflight':preflight(run)
    elif args.stage=='register':register(run)
    elif args.stage=='supervise':supervise(run)
    else:
        try:gpu(run)
        except BaseException as exc:
            state=read(run/'state.json');state.update(status='resume_failed',no_active_GPU_job=True)
            state.setdefault('failures',[]).append(dict(type=type(exc).__name__,message=str(exc),UTC=datetime.now(timezone.utc).isoformat()))
            write(run/'state.json',state);raise
