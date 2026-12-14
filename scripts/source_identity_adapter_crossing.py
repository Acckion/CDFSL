"""Cross fixed source states and archived episode adapters; never train."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'experiments/configs/source_identity_adapter_crossing_proposal_20261026.json'
PARENT = ROOT / 'experiments/runs/20261025T102347_297957Z_source_identity_target_transfer_continuation'
MODELS = ['native', 'X', 'P', 'N']
CORNERS = ['S0_A0'] + [f'S{m}_A{m}' for m in MODELS[1:]] + [c for m in MODELS[1:] for c in (f'S{m}_A0', f'S0_A{m}')]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write(p, value):
    p = Path(p); tmp = p.with_name(p.name + '.writing')
    with tmp.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2); f.write('\n')
    os.replace(tmp, p)


def timer(seconds):
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Registered stage wall-time cap')))
    signal.setitimer(signal.ITIMER_REAL, seconds)


def prepare():
    begin = time.monotonic(); timer(120)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan = read(PLAN); prior = read(PARENT / 'registration.json')
    assert read(PARENT / 'curation.json')['status'] == 'independently_curated'
    cfg = prior['config']; pixel = ROOT / cfg['pixel_run']
    tasks = read(PARENT / 'tasks.json'); records = read(PARENT / 'target_records.json')
    assert len(tasks) == 80 and len(records) == 240
    assert plan['design']['datasets'] == cfg['datasets']
    assert sha(ROOT / plan['prior_evidence']['result']) == plan['prior_evidence']['result_sha256']
    index = {(v['task_id'], v['condition']): v for v in records}
    inputs = {str(p): sha(p) for p in [PLAN, PARENT / 'registration.json', PARENT / 'tasks.json',
        PARENT / 'target_records.json', PARENT / 'analysis.json', PARENT / 'curation.json',
        ROOT / plan['prior_evidence']['result'], pixel / 'target_images.json']}
    pixels = pixel / 'target_pixels.npy'
    assert sha(pixels) == prior['input_hashes'][str(pixels)]
    inputs[str(pixels)] = prior['input_hashes'][str(pixels)]
    weights = {'native': str(ROOT / cfg['weights'])}
    for m, v in cfg['conditions'].items():
        weights[m] = str(ROOT / v['run'] / ('source_' + v['name'] + '_canonical.pt'))
    for p in weights.values():
        assert sha(p) == prior['input_hashes'][p]; inputs[p] = prior['input_hashes'][p]
    specifications = []
    for t in tasks:
        assert len(t['image_keys']) == len(set(t['image_keys'])) == 100
        diag = {}; adapters = {}
        for m in MODELS:
            v = t['cached'] if m == 'native' else index[t['task_id'], m]
            prefix = Path('/') if m == 'native' else PARENT
            for key in ['adapters', 'output']:
                p = prefix / v[key]
                assert sha(p) == v[key + '_sha256']; inputs[str(p)] = v[key + '_sha256']
            assert v['initial_adapters_sha256'] == t['cached']['initial_adapters_sha256']
            assert v['steps'] == 100 and v['options']['use_sdr'] is False
            adapters[m] = str(prefix / v['adapters'])
            diag[m] = dict(path=str(prefix / v['output']),
                logits='native_logits' if m == 'native' else 'joint_logits',
                features='adapted_F' if m == 'native' else 'joint_features')
        specifications.append(dict(task=t, adapters=adapters, diagonals=diag))
    sources = dict(prior['source_hashes'])
    for p in [Path(__file__).resolve(), ROOT / 'scripts/analyze_source_identity_adapter_crossing.py']:
        sources[str(p)] = sha(p)
    for p, digest in sources.items(): assert sha(p) == digest
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_identity_adapter_crossing')
    run.mkdir(); (run / 'outputs').mkdir(); (run / 'source_code').mkdir()
    for i, p in enumerate(sources): shutil.copy2(p, run / 'source_code' / f'{i:02d}_{Path(p).name}')
    write(run / 'tasks.json', specifications)
    for name, command in [('git_status.txt', ['git', 'status', '--short']), ('tracked_dirty.diff', ['git', 'diff', '--binary']),
                          ('pip_freeze.txt', [sys.executable, '-m', 'pip', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    write(run / 'registration.json', dict(UTC=datetime.now(timezone.utc).isoformat(), plan=plan,
        plan_sha256=sha(PLAN), input_hashes=inputs, source_hashes=sources,
        tasks_sha256=sha(run / 'tasks.json'), weights=weights, pixel_run=str(pixel),
        command=[sys.executable, *sys.argv], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        Python=sys.version, numpy=np.__version__, CPU_prepare_seconds=time.monotonic() - begin,
        old_tasks_development=True, independent_confirmation=False, goal_complete=False))
    write(run / 'state.json', dict(status='prepared', smoke_completed=0, crossed_outputs_completed=0,
        crossed_outputs_planned=480, new_training_fits=0, no_active_GPU_job=True, failures=[]))
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(str(run.relative_to(ROOT)), flush=True)


def check(run, full=False):
    reg = read(run / 'registration.json')
    assert sha(PLAN) == reg['plan_sha256']
    assert sha(run / 'tasks.json') == reg['tasks_sha256']
    for p, h in reg['source_hashes'].items(): assert sha(p) == h, p
    if full:
        for p, h in reg['input_hashes'].items(): assert sha(p) == h, p
    return reg


def authorization(run):
    reg = check(run); approval = read(run / 'resource_approval.json')
    assert approval['approval_source'] == 'explicit_user_reply' and approval['user_reply']
    assert approval['approved_GPU_seconds'] == reg['plan']['proposed_budget']['GPU_total_seconds'] == 2100
    return reg, approval


def gpu(run):
    reg, approval = authorization(run)
    import torch
    import compare_adaptation as base
    from source_visual_relation_kd import new_model, encode, digest_array
    from resume_source_visual_relation_kd import PixelRows, clear_cpu
    from run_support_seed_diagnostic import parameter_hash
    budget = reg['plan']['proposed_budget']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '5'
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    free, total = torch.cuda.mem_get_info()
    assert free >= budget['minimum_initial_free_GiB'] * 1024**3
    torch.cuda.set_per_process_memory_fraction(budget['GPU_allocator_GiB'] * 1024**3 / total)
    write(run / 'environment.json', dict(command=[sys.executable, *sys.argv], Python=sys.version,
        torch=torch.__version__, CUDA=torch.version.cuda, numpy=np.__version__, GPU=torch.cuda.get_device_name(),
        driver=subprocess.check_output(['nvidia-smi', '--id=5', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip(),
        initial_free_bytes=free, matmul_tf32=False, cudnn_tf32=True))
    timer(2094); torch.cuda.reset_peak_memory_stats(); begin = time.monotonic()
    weights = {}
    for m, p in reg['weights'].items():
        assert sha(p) == reg['input_hashes'][p]
        weights[m] = torch.jit.load(p, map_location='cpu').state_dict() if m == 'native' else torch.load(p, map_location='cpu', weights_only=True)
    images = read(Path(reg['pixel_run']) / 'target_images.json')
    store = PixelRows(Path(reg['pixel_run']) / 'target_pixels.npy')
    specs = read(run / 'tasks.json'); records = []; smokes = []
    state = read(run / 'state.json'); state.update(status='smoke_running', no_active_GPU_job=False); write(run / 'state.json', state)

    def pixels_for(t):
        x = store.rows([images[k]['row'] for k in t['image_keys']])
        for k, row in zip(t['image_keys'], x): assert digest_array(row) == images[k]['pixel_sha256']
        return x

    def bundles_for(spec):
        result = {}
        for m, p in spec['adapters'].items():
            assert sha(p) == reg['input_hashes'][p]
            v = torch.load(p, map_location='cpu', weights_only=True)
            result[m] = v['trained'] if m == 'native' else v
        assert all(set(v) == set(result['native']) for v in result.values())
        assert len(result['native']) == 145
        return result

    def forward(spec, source, adapter, model, params, initial, names, bundle, pixels, smoke):
        full = initial.copy(); full.update(bundle); base.restore(model, full)
        loaded = base.snapshot(model)
        for name in initial:
            torch.testing.assert_close(loaded[name], bundle[name] if name in names else initial[name], atol=0, rtol=0)
        adapter_hash = parameter_hash(loaded, names)
        del loaded, full
        logits = base.predict(model, params, torch.from_numpy(pixels).cuda(), 10).numpy()
        features = encode(model, params, pixels)
        assert logits.shape == (100, 5) and features.shape == (100, 512)
        assert np.isfinite(logits).all() and np.isfinite(features).all()
        if smoke:
            ref = spec['diagonals'][source]
            assert sha(ref['path']) == reg['input_hashes'][ref['path']]
            with np.load(ref['path']) as z:
                np.testing.assert_array_equal(logits, z[ref['logits']])
                np.testing.assert_array_equal(features, z[ref['features']])
            smokes.append(dict(task_id=spec['task']['task_id'], model=source, logits_bitexact=True, features_bitexact=True))
            write(run / 'smoke_progress.json', smokes)
            state['smoke_completed'] = len(smokes)
        else:
            s = '0' if source == 'native' else source; a = '0' if adapter == 'native' else adapter
            corner = f'S{s}_A{a}'
            path = run / 'outputs' / f'{spec["task"]["task_id"]}__{corner}.npz'
            assert not path.exists(); np.savez_compressed(path, joint_logits=logits, joint_features=features)
            records.append(dict(task_id=spec['task']['task_id'], dataset=spec['task']['dataset'], corner=corner,
                source=source, adapter=adapter, output=str(path.relative_to(run)), output_sha256=sha(path),
                adapter_tensors=len(names), loaded_adapter_sha256=adapter_hash, full_unmerged_state_restored=True,
                query_labels_passed=False, new_training_fits=0))
            write(run / 'records.json', records); state['crossed_outputs_completed'] = len(records)
        state['GPU_worker_seconds'] = time.monotonic() - begin; write(run / 'state.json', state)

    # All diagonal reproductions finish before any off-diagonal inference.
    for spec in [s for s in specs if s['task']['episode_id'] == 0]:
        t = spec['task']; pixels = pixels_for(t); bundles = bundles_for(spec)
        for m in MODELS:
            model, params = new_model(weights[m], t['initialization_seed'], t['class_names'], run / 'model_build.log')
            initial = base.snapshot(model); names = [n for n in initial if base.adaptation_group(n) is not None]
            assert set(names) == set(bundles[m]) and parameter_hash(initial, names) == t['cached']['initial_adapters_sha256']
            forward(spec, m, m, model, params, initial, names, bundles[m], pixels, True)
            del model, params, initial; clear_cpu(); torch.cuda.empty_cache()
        del pixels, bundles; clear_cpu()
    assert len(smokes) == 16
    write(run / 'gpu_smoke.json', dict(status='all16diagonal_logits_and_features_bitexact', rows=smokes,
        query_accuracy_opened=False, new_training_fits=0, seconds=time.monotonic() - begin))
    state['status'] = 'crossed_forwards_running'; write(run / 'state.json', state)
    for spec in specs:
        t = spec['task']; pixels = pixels_for(t); bundles = bundles_for(spec)
        for source in MODELS:
            model, params = new_model(weights[source], t['initialization_seed'], t['class_names'], run / 'model_build.log')
            initial = base.snapshot(model); names = [n for n in initial if base.adaptation_group(n) is not None]
            assert set(names) == set(bundles['native'])
            assert parameter_hash(initial, names) == t['cached']['initial_adapters_sha256']
            adapters = MODELS[1:] if source == 'native' else ['native']
            for a in adapters: forward(spec, source, a, model, params, initial, names, bundles[a], pixels, False)
            del model, params, initial; clear_cpu(); torch.cuda.empty_cache()
        del pixels, bundles; clear_cpu()
    store.close(); assert len(records) == 480
    write(run / 'outputs_frozen_before_truth_join.json', dict(records_sha256=sha(run / 'records.json'),
        crossed_outputs=480, diagonal_replays=16, query_accuracy_opened=False,
        GPU_worker_seconds=time.monotonic() - begin, peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    state.update(status='gpu_complete', no_active_GPU_job=True); write(run / 'state.json', state)
    signal.setitimer(signal.ITIMER_REAL, 0)


def terminate(child):
    if child.poll() is not None: return
    try: os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError: pass
    try: child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try: os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        child.wait()


def supervise(run):
    reg, _ = authorization(run)
    assert read(run / 'state.json')['status'] == 'prepared'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '5'
    assert not (run / 'process.json').exists()
    validation_cap = min(60, 120 - reg['CPU_prepare_seconds'])
    assert validation_cap > 0
    timer(validation_cap); start = time.monotonic(); check(run, full=True)
    write(run / 'launch_validation.json', dict(seconds=time.monotonic() - start, approval_sha256=sha(run / 'resource_approval.json')))
    signal.setitimer(signal.ITIMER_REAL, 0)
    command = [sys.executable, str(Path(__file__).resolve()), 'gpu', '--run', str(run.relative_to(ROOT))]
    start = time.monotonic()
    with (run / 'gpu_stdout.log').open('x') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        rec = dict(status='running', supervisor_pid=os.getpid(), child_pid=child.pid, command=command,
            started_unix=time.time(), peak_child_RSS_bytes=0, peak_observed_GPU_MiB=0)
        write(run / 'process.json', rec); tick = 0
        try:
            while child.poll() is None:
                try:
                    status = Path(f'/proc/{child.pid}/status').read_text().splitlines()
                    rss = next((x for x in status if x.startswith('VmRSS:')), None)
                    if rss:
                        rec['peak_child_RSS_bytes'] = max(rec['peak_child_RSS_bytes'], int(rss.split()[1]) * 1024)
                        if int(rss.split()[1]) * 1024 > 8 * 1024**3: rec['resource_violation'] = 'host_RSS'
                    if time.monotonic() - start >= 2094: rec['resource_violation'] = 'wall_time'
                    if tick % 5 == 0:
                        raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True, timeout=5)
                        for row in raw.splitlines():
                            pid, used = row.split(',')
                            if int(pid) == child.pid:
                                rec['peak_observed_GPU_MiB'] = max(rec['peak_observed_GPU_MiB'], int(used))
                                if int(used) > 5120: rec['resource_violation'] = 'GPU_memory'
                        write(run / 'process.json', rec)
                    if 'resource_violation' in rec: terminate(child)
                except FileNotFoundError: pass
                tick += 1; time.sleep(1)
        except BaseException as exc:
            rec['monitor_error'] = dict(type=type(exc).__name__, message=str(exc)); terminate(child)
        rec.update(status='completed' if child.returncode == 0 and 'monitor_error' not in rec else 'failed',
            exit_code=child.returncode, wall_seconds=time.monotonic() - start)
        write(run / 'process.json', rec)
    state = read(run / 'state.json'); state['no_active_GPU_job'] = True
    if rec['status'] != 'completed':
        state['status'] = 'gpu_failed'; state['failures'].append(rec)
    write(run / 'state.json', state)
    assert rec['status'] == 'completed', 'Incomplete GPU outputs;do not analyze a prefix'
    assert rec['wall_seconds'] <= 2100
    post = dict(status='running_CPU_stages', stages=[], new_GPU_seconds=0)
    write(run / 'postprocess.json', post)
    env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = ''; env.pop('LD_LIBRARY_PATH', None)
    for stage in ['analyze', 'audit']:
        command = [sys.executable, str(ROOT / 'scripts/analyze_source_identity_adapter_crossing.py'), stage, '--run', str(run.relative_to(ROOT))]
        start = time.monotonic()
        with (run / f'{stage}_stdout.log').open('x') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT, start_new_session=True)
            post['active_stage'] = dict(name=stage, pid=child.pid); write(run / 'postprocess.json', post)
            try: code = child.wait(timeout=180)
            except subprocess.TimeoutExpired: terminate(child); raise
        post['stages'].append(dict(name=stage, code=code, wall_seconds=time.monotonic() - start,
            stdout_sha256=sha(run / f'{stage}_stdout.log')))
        post.pop('active_stage', None); write(run / 'postprocess.json', post)
        assert code == 0, f'{stage}failed;no automatic retry'
    post.update(status='analysis_and_audit_complete'); write(run / 'postprocess.json', post)
    print(post, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'supervise', 'gpu']); parser.add_argument('--run')
    args = parser.parse_args()
    if args.stage == 'prepare': prepare()
    elif args.stage == 'gpu': gpu(ROOT / args.run)
    else: supervise(ROOT / args.run)
