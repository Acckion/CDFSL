"""Bounded three-arm source-context control using the unchanged raw-score fitter."""
import argparse
import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

import source_ce_kl_objective_control as common
import source_raw_score_repair_fit as fitter
import source_teacher_binding_recovery as binding

ROOT = common.ROOT
CONFIG = ROOT / 'experiments/configs/source_teacher_context_control.json'
read, sha, create, put, check = common.read, common.sha, common.create, common.put, common.check


def prepare():
    begin = time.monotonic(); assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    request = read(CONFIG); b = request['budget_if_launched_after_registration']; common.timer(b['CPU_prepare_seconds'])
    parent, diagnostic = ROOT / request['parent_run'], ROOT / request['diagnostic_run']
    old = common.check(parent, full=True)
    assert read(parent / 'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    proof = read(diagnostic / 'curation.json')
    assert proof['status'] == 'independently_curated' and proof['independent_direct_feature_SVD_heads'] == 64
    freeze = read(diagnostic / 'scores_frozen_before_new_correctness.json')
    assert sha(diagnostic / 'scores.npz') == freeze['scores_sha256']
    with np.load(parent / 'source_schedule.npz') as z:
        schedule = {k: z[k].copy() for k in z.files}
    with np.load(diagnostic / 'assignments.npz') as z:
        np.testing.assert_array_equal(schedule['indices'][:, :25], z['source__original'])
        np.testing.assert_array_equal(schedule['indices'][:, 25:], z['source__query'])
        np.testing.assert_array_equal(schedule['classes'], z['source__classes'])
        richer = z['source__rich'].copy()
    for row, refs in zip(schedule['indices'], richer):
        assert len(refs) == 135 and set(row[:25]).issubset(set(refs)) and not set(refs) & set(row[25:])
    feature_path = ROOT / read(diagnostic / 'registration.json')['config']['source_Qwen_features']
    with np.load(feature_path) as z:
        teacher_feature = z['train_V'].copy()
    replayed = np.array([common.unit(common.core.task_numpy(teacher_feature[rows])).astype(np.float32)
                         for rows in schedule['indices']])
    np.testing.assert_array_equal(replayed, schedule['teacher_directions'])
    with np.load(diagnostic / 'scores.npz') as z:
        old_scores = z['source'][:, 0].reshape(2, 512, 25, 5)
        rich_scores = z['source'][:, 2].reshape(2, 512, 25, 5)
    expected_old = common.unit(old_scores[1].reshape(-1, 5)).reshape(512, 25, 5)
    np.testing.assert_allclose(expected_old, schedule['teacher_directions'], atol=6e-8, rtol=0)
    targets = {name: np.array([common.unit(s).astype(np.float32) for s in rich_scores[i]])
               for i, name in enumerate(['CLIP27', 'Qwen27'])}
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2); y = torch.arange(5).repeat_interleave(5); rows = torch.arange(25)
    probabilities = {}; math_records = {}; gen = torch.Generator().manual_seed(20261119)
    raw = torch.randn((25, 5), dtype=torch.float64, generator=gen, requires_grad=True)
    for name, dirs in targets.items():
        assert dirs.dtype == np.float32 and dirs.shape == (512, 25, 5)
        np.testing.assert_allclose(np.linalg.norm(dirs, axis=2), 1, atol=1e-6, rtol=0)
        q = F.softmax(4 * torch.from_numpy(dirs), dim=2).numpy(); probabilities[name] = q
        for j in range(512):
            perm = schedule['permutations'][j]
            np.testing.assert_array_equal(y.numpy()[perm], y.numpy())
            np.testing.assert_array_equal(F.softmax(4 * torch.from_numpy(dirs[j][perm]), dim=1).numpy(), q[j][perm])
        z = 8 * (raw - raw.mean(1, keepdim=True)); tq = torch.tensor(q[0], dtype=torch.float64)
        value = 1000 * (F.cross_entropy(z, y) + F.kl_div(z.log_softmax(1), tq, reduction='batchmean'))
        scalar = 1000 * (-sum(z.log_softmax(1)[i, y[i]] for i in rows) / 25 +
                       sum(tq[i, c] * (tq[i, c].log() - z.log_softmax(1)[i, c]) for i in rows for c in range(5)) / 25)
        grad = torch.autograd.grad(value, raw, retain_graph=True)[0]
        analytic = (z.softmax(1) - F.one_hot(y, 5) + z.softmax(1) * tq.sum(1, keepdim=True) - tq) * (8000 / 25)
        analytic -= analytic.mean(1, keepdim=True)
        assert abs(float((value - scalar).detach())) < 1e-10
        assert float(abs(grad - analytic).max()) < 1e-10
        math_records[name] = dict(source_errors=int((q.argmax(2) != y.numpy()).sum()),
                                 finite=True, scalar_loss_and_gradient_passed=True, whole_vector_shuffle_bitexact=True)
    cfg = copy.deepcopy(old['config']); cfg['study'] = request['study']; cfg['parent_run'] = request['parent_run']
    cfg['teacher_context_request'] = str(CONFIG.relative_to(ROOT)); cfg['source']['conditions'] = request['source_protocol']['conditions']
    cfg['source'].update(score_preprocessing='Common student centered RAW ridge gain8;teacher centered unit direction gain4.',
                         teacher='Query-disjoint27reference frozen teacher;ridge5.4;no new teacher encoder.',
                         score_scale=4, student_raw_gain=8)
    cfg['budget'].update(GPU_total_seconds=b['GPU_total_seconds'], source_stage_seconds=b['GPU_total_seconds'],
        GPU_physical_index=b['GPU_physical_index'], GPU_memory_GiB=2.25, GPU_process_cap_GiB=b['GPU_process_cap_GiB'],
        minimum_free_GiB=b['minimum_free_GiB'], host_RSS_GiB=b['host_RSS_GiB'], CPU_threads=b['CPU_threads'],
        CPU_prepare_seconds=b['CPU_prepare_seconds'], CPU_analysis_seconds=b['CPU_analysis_seconds'],
        CPU_audit_seconds=b['CPU_audit_seconds'], source_fits=3, source_smoke_steps_per_arm=2, target_fits=0)
    cfg['evaluation_run'] = request['evaluation_run']; cfg['diagnostic_run'] = request['diagnostic_run']
    for k in ['steps', 'lr', 'weight_decay', 'model_seed', 'dropout_seed']:
        assert cfg['source'][k] == old['config']['source'][k]
    from data.datamgr import TransformLoader
    TransformLoader(224).get_composed_transform(aug=False)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_teacher_context_control')
    run.mkdir(); (run / 'source_code').mkdir(); (run / 'arms').mkdir()
    for name in ['source_schedule.npz', 'source_images.json', 'source_tasks.json']:
        shutil.copy2(parent / name, run / name)
    np.savez_compressed(run / 'teacher_context_targets.npz', **targets, **{k + '_probability': v for k, v in probabilities.items()})
    create(run / 'target_contract.json', dict(status='passed', original512teacher_directions_replayed_bitexact=True,
        original_schedule_unchanged=True, teacher_directions_FP32=True, source_targets=math_records,
        query_disjoint_reference_count=27, teacher_ridge=5.4, teacher_gain=4, student_raw_gain=8,
        teacher_feature_hash=sha(feature_path), independent_parent_score_audit=proof['result_sha256']))
    sources = dict(old['source_hashes'])
    for p in [CONFIG, Path(__file__).resolve(), ROOT / 'scripts/source_teacher_context_analysis.py',
              ROOT / 'scripts/curate_source_teacher_context_control.py']:
        sources[str(p)] = sha(p)
    for i, p in enumerate(sources):
        shutil.copy2(p, run / 'source_code' / f'{i:02d}_{Path(p).name}')
    pixel = ROOT / cfg['pixel_run']; ev = ROOT / cfg['evaluation_run']
    files = [parent / n for n in ['registration.json', 'completed_research_unit_receipt.json', 'gpu_smoke.json',
             'source_raw_ce_kd_real_record.json', 'source_schedule.npz', 'analysis.json', 'scores.npz', 'seen_comparison_scores.npz']]
    files += [diagnostic / n for n in ['registration.json', 'curation.json', 'result.json', 'scores.npz', 'assignments.npz']]
    files += [ROOT / request['literature'], ROOT / 'experiments/runtime/source_teacher_context_preparation_failure_20261025.json', feature_path, Path(old['original_weights']), Path(old['baseline_features']),
              pixel / 'train_pixels.npy', pixel / 'validation_pixels.npy', ev / 'candidate_images.json', ev / 'tasks.json',
              ev / 'image_bootstrap_draws.npz', Path(read(ev / 'candidate_images.json')['array_path'])]
    inputs = {str(p): sha(p) for p in files}
    for p in [pixel / 'train_pixels.npy', pixel / 'validation_pixels.npy', Path(old['original_weights'])]:
        assert inputs[str(p)] == old['input_hashes'][str(p)]
    for name, command in [('git_status.txt', ['git', 'status', '--short']), ('tracked_dirty.diff', ['git', 'diff', '--binary']),
                          ('pip_freeze.txt', [sys.executable, '-m', 'pip', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    create(run / 'registration.json', dict(status='registered_before_three_source_context_fits', UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg, request=request, source_hashes=sources, input_hashes=inputs,
        manifest_hashes={n: sha(run / n) for n in ['source_schedule.npz', 'source_images.json', 'source_tasks.json',
                                                'teacher_context_targets.npz', 'target_contract.json']},
        original_weights=old['original_weights'], baseline_features=old['baseline_features'],
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__, CPU_prepare_seconds=time.monotonic() - begin,
        launch_environment={k: os.environ.get(k) for k in ['PYTHONPATH', 'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        prior_failed_preparation='experiments/runtime/source_teacher_context_preparation_failure_20261025.json',
        cumulative_CPU_preparation_time_unavailable=True,
        source_validation_development=True, source_test_used=False, new_target_fits=0, new_method_claim=False, goal_complete=False))
    create(run / 'state.json', dict(status='registered', source_conditions_completed=[], feature_banks_completed=[],
        failures=[], GPU_seconds=0, no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL, 0); print(str(run.relative_to(ROOT)), flush=True)


def local_fit(run, cfg, original, condition, store, schedule, targets, smoke):
    logical = 'raw_ce_kd_shuffle' if condition.endswith('_shuffle') else 'raw_ce_kd_real'
    key = 'CLIP27' if 'CLIP27' in condition else 'Qwen27'
    local_schedule = dict(schedule); local_schedule['teacher_directions'] = targets[key]
    folder = run / 'arms' / (condition + ('_smoke' if smoke else '')); folder.mkdir()
    weights, record, adapter = fitter.fit(folder, cfg, original, logical, store, local_schedule, smoke=smoke)
    record = copy.deepcopy(record)
    record.update(condition=condition, fitter_alias=logical, teacher_context_key=key, teacher_reference_per_class=27,
        teacher_reference_ridge=5.4, teacher_directions_sha256=sha(run / 'teacher_context_targets.npz'),
        source_query_class_labels_used_for_control_permutation=logical == 'raw_ce_kd_shuffle',
        source_query_class_labels_used_for_target_repair=False, target_query_labels_used=False,
        actual_loss='1000*(CE(8*center(raw_student_ridge),source_y)+KL(softmax(4*FP32teacher_direction)||same_student_p))')
    if not smoke:
        outputs = {}
        for suffix in ['adapter.pt', 'canonical.pt', 'features.npz']:
            source = folder / f'source_{logical}_{suffix}'; dest = run / f'source_{condition}_{suffix}'
            os.link(source, dest); outputs[dest.name] = sha(dest)
        record['original_fitter_record'] = str((folder / f'source_{logical}_record.json').relative_to(run))
        record['original_fitter_record_sha256'] = sha(folder / f'source_{logical}_record.json')
        record['output_hashes'] = outputs; create(run / f'source_{condition}_record.json', record)
    return weights, record, adapter


def gpu(run):
    import torch
    cfg = binding.setup(run, 'fit'); reg = read(run / 'registration.json'); state = read(run / 'state.json')
    assert state['status'] == 'registered'
    original = torch.jit.load(reg['original_weights'], map_location='cpu').state_dict()
    store = common.PixelRows(ROOT / cfg['pixel_run'] / 'train_pixels.npy')
    with np.load(run / 'source_schedule.npz') as z:
        schedule = {k: z[k].copy() for k in z.files}
    with np.load(run / 'teacher_context_targets.npz') as z:
        targets = {k: z[k].copy() for k in ['Qwen27', 'CLIP27']}
    begin = time.monotonic(); state.update(status='smoke_running', no_active_GPU_job=False); put(run / 'state.json', state)
    model, params = common.new_model(original, cfg['source']['model_seed'], ['object'] * 5, run / 'model_build.log')
    actual = common.encode(model, params, store.rows(list(range(10))))
    with np.load(reg['baseline_features']) as z:
        np.testing.assert_array_equal(actual, z['train_X'][:10])
    del model, params, actual; common.clear_cpu(); torch.cuda.empty_cache()
    cp = common.canonical.checkpoint_smoke(run, original, store.rows([0, 1]), None)
    old_smokes = read(ROOT / cfg['parent_run'] / 'gpu_smoke.json')['all_three_conditions']; replay = []
    for condition in ['raw_ce_kd_real', 'raw_ce_kd_shuffle']:
        folder = run / 'arms' / ('replay_' + condition); folder.mkdir()
        weights, rec, adapter = fitter.fit(folder, cfg, original, condition, store, schedule, smoke=True)
        expected = next(v for v in old_smokes if v['condition'] == condition)
        for k in ['losses', 'label_losses', 'teacher_losses', 'gradient_norms']:
            np.testing.assert_array_equal(rec[k], expected[k])
        assert rec['delta_records'] == expected['delta_records']
        replay.append(dict(condition=condition, two_update_losses_gradients_deltas_bitexact=True))
        del weights, adapter; common.clear_cpu(); torch.cuda.empty_cache()
    smokes = []
    for condition in cfg['source']['conditions']:
        weights, rec, adapter = local_fit(run, cfg, original, condition, store, schedule, targets, True)
        assert rec['steps'] == 2 and rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
        np.testing.assert_allclose(rec['losses'], np.array(rec['label_losses']) + rec['teacher_losses'], atol=1e-7, rtol=1e-6)
        smokes.append(rec); del weights, adapter; common.clear_cpu(); torch.cuda.empty_cache()
    create(run / 'gpu_smoke.json', dict(status='passed', baseline_first10features_bitexact=True,
        FP32_checkpoint=cp, original_source_replays=replay, all_three_conditions=smokes,
        no_target_inputs=True, seconds=time.monotonic() - begin))
    state['status'] = 'source_running'; put(run / 'state.json', state)
    for condition in cfg['source']['conditions']:
        weights, rec, _ = local_fit(run, cfg, original, condition, store, schedule, targets, False)
        assert rec['successful_optimizer_steps_range'] == [512, 512]
        del weights; common.clear_cpu(); torch.cuda.empty_cache()
        state['source_conditions_completed'].append(condition); state['GPU_seconds'] = time.monotonic() - begin
        put(run / 'state.json', state)
    store.close(); state.update(status='source_complete', no_active_GPU_job=True, GPU_seconds=time.monotonic() - begin)
    put(run / 'state.json', state); print(dict(status='source_complete', conditions=state['source_conditions_completed']), flush=True)


def supervise(run):
    cfg = check(run, full=True)['config']; assert read(run / 'state.json')['status'] == 'registered'
    b = cfg['budget']; begin = time.monotonic()
    rec = dict(status='running', supervisor_pid=os.getpid(), started_unix=time.time(), GPU_process_seconds_cap=b['GPU_total_seconds'],
        stages=[], peak_child_RSS_bytes=0, peak_observed_GPU_MiB=0, GPU_monitor_failures=0)
    create(run / 'process.json', rec)
    for stage in ['fit', 'extract']:
        command = [sys.executable, str(Path(__file__).resolve()), stage, '--run', str(run)]
        started = time.monotonic()
        with (run / f'{stage}_stdout.log').open('x') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            rec.update(active_stage=stage, child_pid=child.pid); put(run / 'process.json', rec)
            print(dict(stage=stage, child_pid=child.pid, total_cap_seconds=b['GPU_total_seconds']), flush=True)
            checked = 0.
            while child.poll() is None:
                try:
                    status = Path(f'/proc/{child.pid}/status').read_text()
                    rss = int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:'))) * 1024
                    rec['peak_child_RSS_bytes'] = max(rec['peak_child_RSS_bytes'], rss)
                    if rss > b['host_RSS_GiB'] * 1024 ** 3: rec['resource_violation'] = 'host_RSS'
                    if time.monotonic() - checked > 5:
                        try:
                            text = subprocess.check_output(['nvidia-smi', '-i', str(b['GPU_physical_index']), '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True, timeout=3)
                            for line in text.splitlines():
                                pid, mb = [v.strip() for v in line.split(',')]
                                if pid == str(child.pid):
                                    rec['peak_observed_GPU_MiB'] = max(rec['peak_observed_GPU_MiB'], int(mb))
                                    if int(mb) > b['GPU_process_cap_GiB'] * 1024: rec['resource_violation'] = 'GPU_process_memory'
                        except (subprocess.SubprocessError, ValueError): rec['GPU_monitor_failures'] += 1
                        checked = time.monotonic()
                    if time.monotonic() - begin >= b['GPU_total_seconds'] - 1: rec['resource_violation'] = 'GPU_process_wall_time'
                    if 'resource_violation' in rec:
                        os.killpg(child.pid, signal.SIGTERM)
                        try: child.wait(timeout=.5)
                        except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait()
                except (FileNotFoundError, ProcessLookupError, StopIteration): pass
                time.sleep(.25)
            rec['stages'].append(dict(stage=stage, pid=child.pid, command=command, exit_code=child.returncode, seconds=time.monotonic() - started))
            rec['GPU_process_seconds'] = time.monotonic() - begin
            if child.returncode:
                rec.update(status='failed', child_pid=None); put(run / 'process.json', rec)
                state = read(run / 'state.json'); state.update(status='technical_or_resource_failure', no_active_GPU_job=True)
                state['failures'].append(rec); put(run / 'state.json', state); print(rec, flush=True); return
            put(run / 'process.json', rec)
    rec.update(status='completed', child_pid=None, GPU_process_seconds=time.monotonic() - begin); put(run / 'process.json', rec)
    env = dict(os.environ); env['CUDA_VISIBLE_DEVICES'] = ''
    code = subprocess.run([sys.executable, str(ROOT / 'scripts/source_teacher_context_analysis.py'), '--run', str(run)], env=env, timeout=b['CPU_analysis_seconds'] + 10).returncode
    rec['CPU_analysis_exit_code'] = code; put(run / 'process.json', rec)
    print(dict(status='GPU_completed', CPU_analysis_exit_code=code, seconds=rec['GPU_process_seconds']), flush=True)
    if code: raise SystemExit(code)


def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'fit', 'extract', 'supervise']); p.add_argument('--run'); args = p.parse_args()
    if args.stage == 'prepare': prepare(); return
    run = (ROOT / args.run).resolve()
    {'fit': gpu, 'extract': binding.extract, 'supervise': supervise}[args.stage](run)


if __name__ == '__main__': main()
