"""One fixed-dose utility diagnostic; all fits precede new E inference."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch

import compare_adaptation as base
import response_native_anchor as original
from response_fixed_horizon import train as auxiliary_train
from response_horizon_utility import train_native
from run_atha_specificity import state_hash
from run_evidence_response_intervention import quiet_model, verify
from run_kd_image_binding import pack_attention_tensor, unpack_attention_tensor
from run_kd_readout_replication import ROOT, read, write, sha, timer
from run_reachable_response_control import logp, metrics
from student_evidence_response import image_tensors, npdata, predict, softmax

CONFIG = ROOT / 'experiments/configs/response_horizon_utility.json'


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def prepare():
    begin = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    parents = {k: ROOT / p for k, p in cfg['parents'].items()}
    metas = {k: read(p / 'metadata.json') for k, p in parents.items()}
    for k, p in parents.items():
        assert metas[k]['status'] == 'completed_audited'
        verify(p, metas[k])
    assert read(parents['horizon'] / 'summary.json')['audit']['status'] == 'passed'
    assert read(parents['factorial'] / 'audit.json')['status'] == 'passed'
    tasks = read(parents['horizon'] / 'tasks.json')
    assert len(tasks) == 4 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(t['episode_id'] == cfg['episode_id'] for t in tasks)
    taskmap = {t['task_id']: t for t in read(parents['factorial'] / 'tasks.json')}
    items = {i['task_id']: i for i in read(parents['factorial'] / 'inputs.json')}
    frows = {(r['task_id'], r['condition']): r for r in rows(parents['factorial'] / 'full_conditions.jsonl')}
    hrows = {r['task_id']: r for r in rows(parents['horizon'] / 'full_conditions.jsonl') if r['family'] == 'external_native'}
    splits = read(parents['horizon'] / 'splits.json')
    other_splits = read(parents['factorial'] / 'splits.json')
    all_images = read(parents['horizon'] / 'images.json')
    images = {key: all_images[key] for task in tasks for key in task['image_keys']}
    bank = npdata(parents['factorial'] / 'targets.npz')
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_response_horizon_utility')
    run.mkdir()
    (run / 'teacher').mkdir()
    pins = []
    for key, p in parents.items():
        pins += [p / f for f in ['metadata.json', 'registered_metadata.json', 'tasks.json', 'inputs.json', 'splits.json', 'targets.npz', 'full_conditions.jsonl']]
        pins.append(p / ('summary.json' if key == 'horizon' else 'audit.json'))
    targets, inputs = {}, []
    hash_count = 0
    for task in tasks:
        tid = task['task_id']
        assert task == taskmap[tid] and splits[tid] == other_splits[tid]
        it, sp = items[tid], splits[tid]
        assert sha(it['probe_input_path']) == it['probe_input_sha256']
        pins.append(Path(it['probe_input_path']))
        views, hashes = image_tensors(task, images, read(it['probe_input_path'])['interventions'])
        assert hashes == it['input_hashes']
        hash_count += sum(len(v) for v in hashes.values())
        del views
        gc.collect()
        allowed = list(range(25)) + sp['U40']
        packet = {k: bank[tid + '__' + k].copy() for k in ['point_q', 'real', 'native_anchor']}
        packet['real'][sp['E']] = 0
        entropy = int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(np.random.SeedSequence([cfg['shuffle']['seed'], entropy]))
        shuffled = packet['real'].copy()
        mapping = {}
        for group, ids in [('S', list(range(25))), ('U', sp['U40'])]:
            shift = int(rng.integers(1, len(ids)))
            destinations = np.asarray(ids)
            sources = destinations[(np.arange(len(ids)) + shift) % len(ids)]
            assert np.all(destinations != sources)
            shuffled[destinations] = packet['real'][sources]
            assert sorted(shuffled[destinations].reshape(len(ids), -1).tolist()) == sorted(packet['real'][destinations].reshape(len(ids), -1).tolist())
            mapping[group] = dict(shift=shift, destinations=destinations.tolist(), sources=sources.tolist())
        sp['shuffle_SU'] = mapping
        packet['shuffled_SU'] = shuffled
        assert not np.any(packet['native_anchor'][list(range(25)) + sp['E']])
        for key, value in packet.items():
            targets[tid + '__' + key] = value
        controls = {}
        cached = task['cached']
        controls['native'] = dict(checkpoint100=cached['adapters'], checkpoint100_sha256=cached['adapters_sha256'],
                                  trained_hash100=cached['trained_adapters_sha256'], output100=it['native']['path'], output100_sha256=it['native']['sha256'])
        ar = frows[tid, 'anchor_only']
        controls['anchor_only'] = dict(checkpoint100=str(parents['factorial'] / ar['adapters']), checkpoint100_sha256=ar['adapters_sha256'],
                                       trained_hash100=ar['trained_adapters_sha256'], output100=str(parents['factorial'] / ar['output']), output100_sha256=ar['output_sha256'],
                                       trajectory100=str(parents['factorial'] / ar['trajectory']), trajectory100_sha256=ar['trajectory_sha256'])
        hr, fr = hrows[tid], frows[tid, 'real_response_anchor']
        real = dict(output100=str(parents['factorial'] / fr['output']), output100_sha256=fr['output_sha256'])
        for h in [100, 200]:
            real['checkpoint' + str(h)] = str(parents['horizon'] / hr['checkpoint_' + str(h)])
            real['checkpoint' + str(h) + '_sha256'] = hr['checkpoint_' + str(h) + '_sha256']
            real['SU_output' + str(h)] = str(parents['horizon'] / hr['output_' + str(h)])
            real['SU_output' + str(h) + '_sha256'] = hr['output_' + str(h) + '_sha256']
        controls['response_real'] = real
        for condition, entry in controls.items():
            for key, value in list(entry.items()):
                if key.endswith('_sha256') or key.startswith('trained_hash'):
                    continue
                assert sha(value) == entry[key + '_sha256']
                pins.append(Path(value))
            for key in [k for k in entry if k.startswith('checkpoint') and not k.endswith('_sha256')]:
                ck = torch.load(entry[key], map_location='cpu', weights_only=True)
                assert state_hash(ck['initial'], list(ck['initial'])) == cached['initial_adapters_sha256']
                if key == 'checkpoint100' and 'trained_hash100' in entry:
                    assert state_hash(ck['trained'], list(ck['trained'])) == entry['trained_hash100']
                del ck
        tp = parents['factorial'] / it['teacher_path']
        assert sha(tp) == it['teacher_sha256']
        pins.append(tp)
        shutil.copy2(tp, run / 'teacher' / (tid + '.npz'))
        inputs.append(dict(task_id=tid, controls=controls, probe_input_path=it['probe_input_path'], probe_input_sha256=it['probe_input_sha256'],
                           input_hashes=hashes, teacher_path='teacher/' + tid + '.npz', teacher_sha256=sha(tp)))
    for name, value in [('tasks.json', tasks), ('images.json', images), ('splits.json', splits), ('inputs.json', inputs)]:
        write(run / name, value)
    np.savez_compressed(run / 'targets.npz', **targets)
    sources = dict(metas['horizon']['source_hashes'])
    for name, h in metas['factorial']['source_hashes'].items():
        assert name not in sources or sources[name] == h
        sources[name] = h
    for name in ['scripts/run_response_horizon_utility.py', 'scripts/response_horizon_utility.py', str(CONFIG.relative_to(ROOT)), *cfg['literature']]:
        sources[name] = sha(ROOT / name)
    for name, h in sources.items():
        assert sha(ROOT / name) == h
        dest = run / 'source' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                           ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    pm = metas['horizon']
    artifact_names = ['tasks.json', 'images.json', 'splits.json', 'inputs.json', 'targets.npz'] + [i['teacher_path'] for i in inputs]
    m = dict(status='registered_before_GPU', registered_UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
             source_hashes=sources, parent_hashes={str(p): sha(p) for p in pins}, artifacts={f: sha(run / f) for f in artifact_names},
             weights=pm['weights'], weights_sha256=pm['weights_sha256'], source_provenance=pm['source_provenance'], imported_source_sha256=pm['imported_source_sha256'],
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), python=sys.version, torch=torch.__version__, numpy=np.__version__,
             command=[sys.executable, *sys.argv], CPU_prepare_seconds=time.monotonic() - begin, input_hash_checks=hash_count,
             stages={}, failures=[], GPU_stage_wall_seconds={}, formal_outcomes_opened=False, new_E_forwards_opened=False,
             exposure='All four ep04 tasks and historical E outcomes are development. No new confirmation claim.', goal_complete=False)
    write(run / 'metadata.json', m)
    write(run / 'registered_metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)), status=m['status'], CPU_seconds=m['CPU_prepare_seconds'], input_hash_checks=hash_count)), flush=True)


def packet_for(bank, tid, condition):
    packet = {k: bank[tid + '__' + k] for k in ['point_q', 'real', 'native_anchor']}
    packet['shuffled'] = bank[tid + '__shuffled_SU']
    selected = dict(packet)
    if condition == 'response_shuffled_SU':
        selected['real'] = packet['shuffled']
    return packet, selected


def smoke_one(task, condition, model, params, initial, names, views, labels, packet, selected, split, cfg, cpdir, header):
    if condition == 'native':
        recorded = []
        hook = model.register_forward_hook(lambda module, args, output: recorded.append(output.detach().float().cpu().numpy().tolist()))
        reference = base.train_support(model, params, views[:25, 0].cuda(), labels, 'joint', 2, task['optimizer_seed'])
        hook.remove()
    else:
        reference = original.train(model, params, views, labels, packet, split['denominator'], split,
                                   'anchor_only' if condition == 'anchor_only' else 'shuffled_response_anchor', 2, task['optimizer_seed'], cfg['training'])
    expected = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in names}
    base.restore(model, initial)
    if condition == 'native':
        a = train_native(model, params, views[:25, 0].cuda(), labels, 1, task['optimizer_seed'], cpdir, header, [1])
        base.restore(model, initial)
        trace = train_native(model, params, views[:25, 0].cuda(), labels, 2, task['optimizer_seed'], cpdir, header, [2], resume=a['checkpoints'][1]['path'])
        assert [r['training_logits'] for r in trace['trajectory']] == recorded
        assert trace['trajectory'][0]['hardCE'] == reference['first_train_loss'] and trace['trajectory'][1]['hardCE'] == reference['last_train_loss']
    else:
        tc = dict(cfg['training'], response_weight=0. if condition == 'anchor_only' else cfg['training']['response_weight'])
        a = auxiliary_train(model, params, views, labels, selected, split['denominator'], split, 1, task['optimizer_seed'], tc, cpdir, header, [1])
        base.restore(model, initial)
        trace = auxiliary_train(model, params, views, labels, selected, split['denominator'], split, 2, task['optimizer_seed'], tc, cpdir, header, [2], resume=a['checkpoints'][1]['path'])
        assert reference['trajectory'] == trace['trajectory']
    assert all(torch.equal(p.detach().cpu(), expected[n]) for n, p in model.named_parameters() if n in names)
    return trace


def execute(run, stage):
    m = read(run / 'metadata.json')
    cfg, b = m['config'], m['config']['budget']
    assert stage not in m['stages']
    if stage == 'full':
        assert m['stages']['smoke']['status'] == 'completed'
    if stage == 'evaluate':
        assert m['stages']['full']['status'] == 'completed'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(b['physical_GPU'])
    assert os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True'
    remaining = b['total_GPU_seconds_including_failures'] - sum(m['GPU_stage_wall_seconds'].values())
    timer(remaining - b['termination_margin_seconds'])
    begin = time.monotonic()
    progress = dict(status='running', completed_cases=0, optimizer_steps=0, E_forwards=0, command=[sys.executable, *sys.argv],
                    environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'PYTORCH_CUDA_ALLOC_CONF', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']})
    m['stages'][stage] = progress
    m['status'] = stage + '_running'

    def save():
        progress['elapsed_seconds'] = time.monotonic() - begin
        progress['peak_host_RSS_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        assert progress['peak_host_RSS_bytes'] < b['host_memory_GiB'] * 2 ** 30
        if torch.cuda.is_initialized():
            progress['peak_GPU_reserved_bytes'] = torch.cuda.max_memory_reserved()
        write(run / 'metadata.json', m)

    save()
    try:
        verify(run, m)
        torch.set_num_threads(b['CPU_threads'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(b['allocator_GiB'] * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
        free, _ = torch.cuda.mem_get_info()
        assert free > 3.1 * 2 ** 30
        progress.update(GPU_name=torch.cuda.get_device_name(), CUDA_build=torch.version.cuda, initial_free_bytes=free)
        (run / (stage + '_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state = torch.jit.load(str(ROOT / m['weights']), map_location='cpu').state_dict()
        tasks, images, splits, bank = read(run / 'tasks.json'), read(run / 'images.json'), read(run / 'splits.json'), npdata(run / 'targets.npz')
        inputs = {i['task_id']: i for i in read(run / 'inputs.json')}
        formal = {(r['task_id'], r['condition']): r for r in rows(run / 'full_conditions.jsonl')} if stage == 'evaluate' else {}
        out = run / (stage + '_outputs')
        out.mkdir()
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor, unpack_attention_tensor), (run / (stage + '_conditions.jsonl')).open('x') as stream:
            for task in tasks:
                tid, it = task['task_id'], inputs[task['task_id']]
                split = splits[tid]
                views, hashes = image_tensors(task, images, read(it['probe_input_path'])['interventions'])
                assert hashes == it['input_hashes']
                labels = torch.arange(5, device='cuda').repeat_interleave(5)
                for condition in cfg['conditions'] if stage == 'evaluate' else cfg['new_training_conditions']:
                    progress.update(current_task=tid, current_condition=condition)
                    save()
                    packet, selected = packet_for(bank, tid, condition)
                    if stage == 'evaluate':
                        for horizon in [100, 200]:
                            model, params, initial, names = quiet_model(task, state)
                            if condition == 'response_real':
                                cp = Path(it['controls'][condition]['checkpoint' + str(horizon)])
                            else:
                                cp = run / formal[tid, condition]['checkpoint_' + str(horizon)]
                            ck = torch.load(cp, map_location='cpu', weights_only=True)
                            assert state_hash(ck['initial'], list(ck['initial'])) == task['cached']['initial_adapters_sha256']
                            with torch.no_grad():
                                for n, p in model.named_parameters():
                                    if n in names:
                                        p.copy_(ck['trained'][n].to(device=p.device, dtype=p.dtype))
                            assert state_hash({n: p.detach().cpu() for n, p in model.named_parameters() if n in names}, names) == state_hash(ck['trained'], names)
                            del ck
                            model.eval()
                            packed = torch.cat([views[:, 0], views[:, 1:].reshape(200, 3, 224, 224)])
                            z = predict(model, params, packed)
                            assert z.shape == (300, 5)
                            original_z, changed_z = z[:100], z[100:].reshape(100, 2, 5)
                            archive = it['controls'].get(condition, {})
                            if horizon == 100 and 'output100' in archive:
                                old = npdata(archive['output100'])
                                np.testing.assert_array_equal(original_z, old['original'])
                                np.testing.assert_array_equal(changed_z, old['changed'])
                                del old
                            if condition == 'response_real':
                                old = npdata(archive['SU_output' + str(horizon)])
                                allowed = old['allowed_rows']
                                np.testing.assert_array_equal(original_z[allowed], old['original'])
                                np.testing.assert_array_equal(changed_z[allowed], old['changed'])
                                del old
                            path = out / (tid + '_' + condition + '_' + str(horizon) + '.npz')
                            np.savez_compressed(path, original=original_z, changed=changed_z)
                            row = dict(task_id=tid, dataset=task['dataset'], condition=condition, horizon=horizon,
                                       output=str(path.relative_to(run)), output_sha256=sha(path), checkpoint=str(cp), checkpoint_sha256=sha(cp),
                                       archived100_output_exact=horizon == 100 and 'output100' in archive,
                                       real_SU_output_exact=condition == 'response_real', E_image_views=105, frozen_inference=True)
                            stream.write(json.dumps(row) + '\n')
                            stream.flush()
                            progress['completed_cases'] += 1
                            progress['E_forwards'] += 105
                            m['new_E_forwards_opened'] = True
                            save()
                            del model, params, initial, packed, z, original_z, changed_z
                            gc.collect()
                            torch.cuda.empty_cache()
                        continue
                    model, params, initial, names = quiet_model(task, state)
                    cpdir = out / (tid + '_' + condition)
                    header = dict(task_id=tid, condition=condition, initial_hash=task['cached']['initial_adapters_sha256'], registered_metadata_sha256=sha(run / 'registered_metadata.json'))
                    if stage == 'smoke':
                        trace = smoke_one(task, condition, model, params, initial, names, views, labels, packet, selected, split, cfg, cpdir, header)
                        actual_steps = 4
                    else:
                        prefix = {100: it['controls'][condition]['trained_hash100']} if condition in ['native', 'anchor_only'] else {}
                        if condition == 'native':
                            trace = train_native(model, params, views[:25, 0].cuda(), labels, 200, task['optimizer_seed'], cpdir, header, cfg['training']['checkpoint_steps'], prefix_expected=prefix)
                        else:
                            tc = dict(cfg['training'], response_weight=0. if condition == 'anchor_only' else cfg['training']['response_weight'])
                            trace = auxiliary_train(model, params, views, labels, selected, split['denominator'], split, 200, task['optimizer_seed'], tc, cpdir, header, cfg['training']['checkpoint_steps'], prefix_expected=prefix)
                        if condition == 'anchor_only':
                            old = read(it['controls'][condition]['trajectory100'])['trajectory']
                            assert trace['trajectory'][:100] == old
                        actual_steps = 200
                    assert all(torch.equal(p.detach().cpu(), initial[n]) for n, p in model.named_parameters() if n not in names)
                    tp = cpdir / 'trajectory.json'
                    write(tp, trace)
                    row = dict(task_id=tid, dataset=task['dataset'], condition=condition, optimizer_steps=actual_steps,
                               trajectory=str(tp.relative_to(run)), trajectory_sha256=sha(tp), frozen_parameters_exact=True, E_image_forwards=0)
                    if stage == 'smoke':
                        row['original_and_resume_byte_exact'] = True
                    else:
                        for horizon in [100, 200]:
                            cp = Path(trace['checkpoints'][horizon]['path'])
                            row['checkpoint_' + str(horizon)] = str(cp.relative_to(run))
                            row['checkpoint_' + str(horizon) + '_sha256'] = sha(cp)
                        row['archived100_parameters_exact'] = condition in ['native', 'anchor_only']
                    stream.write(json.dumps(row) + '\n')
                    stream.flush()
                    progress['completed_cases'] += 1
                    progress['optimizer_steps'] += actual_steps
                    save()
                    print(json.dumps(dict(stage=stage, completed_cases=progress['completed_cases'], elapsed_seconds=progress['elapsed_seconds'])), flush=True)
                    del model, params, initial, trace
                    gc.collect()
                    torch.cuda.empty_cache()
                    assert torch.cuda.memory_allocated() < 128 * 2 ** 20
                del views, labels
        progress['status'] = 'completed'
        m['status'] = stage + '_completed'
        save()
    except BaseException as exc:
        progress['status'] = 'failed'
        m['status'] = 'technical_failure'
        m['failures'].append(dict(stage=stage, type=type(exc).__name__, message=str(exc)))
        save()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def analyze(run):
    begin = time.monotonic()
    m = read(run / 'metadata.json')
    cfg = m['config']
    assert m['status'] == 'evaluate_completed' and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    timer(cfg['budget']['CPU_analysis_seconds'])
    verify(run, m)
    bank, splits = npdata(run / 'targets.npz'), read(run / 'splits.json')
    inputs = {i['task_id']: i for i in read(run / 'inputs.json')}
    evaluated = rows(run / 'evaluate_conditions.jsonl')
    assert len(evaluated) == 32
    formal = rows(run / 'full_conditions.jsonl')
    smoke = rows(run / 'smoke_conditions.jsonl')
    assert len(formal) == len(smoke) == 12
    errors = dict(softCE=0., hardCE_FP64_difference=0., response=0., anchor=0.)
    count = 0
    for stage, data in [('smoke', smoke), ('full', formal)]:
        assert m['stages'][stage]['status'] == 'completed'
        for row in data:
            assert sha(run / row['trajectory']) == row['trajectory_sha256']
            trace = read(run / row['trajectory'])
            tid, condition = row['task_id'], row['condition']
            packet, selected = packet_for(bank, tid, condition)
            sp = splits[tid]
            records = trace['trajectory']
            assert len(records) == (2 if stage == 'smoke' else 200)
            for step, record in enumerate(records):
                assert record['step'] == step
                order = np.asarray(record['support_permutation'])
                assert sorted(order.tolist()) == list(range(25))
                lp = logp(record['training_logits'])
                hard = float(-lp[np.arange(25), order // 5].mean())
                error = abs(hard - record['hardCE'])
                errors['hardCE_FP64_difference'] = max(errors['hardCE_FP64_difference'], error)
                assert error < .003 + .002 * abs(hard)
                if condition != 'native':
                    soft = float(-(packet['point_q'][order].astype(np.float32) * lp).sum(1).mean())
                    errors['softCE'] = max(errors['softCE'], abs(soft - record['softCE']))
                    assert abs(soft - record['softCE']) < 2e-6
                    ids = record['auxiliary_indices']
                    assert ids == sp['schedules']['U40'][step % 100] and not set(ids) & set(sp['E'])
                    z = np.asarray(record['auxiliary_logits'], float)
                    rt = selected['real'][ids, step % 2].astype(np.float32)
                    response = float(np.square(np.exp(logp(z[:, 1] - z[:, 0])) - .2 - rt).mean() / sp['denominator'])
                    q = selected['native_anchor'][ids[10:]].astype(np.float32)
                    anchor = float((q * (np.log(q.astype(float)) - logp(z[10:, 0]))).sum(1).mean())
                    errors['response'] = max(errors['response'], abs(response - record['response_loss']))
                    errors['anchor'] = max(errors['anchor'], abs(anchor - record['anchor_loss']))
                    assert abs(response - record['response_loss']) < 3e-5 + 1e-3 * abs(response)
                    assert abs(anchor - record['anchor_loss']) < 3e-6 + 1e-5 * abs(anchor)
                    rw = 0. if condition == 'anchor_only' else .05
                    assert abs(record['total_loss'] - (record['point_loss'] + rw * record['response_loss'] + record['anchor_loss'])) < 1e-10
                    assert record['auxiliary_RNG_unchanged']
                count += 1
            if stage == 'smoke':
                assert row['original_and_resume_byte_exact']
            else:
                for h in [100, 200]:
                    cp = run / row['checkpoint_' + str(h)]
                    assert sha(cp) == row['checkpoint_' + str(h) + '_sha256']
                    ck = torch.load(cp, map_location='cpu', weights_only=True)
                    assert ck['step'] == h and len(ck['records']) == h and len(ck['optimizers']) == 2
                    assert all(int(s['step']) == h for s in ck['optimizers'][1]['state'].values())
                    assert state_hash(ck['trained'], ck['names']) == ck['trained_hash']
                    del ck
    assert count == 2424
    episodes = []
    max_scalar_error = 0.
    for task in read(run / 'tasks.json'):
        tid, sp = task['task_id'], splits[task['task_id']]
        E, U = np.asarray(sp['E']), np.asarray(sp['U40'])
        packet, _ = packet_for(bank, tid, 'response_real')
        teacher = npdata(run / inputs[tid]['teacher_path'])
        tr = softmax(teacher['changed'] - teacher['original'][:, :, None]) - .2
        mean, den = tr.mean(0), sp['denominator']
        floor = float(np.square(tr[:, E] - mean[None, E]).mean() / den)
        native100 = npdata(inputs[tid]['controls']['native']['output100'])
        nlp = logp(native100['original'])
        nq = np.exp(nlp)
        nc = native100['original'][E].argmax(1) == (E - 25) // 15
        all_metrics, predictions = {}, {}
        for condition in cfg['conditions']:
            for h in [100, 200]:
                row = next(r for r in evaluated if r['task_id'] == tid and r['condition'] == condition and r['horizon'] == h)
                assert sha(run / row['output']) == row['output_sha256'] and sha(row['checkpoint']) == row['checkpoint_sha256']
                z = npdata(run / row['output'])
                response = softmax(z['changed'].astype(float) - z['original'].astype(float)[:, None]) - .2
                prediction, truth = z['original'][E].argmax(1), (E - 25) // 15
                correct = prediction == truth
                lp = logp(z['original'])
                kl = np.sum(nq * (nlp - lp), 1)
                allowed = list(range(25)) + sp['U40']
                fit = metrics(z['original'][allowed], z['changed'][allowed], packet, allowed, den, cfg['endpoint_references'])
                assigned = bank[tid + '__shuffled_SU'] if condition == 'response_shuffled_SU' else packet['real']
                total = float(np.square(response[None, E] - tr[:, E]).mean() / den)
                mean_error = float(np.square(response[E] - mean[E]).mean() / den)
                assert abs(total - mean_error - floor) < 1e-12
                scalar = sum(float((response[i, v, c] - mean[i, v, c]) ** 2) for i in E for v in range(2) for c in range(5)) / (len(E) * 10 * den)
                max_scalar_error = max(max_scalar_error, abs(scalar - mean_error))
                assert abs(scalar - mean_error) < 1e-12
                values = dict(**fit, E_accuracy_pp=float(correct.mean() * 100), E_correct=int(correct.sum()), E_count=len(E),
                              E_mean_response_MSE=mean_error, E_all_teacher_response_MSE=total, E_teacher_disagreement_floor=floor,
                              U_native100_KL=float(kl[U].mean()), E_native100_KL=float(kl[E].mean()),
                              E_native100_agreement=float(np.mean(prediction == native100['original'][E].argmax(1))),
                              E_native100_breaks=int((nc & ~correct).sum()), E_native100_rescues=int((~nc & correct).sum()),
                              S_assigned_response_MSE=float(np.square(response[:25] - assigned[:25]).mean() / den),
                              U_assigned_response_MSE=float(np.square(response[U] - assigned[U]).mean() / den))
                name = condition + '_' + str(h)
                all_metrics[name] = values
                predictions[name] = prediction.tolist()
        primary = {c: all_metrics['response_real_200']['E_accuracy_pp'] - all_metrics[c + '_200']['E_accuracy_pp']
                   for c in ['native', 'anchor_only', 'response_shuffled_SU']}
        changes = {c: all_metrics[c + '_200']['E_accuracy_pp'] - all_metrics[c + '_100']['E_accuracy_pp'] for c in cfg['conditions']}
        interactions = {c: changes['response_real'] - changes[c] for c in ['native', 'anchor_only', 'response_shuffled_SU']}
        episodes.append(dict(task_id=tid, dataset=task['dataset'], episode_id=task['episode_id'], metrics=all_metrics,
                             primary_real200_minus_control_pp=primary, horizon_change_pp=changes, horizon_interactions_pp=interactions,
                             E_rows=sp['E'], E_truth=((E - 25) // 15).tolist(), E_predictions=predictions))
    assert m['stages']['smoke']['optimizer_steps'] + m['stages']['full']['optimizer_steps'] == 2448
    gpu = sum(m['GPU_stage_wall_seconds'].values())
    assert gpu <= cfg['budget']['total_GPU_seconds_including_failures']
    summary = dict(status='completed_audited_pending_interpretation', episodes=episodes,
                   descriptive_macro_primary_pp={c: float(np.mean([e['primary_real200_minus_control_pp'][c] for e in episodes])) for c in ['native', 'anchor_only', 'response_shuffled_SU']},
                   descriptive_macro_horizon_change_pp={c: float(np.mean([e['horizon_change_pp'][c] for e in episodes])) for c in cfg['conditions']},
                   audit=dict(status='passed', new_trace_records_reconstructed=count, actual_optimizer_steps=2448,
                              exact_smoke_paths=12, archived_parameter_prefixes=8, evaluation_states=32,
                              archived100_output_prefixes=sum(r['archived100_output_exact'] for r in evaluated),
                              real_SU_output_prefixes=sum(r['real_SU_output_exact'] for r in evaluated),
                              max_loss_reconstruction_errors=errors, max_scalar_E_response_error=max_scalar_error),
                   resources=dict(GPU_stage_wall_seconds=gpu, GPU_cap_seconds=cfg['budget']['total_GPU_seconds_including_failures'],
                                  CPU_analysis_seconds=time.monotonic() - begin,
                                  peak_GPU_reserved_bytes=max(v['peak_GPU_reserved_bytes'] for v in m['stages'].values()),
                                  peak_host_RSS_bytes=max(v['peak_host_RSS_bytes'] for v in m['stages'].values())),
                   protocol=cfg['protocol'], statistics=cfg['evaluation']['statistics'], new_method_claim=False, goal_complete=False)
    write(run / 'summary.json', summary)
    m.update(status='completed_audited', formal_outcomes_opened=True, summary_sha256=sha(run / 'summary.json'))
    write(run / 'metadata.json', m)
    write(ROOT / 'experiments/results/response_horizon_utility_20261022.json', summary)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=summary['status'], primary=summary['descriptive_macro_primary_pp'], resources=summary['resources'])), flush=True)


def pipeline(run):
    m = read(run / 'metadata.json')
    assert m['status'] == 'registered_before_GPU'
    for stage in ['smoke', 'full', 'evaluate']:
        m = read(run / 'metadata.json')
        remaining = m['config']['budget']['total_GPU_seconds_including_failures'] - sum(m['GPU_stage_wall_seconds'].values())
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(m['config']['budget']['physical_GPU']), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        begin = time.monotonic()
        with (run / (stage + '.log')).open('w') as output:
            try:
                subprocess.run([sys.executable, __file__, stage, '--run', str(run)], cwd=ROOT, env=env,
                               stdout=output, stderr=subprocess.STDOUT, timeout=remaining, check=True)
            except BaseException as exc:
                m = read(run / 'metadata.json')
                m['GPU_stage_wall_seconds'][stage] = time.monotonic() - begin
                m['status'] = 'technical_failure'
                m['pipeline_error'] = dict(stage=stage, type=type(exc).__name__, message=str(exc))
                write(run / 'metadata.json', m)
                raise
        m = read(run / 'metadata.json')
        m['GPU_stage_wall_seconds'][stage] = time.monotonic() - begin
        write(run / 'metadata.json', m)
    analyze(run)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'smoke', 'full', 'evaluate', 'analyze', 'pipeline'])
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    else:
        assert args.run is not None
        run = args.run.resolve()
        {'smoke': lambda p: execute(p, 'smoke'), 'full': lambda p: execute(p, 'full'),
         'evaluate': lambda p: execute(p, 'evaluate'), 'analyze': analyze, 'pipeline': pipeline}[args.stage](run)
