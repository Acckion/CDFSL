"""Register the fixed standardized-KL control and reuse the original GPU executor."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback
import types

import numpy as np
import torch

import decision_reference_intervention as legacy
import standardized_decision_transfer as method
from run_kd_readout_replication import ROOT, read, write, sha, timer
from student_evidence_response import image_tensors, npdata, softmax


CONFIG = ROOT / 'experiments/configs/standardized_decision_intervention.json'
NEW_SOURCES = [
    'scripts/standardized_decision_transfer.py', 'scripts/standardized_decision_intervention.py',
    'scripts/analyze_standardized_decision.py', 'scripts/audit_standardized_decision_execution.py',
    'scripts/audit_standardized_decision_classification.py', 'scripts/decision_equivalence_kl.py',
    'scripts/teacher_head_transport.py', 'scripts/audit_decision_equivalence_kl.py',
    'docs/literature/decision_equivalence_kl_20261022.json',
    str(CONFIG.relative_to(ROOT)), 'docs/EXPERIMENT_RULES.md']


def normalized_target(q):
    z = np.log(np.asarray(q, dtype=np.float64))
    z -= z.mean(1, keepdims=True)
    sigma = np.sqrt(np.mean(z * z, axis=1, keepdims=True))
    assert np.isfinite(sigma).all() and (sigma > 0).all()
    return softmax(z / sigma)


def verify_parent_snapshots(parent, metadata):
    changes = {}
    inserted = '    m.update(formal_outcomes_opened=True,formal_outcomes_opened_after_prediction_freeze=True)\n'
    for name, expected in metadata['source_hashes'].items():
        snapshot = parent / 'source' / name
        assert sha(snapshot) == expected, ('Historical source snapshot changed', name)
        current = sha(ROOT / name)
        if current != expected:
            # A documented post-run accounting line is the only permitted historical drift.
            assert name == 'scripts/analyze_decision_reference.py', ('Execution source drift', name)
            old, new = snapshot.read_text(), (ROOT / name).read_text()
            assert new.count(inserted) == 1 and new.replace(inserted, '', 1) == old
            changes[name] = dict(historical_sha256=expected, current_sha256=current,
                                 exact_added_line=inserted, scope='Post-run outcome-access accounting; no training or prediction change')
    for name, expected in metadata['parent_hashes'].items():
        assert sha(name) == expected, name
    for name, expected in metadata['artifacts'].items():
        assert sha(parent / name) == expected, name
    for name, expected in metadata['imported_source_sha256'].items():
        assert sha(ROOT / 'clip_baseline' / name) == expected, name
    return changes


def prepare():
    start = time.monotonic()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    timer(cfg['budget']['CPU_prepare_seconds'])
    torch.set_num_threads(2)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_standardized_decision_intervention')
    run.mkdir()
    write(run / 'preparation_registration.json', dict(config=cfg, command=[sys.executable, *sys.argv],
          config_sha256=sha(CONFIG), status='preparing_before_GPU', outcome_access=False))
    try:
        parent = ROOT / cfg['raw_parent']
        pm = read(parent / 'metadata.json')
        assert pm['status'] == 'completed_audited'
        historical_changes = verify_parent_snapshots(parent, pm)
        tasks = read(parent / 'tasks.json')
        images = read(parent / 'images.json')
        inputs = read(parent / 'inputs.json')
        splits = read(parent / 'splits.json')
        assert len(tasks) == 4 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
        oldrows = {(r['task_id'], r['condition']): r for r in map(json.loads, (parent / 'full_conditions.jsonl').read_text().splitlines())}
        prior = npdata(parent / 'targets.npz')
        scores = npdata(parent / 'scores.npz')
        targets, pins, newinputs, checks = {}, {}, [], {}

        def pin(path, expected=None):
            path = Path(path)
            actual = sha(path)
            if expected is not None:
                assert actual == expected, str(path)
            pins[str(path)] = actual

        for name in ['metadata.json', 'tasks.json', 'images.json', 'inputs.json', 'splits.json', 'targets.npz', 'full_conditions.jsonl', 'scores.npz', 'audit.json']:
            pin(parent / name)
        for name, expected in pm['source_hashes'].items():
            pin(parent / 'source' / name, expected)
        pin(ROOT / cfg['equivalence_result'])
        pin(ROOT / pm['weights'], pm['weights_sha256'])
        for task, item in zip(tasks, inputs):
            tid = task['task_id']
            assert item['task_id'] == tid and task['episode_id'] == cfg['episode_id']
            u, e = splits[tid]['U40'], splits[tid]['E']
            assert len(u) == 40 and len(e) == 35 and not set(u) & set(e)
            qt = prior[tid + '__teacher_reference']
            qn = prior[tid + '__native_anchor']
            pin(item['teacher_path'])
            pin(item['probe_input_path'])
            np.testing.assert_array_equal(qt[u], softmax(npdata(item['teacher_path'])['original']).mean(0)[u])
            np.testing.assert_array_equal(qt[u], scores[tid + '__teacher'][u])
            np.testing.assert_array_equal(qn[u], scores[tid + '__native'][u])
            value = normalized_target(qt[u])
            ranked = legacy.rank_native(value, qn[u])
            for dtype in [np.float64, np.float32]:
                np.testing.assert_array_equal(np.sort(value.astype(dtype)), np.sort(ranked.astype(dtype)))
            assert np.array_equal(value.argmax(1), qt[u].argmax(1))
            assert np.array_equal(ranked.argmax(1), qn[u].argmax(1))
            for name, q in zip(cfg['new_conditions'], [value, ranked]):
                target = np.zeros((100, 5), dtype=np.float64)
                target[u] = q
                assert np.all(target[u] > 0) and not np.any(target[e]) and not np.any(target[:25])
                targets[tid + '__' + name] = target
            for name in ['point_q', 'real', 'shuffled']:
                targets[tid + '__' + name] = prior[tid + '__' + name]
            targets[tid + '__native_anchor'] = qt
            controls = {**item['controls'], 'historical_native_anchor': item['controls']['anchor_only']}
            for condition, alias in [('teacher_reference', 'anchor_only'), ('native_rank_teacher_confidence', 'raw_rank')]:
                row = oldrows[tid, condition]
                controls[alias] = dict(path=str(parent / row['output']), sha256=row['output_sha256'],
                    checkpoint=str(parent / row['adapters']), checkpoint_sha256=row['adapters_sha256'],
                    initial_hash=row['initial_adapters_sha256'], trained_hash=row['trained_adapters_sha256'])
                pin(parent / row['trajectory'], row['trajectory_sha256'])
            for control in controls.values():
                pin(control['path'], control['sha256'])
                if 'checkpoint' in control:
                    pin(control['checkpoint'], control['checkpoint_sha256'])
            views, hashes = image_tensors(task, images, read(item['probe_input_path'])['interventions'])
            assert hashes == item['input_hashes']
            del views
            for key in task['image_keys']:
                pin(images[key]['path'], images[key]['sha256'])
            checks[tid] = dict(target_probability_multisets_bitexact_FP64_and_FP32=True,
                teacher_and_rank_operating_orders_preserved=True, raw_teacher_targets_bitexact=True,
                auxiliary_targets_only_on_U40=True, same_initial_hash_as_raw_teacher=controls['anchor_only']['initial_hash'])
            newinputs.append({**item, 'controls': controls})
        smoke = method.cpu_smoke()
        smoke.update(real_target_checks=checks, all400raw_images_and1200views_verified=True, query_labels_used=False)
        for name, value in [('tasks.json', tasks), ('images.json', images), ('inputs.json', newinputs), ('splits.json', splits), ('CPU_smoke.json', smoke)]:
            write(run / name, value)
        write(run / 'historical_source_accounting.json', historical_changes)
        np.savez_compressed(run / 'targets.npz', **targets)
        sources = list(dict.fromkeys(list(pm['source_hashes']) + NEW_SOURCES))
        for name in sources:
            dest = run / 'source' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, dest)
        for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--binary']),
                              ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
            (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
        m = dict(status='registered_before_GPU', config=cfg, source_hashes={p: sha(ROOT / p) for p in sources}, parent_hashes=pins,
                 artifacts={p: sha(run / p) for p in ['tasks.json', 'images.json', 'inputs.json', 'splits.json', 'targets.npz', 'CPU_smoke.json',
                            'git-status.txt', 'git.diff', 'pip-freeze.txt', 'preparation_registration.json', 'historical_source_accounting.json']},
                 weights=pm['weights'], weights_sha256=pm['weights_sha256'], source_provenance=pm['source_provenance'],
                 imported_source_sha256=pm['imported_source_sha256'], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                 python=sys.version, torch=torch.__version__, numpy=np.__version__, command=[sys.executable, *sys.argv],
                 CPU_prepare_seconds=time.monotonic() - start, peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                 stages={}, failures=[], formal_outcomes_opened=False, confirmation=False, new_method_claim=False, goal_complete=False,
                 execution_contract='Original train and execute code objects; private standardized auxiliary KL only. Replay alias points to historical raw teacher, not native-anchor training.')
        assert m['peak_host_RSS_bytes'] <= cfg['budget']['host_memory_GiB'] * 2**30
        write(run / 'metadata.json', m)
        write(run / 'registered_metadata.json', m)
        legacy.verify(run, m)
        timer(0)
        print(json.dumps(dict(run=str(run.relative_to(ROOT)), status=m['status'], CPU_prepare_seconds=m['CPU_prepare_seconds'], CPU_smoke=smoke)), flush=True)
    except BaseException as exc:
        write(run / 'preparation_failure.json', dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(),
              CPU_seconds=time.monotonic() - start, GPU_seconds=0))
        raise


def execute(run, stage):
    facade = method.MethodFacade(stage)
    fn = types.FunctionType(legacy.execute.__code__, {**legacy.execute.__globals__, 'method': facade},
                            name=legacy.execute.__name__, argdefs=legacy.execute.__defaults__, closure=legacy.execute.__closure__)
    assert fn.__code__ is legacy.execute.__code__
    return fn(run, stage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'smoke', 'replay', 'full', 'pipeline'])
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'pipeline':
        for stage in ['smoke', 'replay', 'full']:
            execute(args.run.resolve(), stage)
    else:
        execute(args.run.resolve(), args.stage)
