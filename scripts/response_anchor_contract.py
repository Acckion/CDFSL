"""Cache-only audit of the actual native-point/teacher-response U contract."""
from collections import Counter
from datetime import datetime, timezone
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

from response_target_qualification import ROOT, npdata, probability, read, response, sha, write

CONFIG = ROOT / 'experiments/configs/response_anchor_contract.json'
SOURCES = ['scripts/response_anchor_contract.py', 'scripts/response_target_qualification.py',
           'scripts/response_native_anchor.py', 'scripts/evidence_response_intervention.py',
           str(CONFIG.relative_to(ROOT)), 'docs/literature/response_anchor_contract_20261022.json',
           'docs/EXPERIMENT_RULES.md']


def rank_operators(views, anchored):
    center = np.eye(5) - np.ones((5, 5)) / 5
    edges = []
    for v in views:
        row = np.zeros(3)
        row[0], row[v + 1] = -1, 1
        edges.append(np.kron(row[None], center))
    a = np.concatenate(edges, axis=0) if edges else np.zeros((0, 15))
    b = np.vstack([a, np.kron(np.array([[1., 0., 0.]]), center)]) if anchored else a
    return int(np.linalg.matrix_rank(a)) if len(a) else 0, int(np.linalg.matrix_rank(b)) if len(b) else 0


def smoke():
    rng = np.random.default_rng(20261022)
    z = rng.normal(size=(3, 5))
    delta = z[0] - z[1]
    pair = delta[:, None] - delta[None, :]
    assert abs(.5 * np.square(pair).mean() - np.square(delta - delta.mean()).mean()) < 1e-12
    assert rank_operators([0, 1], False) == (8, 8)
    assert rank_operators([0, 1], True) == (8, 12)
    return dict(status='passed', uniform_class_pair_loss_equals_centered_MSE=True,
                two_view_response_rank=8, with_point_rank=12,
                rank_scope='Raw15logitendpointcoordinates;3common-scalargaugesremain,butno meaningfulclassoffsetonafullanchoredUtriplet.', new_fits=0)


def register(cfg):
    parent = ROOT / cfg['parent_run']
    pm = read(parent / 'metadata.json')
    assert pm['status'] == 'completed_audited' and sha(parent / 'summary.json') == pm['summary_sha256']
    assert read(parent / 'audit.json')['status'] == 'passed'
    for name, value in pm['source_hashes'].items():
        assert sha(parent / 'source' / name) == value
    tasks, inputs, splits = [read(parent / f) for f in ['tasks.json', 'inputs.json', 'splits.json']]
    assert len(tasks) == 16 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == cfg['episode_ids'] for d in cfg['datasets'])
    rows = [json.loads(line) for line in (parent / 'full_conditions.jsonl').read_text().splitlines()]
    pins = {str(parent / f): sha(parent / f) for f in ['metadata.json', 'registered_metadata.json', 'summary.json',
            'audit.json', 'tasks.json', 'inputs.json', 'splits.json', 'targets.npz', 'full_conditions.jsonl']}
    outputs = {}
    for item in inputs:
        tid = item['task_id']
        row = next(r for r in rows if r['task_id'] == tid and r['condition'] == 'real_response_anchor')
        path = parent / row['output']
        assert sha(path) == row['output_sha256']
        assert sha(item['native']['path']) == item['native']['sha256']
        assert sha(parent / item['teacher_path']) == item['teacher_sha256']
        pins[str(path)] = row['output_sha256']
        pins[item['native']['path']] = item['native']['sha256']
        pins[str(parent / item['teacher_path'])] = item['teacher_sha256']
        outputs[tid] = str(path)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_response_anchor_contract')
    run.mkdir()
    for name in SOURCES:
        target = run / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                          ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    m = dict(status='registered_before_new_reference_quality_and_contract_outcomes', registered_UTC=datetime.now(timezone.utc).isoformat(),
             config=cfg, parent=str(parent), input_hashes=pins, source_hashes={f: sha(ROOT / f) for f in SOURCES},
             outputs=outputs, git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             python=sys.version, numpy=np.__version__, command=[sys.executable, *sys.argv],
             environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
             source_provenance=pm['source_provenance'], weights_sha256=pm['weights_sha256'],
             new_fits=0, new_model_forwards=0, goal_complete=False)
    write(run / 'registered_metadata.json', m)
    write(run / 'metadata.json', m)
    return run, m, tasks, {i['task_id']: i for i in inputs}, splits


def classify(truth, native, teacher, all_teachers, student):
    pn, pt, ps = native.argmax(1), teacher.argmax(1), student.argmax(1)
    nc, tc, sc = pn == truth, pt == truth, ps == truth
    result = dict(n=len(truth), native_correct=int(nc.sum()), teacher_mean_probability_correct=int(tc.sum()),
                  student_correct=int(sc.sum()), teacher_native_disagree=int((pn != pt).sum()),
                  teacher_rescues_native=int((~nc & tc).sum()), teacher_breaks_native=int((nc & ~tc).sum()),
                  native_wrong_all5teacher_correct=int((~nc & (all_teachers.argmax(2) == truth[None]).all(0)).sum()),
                  native_correct_all5teacher_wrong=int((nc & (all_teachers.argmax(2) != truth[None]).all(0)).sum()),
                  student_keeps_native_error_when_teacher_correct=int((~nc & tc & (ps == pn)).sum()),
                  student_corrects_when_native_wrong_teacher_correct=int((~nc & tc & sc).sum()),
                  native_to_teacher_KL=float((native * (np.log(native) - np.log(teacher))).sum(1).mean()),
                  actual_student_native_KL=float((native * (np.log(native) - np.log(student))).sum(1).mean()),
                  actual_student_teacher_KL=float((teacher * (np.log(teacher) - np.log(student))).sum(1).mean()),
                  native_predictions=pn.tolist(), teacher_predictions=pt.tolist(), student_predictions=ps.tolist(), truth=truth.tolist())
    scalar = {k: 0 for k in ['native_correct', 'teacher_mean_probability_correct', 'student_correct',
                             'teacher_native_disagree', 'teacher_rescues_native', 'teacher_breaks_native']}
    for i, y in enumerate(truth):
        a, b, c = [max(range(5), key=lambda k: float(row[k])) for row in [native[i], teacher[i], student[i]]]
        scalar['native_correct'] += int(a == y)
        scalar['teacher_mean_probability_correct'] += int(b == y)
        scalar['student_correct'] += int(c == y)
        scalar['teacher_native_disagree'] += int(a != b)
        scalar['teacher_rescues_native'] += int(a != y and b == y)
        scalar['teacher_breaks_native'] += int(a == y and b != y)
    assert all(result[k] == v for k, v in scalar.items())
    assert result['teacher_mean_probability_correct'] - result['native_correct'] == result['teacher_rescues_native'] - result['teacher_breaks_native']
    return result


def execute(run, m, tasks, inputs, splits):
    parent = Path(m['parent'])
    bank = npdata(parent / 'targets.npz')
    old = {e['task_id']: e for e in read(parent / 'summary.json')['episodes']}
    episodes, arrays, rank_counts = [], {}, Counter()
    maximum_packet, maximum_endpoint, checked = 0., 0., 0
    for task in tasks:
        tid = task['task_id']
        item = inputs[tid]
        U, E = np.asarray(splits[tid]['U40']), np.asarray(splits[tid]['E'])
        native_z, teacher_z, student_z = npdata(item['native']['path']), npdata(parent / item['teacher_path']), npdata(m['outputs'][tid])
        pn = probability(native_z['original'])
        teachers = probability(teacher_z['original'])
        pt = teachers.mean(0)
        ps = probability(student_z['original'])
        rp = probability(teacher_z['changed'] - teacher_z['original'][:, :, None])
        target_r = rp.mean(0)
        target_r[:25] = rp[np.arange(25) % 5, np.arange(25)]
        err = float(abs(target_r[np.r_[np.arange(25), U]] - .2 - bank[tid + '__real'][np.r_[np.arange(25), U]]).max())
        maximum_packet = max(maximum_packet, err)
        assert err < 1e-14
        np.testing.assert_allclose(bank[tid + '__native_anchor'][U], pn[U], atol=1e-14, rtol=0)
        assert not bank[tid + '__native_anchor'][np.r_[np.arange(25), E]].any()
        assert np.all(pn > 0) and np.all(pt > 0) and np.all(target_r > 0)
        exposure = Counter()
        for step, ids in enumerate(splits[tid]['schedules']['U40']):
            assert len(ids) == 25 and all(i < 25 for i in ids[:10]) and all(i in U for i in ids[10:])
            for i in ids[10:]:
                exposure[i, 'anchor'] += 1
                exposure[i, step % 2] += 1
        coverage = []
        for i in U:
            views = [v for v in [0, 1] if exposure[i, v] > 0]
            ranks = rank_operators(views, exposure[i, 'anchor'] > 0)
            rank_counts[ranks] += 1
            coverage.append(dict(row=int(i), anchor_samples=exposure[i, 'anchor'], view_samples=[exposure[i, v] for v in [0, 1]], response_rank=ranks[0], combined_rank=ranks[1]))
        for name, original in [('native_reference', pn[U]), ('teacher_reference', pt[U])]:
            original_log = np.log(original)
            changed_log = original_log[:, None] + np.log(target_r[U])
            changed = probability(changed_log)
            recovered = probability(np.log(changed) - original_log[:, None])
            independently_completed = original[:, None] * target_r[U]
            independently_completed /= independently_completed.sum(2, keepdims=True)
            maximum_endpoint = max(maximum_endpoint, float(abs(recovered - target_r[U]).max()), float(abs(changed - independently_completed).max()))
            np.testing.assert_allclose(recovered, target_r[U], atol=2e-14, rtol=0)
            np.testing.assert_allclose(changed, independently_completed, atol=2e-14, rtol=0)
            arrays[tid + '__' + name + '__original'] = original
            arrays[tid + '__' + name + '__completed_changed'] = changed
            checked += len(U) * 2
        rec = dict(task_id=tid, dataset=task['dataset'], episode_id=task['episode_id'], coverage=coverage, groups={})
        for group, rows in [('U40', U), ('E35', E)]:
            truth = (rows - 25) // 15
            rec['groups'][group] = classify(truth, pn[rows], pt[rows], teachers[:, rows], ps[rows])
            rec['groups'][group]['rows'] = rows.tolist()
        metrics = old[tid]['metrics']['real_response_anchor']
        assert abs(rec['groups']['U40']['actual_student_native_KL'] - metrics['U_native_KL']) < 1e-12
        assert abs(rec['groups']['E35']['student_correct'] * 100 / 35 - metrics['E_accuracy_pp']) < 1e-12
        episodes.append(rec)
    np.savez_compressed(run / 'completed_endpoints.npz', **arrays)
    audit = dict(status='passed', tasks=16, actual_native_anchor_packets_verified=16,
        response_packets_verified=16, max_response_packet_error=maximum_packet,
        reference_view_endpoints_reconstructed=checked, max_completed_endpoint_error=maximum_endpoint,
        U_native_KL_and_E_accuracy_reproduced=16, scalar_classification_groups_verified=32,
        U_rank_count={str(k): v for k, v in rank_counts.items()}, support_training_mode_equivalence_assumed=False)
    write(run / 'audit.json', audit)
    counts = ['n', 'native_correct', 'teacher_mean_probability_correct', 'student_correct', 'teacher_native_disagree',
              'teacher_rescues_native', 'teacher_breaks_native', 'native_wrong_all5teacher_correct',
              'native_correct_all5teacher_wrong', 'student_keeps_native_error_when_teacher_correct',
              'student_corrects_when_native_wrong_teacher_correct']
    aggregate = {group: {scope: {key: sum(e['groups'][group][key] for e in episodes if scope == 'all16' or e['dataset'] == scope)
                  for key in counts} for scope in ['all16', *m['config']['datasets']]} for group in ['U40', 'E35']}
    return dict(status='completed_audited_pending_interpretation', episodes=episodes, aggregate_counts=aggregate, audit=audit,
        scope='16olddevelopmenttasks;oraclepointreferencequalityandrawendpointconstraints,notatraininginterventionororiginal-image-onlyclassifier.',
        new_method_claim=False, goal_complete=False)


def main():
    begin, cpu = time.monotonic(), time.process_time()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(signum, frame):
        raise TimeoutError('Registered CPU-stage wall budget exhausted;no automatic extension.')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_total_seconds'])
    run = None
    try:
        checks = smoke()
        run, m, tasks, inputs, splits = register(cfg)
        write(run / 'CPU_smoke.json', checks)
        result = execute(run, m, tasks, inputs, splits)
        for path, h in m['input_hashes'].items():
            assert sha(path) == h
        elapsed, peak = time.monotonic() - begin, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        assert elapsed < cfg['budget']['CPU_total_seconds'] and peak < cfg['budget']['host_memory_GiB'] * 2 ** 30
        result['resources'] = dict(CPU_stage_wall_seconds=elapsed, CPU_process_seconds=time.process_time() - cpu,
            peak_host_RSS_bytes=peak, GPU_seconds=0, new_fits=0, new_model_forwards=0)
        write(run / 'summary.json', result)
        m.update(status='completed_audited', summary_sha256=sha(run / 'summary.json'), audit_sha256=sha(run / 'audit.json'), resources=result['resources'])
        write(run / 'metadata.json', m)
        print(json.dumps(dict(run=str(run.relative_to(ROOT)), status=result['status'], aggregate=result['aggregate_counts'],
                              audit=result['audit'], resources=result['resources']), ensure_ascii=False), flush=True)
    except BaseException as exc:
        if run is not None:
            write(run / 'failure.json', dict(error=repr(exc), elapsed_seconds=time.monotonic() - begin, automatic_restart=False))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
