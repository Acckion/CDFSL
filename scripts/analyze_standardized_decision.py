"""Fixed 2x2 classification and shared-teacher direction analysis; no fitting."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

import decision_reference_intervention as legacy
from decision_equivalence_kl import project
from run_kd_readout_replication import ROOT, read, write, sha, timer
from student_evidence_response import npdata, softmax
from teacher_head_transport import counts, unit_log


ARMS = ['raw_teacher', 'raw_native_rank', 'standardized_teacher', 'standardized_native_rank', 'native']
FIDELITY_FIELDS = ['own_standardized_KL', 'shared_teacher_standardized_KL', 'shared_teacher_direction_cosine',
                   'shared_teacher_raw_KL', 'shared_teacher_ray_KL', 'shared_teacher_removable_scale_KL']


def zscore(x):
    c = np.asarray(x, float) - np.asarray(x, float).mean(1, keepdims=True)
    sigma = np.sqrt(np.mean(c * c, axis=1, keepdims=True))
    assert (sigma > 0).all()
    return c / sigma


def rank_on_native(value, native):
    result = np.zeros_like(value)
    order = np.argsort(-native, axis=1, kind='stable')
    np.put_along_axis(result, order, np.sort(value, axis=1)[:, ::-1], axis=1)
    return result


def kl(q, p):
    return np.sum(q * (np.log(q) - np.log(p)), axis=1)


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()
    m = read(run / 'metadata.json')
    cfg = m['config']
    timer(cfg['budget']['CPU_analysis_seconds'])
    assert m['status'] == 'execution_audited_before_accuracy'
    assert read(run / 'independent_execution_audit.json')['status'] == 'passed'
    legacy.verify(run, m)
    tasks, splits = read(run / 'tasks.json'), read(run / 'splits.json')
    source = npdata(ROOT / cfg['raw_parent'] / 'scores.npz')
    records = {(r['task_id'], r['condition']): r for r in map(json.loads, (run / 'full_conditions.jsonl').read_text().splitlines())}
    inputs = {r['task_id']: r for r in read(run / 'inputs.json')}
    targets = npdata(run / 'targets.npz')
    bank, predictions, profiles, reference = {}, {}, {}, {}
    profile_count = 0
    for task in tasks:
        tid = task['task_id']
        for name in ['native', 'teacher']:
            bank[tid + '__' + name] = source[tid + '__' + name]
        for alias, oldname in [('raw_teacher', 'teacher_reference'), ('raw_native_rank', 'native_rank_teacher_confidence')]:
            bank[tid + '__' + alias] = source[tid + '__' + oldname]
            control = inputs[tid]['controls']['anchor_only' if alias == 'raw_teacher' else 'raw_rank']
            np.testing.assert_array_equal(bank[tid + '__' + alias], softmax(npdata(control['path'])['original']))
        for name in cfg['new_conditions']:
            record = records[tid, name]
            assert sha(run / record['output']) == record['output_sha256']
            bank[tid + '__' + name] = softmax(npdata(run / record['output'])['original'])
        native, teacher = bank[tid + '__native'], bank[tid + '__teacher']
        gn = unit_log(np.log(native))
        normalized_teacher = softmax(zscore(np.log(teacher)))
        normalized_rank = rank_on_native(normalized_teacher, native)
        reference[tid + '__normalized_teacher'] = normalized_teacher
        reference[tid + '__normalized_rank'] = normalized_rank
        for condition, target in zip(cfg['new_conditions'], [normalized_teacher, normalized_rank]):
            np.testing.assert_array_equal(target[splits[tid]['U40']], targets[tid + '__' + condition][splits[tid]['U40']])
        predictions[tid + '__teacher_standalone'] = teacher.argmax(1)
        predictions[tid + '__teacher_fused'] = (gn + unit_log(np.log(teacher))).argmax(1)
        for name in ARMS:
            p = bank[tid + '__' + name]
            direction = unit_log(np.log(p))
            predictions[tid + '__' + name + '__standalone'] = p.argmax(1)
            predictions[tid + '__' + name + '__fused'] = (gn + direction).argmax(1)
            own = normalized_rank if name in ['raw_native_rank', 'standardized_native_rank'] else normalized_teacher
            normalized_p = softmax(zscore(np.log(p)))
            query = np.arange(25, 100)
            ray = [project(teacher[i], p[i]) for i in query]
            columns = [kl(own, normalized_p)[query], kl(normalized_teacher, normalized_p)[query],
                       np.sum(direction * unit_log(np.log(teacher)), axis=1)[query],
                       np.array([r['raw_KL'] for r in ray]), np.array([r['ray_invariant_KL'] for r in ray]),
                       np.array([r['removable_scale_KL'] for r in ray])]
            profiles[tid + '__' + name] = np.stack(columns, axis=1)
            profiles[tid + '__' + name + '__ray_boundary'] = np.array([r['boundary_infimum'] for r in ray])
            profile_count += len(query)
    assert profile_count == 1500
    for name, values in [('scores.npz', bank), ('predictions.npz', predictions), ('fidelity_profiles.npz', profiles), ('reference_targets.npz', reference)]:
        np.savez_compressed(run / name, **values)
    write(run / 'predictions_frozen_before_accuracy.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
          artifacts={p: sha(run / p) for p in ['scores.npz', 'predictions.npz', 'fidelity_profiles.npz', 'reference_targets.npz']},
          fidelity_fields=FIDELITY_FIELDS, E_teacher_access_diagnostic_only=True, classification_rule_unchanged=True))
    m.update(formal_outcomes_opened=True, formal_outcomes_opened_after_prediction_freeze=True)
    write(run / 'metadata.json', m)
    episodes = []
    for task in tasks:
        tid = task['task_id']
        native = predictions[tid + '__native__standalone']
        teacher_fused = predictions[tid + '__teacher_fused']
        teacher_single = predictions[tid + '__teacher_standalone']
        raw = predictions[tid + '__raw_teacher__fused']
        for split in ['U40', 'E']:
            ids = np.array(splits[tid][split])
            truth = np.array([c for c, images in enumerate(task['assignments']['query']) for _ in images])[ids - 25]
            nn, tf = native[ids], teacher_fused[ids]
            helpful = (tf == truth) & (nn != truth)
            harmful = (tf != truth) & (nn == truth)
            missing = helpful & (raw[ids] != truth)
            row = dict(task_id=tid, dataset=task['dataset'], split=split, n=len(ids),
                       native=counts(nn, truth, nn), teacher_standalone=counts(teacher_single[ids], truth, nn),
                       teacher_fused=counts(tf, truth, nn), helpful_teacher_fusion_changes=int(helpful.sum()),
                       harmful_teacher_fusion_changes=int(harmful.sum()), old_missing_teacher_fusion_rescues=int(missing.sum()), states={})
            for name in ARMS:
                standalone = predictions[tid + '__' + name + '__standalone'][ids]
                fused = predictions[tid + '__' + name + '__fused'][ids]
                profile = profiles[tid + '__' + name][ids - 25]
                row['states'][name] = dict(standalone=counts(standalone, truth, nn), fused=counts(fused, truth, nn),
                    teacher_standalone_agreement=int((standalone == teacher_single[ids]).sum()),
                    teacher_fused_agreement=int((fused == tf).sum()), native_standalone_agreement=int((standalone == nn).sum()),
                    native_fused_agreement=int((fused == nn).sum()),
                    beneficial_teacher_fusion_changes_retained=int((helpful & (fused == tf)).sum()),
                    harmful_teacher_fusion_changes_retained=int((harmful & (fused == tf)).sum()),
                    harmful_teacher_fusion_errors_reproduced=int((harmful & (fused != truth)).sum()),
                    recovered_old_missing_rescues=int((missing & (fused == truth)).sum()),
                    fidelity={field: float(profile[:, j].mean()) for j, field in enumerate(FIDELITY_FIELDS)},
                    ray_boundary_count=int(profiles[tid + '__' + name + '__ray_boundary'][ids - 25].sum()))
            episodes.append(row)
    assert sum(r['old_missing_teacher_fusion_rescues'] for r in episodes if r['split'] == 'E') == 6
    aggregates = {}
    count_fields = ['teacher_standalone_agreement', 'teacher_fused_agreement', 'native_standalone_agreement', 'native_fused_agreement',
                    'beneficial_teacher_fusion_changes_retained', 'harmful_teacher_fusion_changes_retained',
                    'harmful_teacher_fusion_errors_reproduced', 'recovered_old_missing_rescues', 'ray_boundary_count']
    for split in ['U40', 'E']:
        rows = [r for r in episodes if r['split'] == split]
        aggregates[split] = {}
        for name in ARMS:
            out = {kind: {key: sum(r['states'][name][kind][key] for r in rows) for key in ['correct', 'n', 'rescues', 'breaks']} for kind in ['standalone', 'fused']}
            out.update({key: sum(r['states'][name][key] for r in rows) for key in count_fields})
            out['fidelity'] = {field: float(np.mean([r['states'][name]['fidelity'][field] for r in rows])) for field in FIDELITY_FIELDS}
            aggregates[split][name] = out
    erows = [r for r in episodes if r['split'] == 'E']
    draws = np.random.default_rng(20261022).integers(0, 4, (8000, 4))
    effects = {}
    for kind in ['standalone', 'fused']:
        value = lambda row, name: 100 * row['states'][name][kind]['correct'] / row['n']
        contrasts = {
            'raw_teacher_minus_raw_rank': [value(r, 'raw_teacher') - value(r, 'raw_native_rank') for r in erows],
            'standardized_teacher_minus_standardized_rank': [value(r, 'standardized_teacher') - value(r, 'standardized_native_rank') for r in erows],
            'standardized_minus_raw_teacher': [value(r, 'standardized_teacher') - value(r, 'raw_teacher') for r in erows],
            'standardized_minus_raw_rank': [value(r, 'standardized_native_rank') - value(r, 'raw_native_rank') for r in erows]}
        contrasts['primary_interaction'] = (np.array(contrasts['standardized_teacher_minus_standardized_rank']) - np.array(contrasts['raw_teacher_minus_raw_rank'])).tolist()
        effects[kind] = {key: dict(mean_pp=float(np.mean(v)), per_dataset_pp={t['dataset']: float(x) for t, x in zip(tasks, v)},
                                  descriptive_four_task_CI95_pp=np.quantile(np.array(v)[draws].mean(1), [.025, .975]).tolist()) for key, v in contrasts.items()}
    gpu_seconds = sum(v['elapsed_seconds'] for v in m['stages'].values())
    result = dict(status='completed_pending_independent_classification_audit', date=cfg['date'], run=str(run.relative_to(ROOT)), config=cfg,
        episodes=episodes, aggregates=aggregates, effects=effects, independent_execution_audit_sha256=sha(run / 'independent_execution_audit.json'),
        resources=dict(GPU_seconds=gpu_seconds, CPU_analysis_seconds=time.monotonic() - started,
                       peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       new_formal_neural_fits=8, new_smoke_fits=4, raw_replay_fits=2, trained_steps=1008,
                       cached_raw_controls=8, ray_profiles=profile_count, new_teacher_forwards=0),
        boundaries=['Four reused development tasks; one per domain; no independent confirmation or domain-level uncertainty.',
                    'U40 is explicitly unlabeled target adaptation; E35 excluded from updates.',
                    'All shared-teacher fidelity metrics use the same actual teacher; own ranked targets have different semantics.',
                    'Known standardized KL changes gradient geometry; no unique radial-gradient causal attribution.',
                    'No head/checkpoint/temperature/weight selection on E.'], confirmation=False, new_method_claim=False, goal_complete=False)
    assert result['resources']['peak_host_RSS_bytes'] < cfg['budget']['host_memory_GiB'] * 2**30
    write(run / 'summary.json', result)
    m.update(status=result['status'], summary_sha256=sha(run / 'summary.json'), scores_sha256=sha(run / 'scores.npz'))
    write(run / 'metadata.json', m)
    timer(0)
    print(json.dumps(dict(run=result['run'], E=aggregates['E'], effects=effects, resources=result['resources'])), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
