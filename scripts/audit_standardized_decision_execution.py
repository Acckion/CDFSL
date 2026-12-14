"""Recount finite trajectories with independent scalar normalized-KL arithmetic."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from run_atha_specificity import state_hash
from run_kd_readout_replication import ROOT, read, write, sha, timer
from student_evidence_response import npdata
import decision_reference_intervention as legacy


def scalar_loss(logits, target, normalized):
    z = [float(x) for x in logits]
    if normalized:
        mean = sum(z) / len(z)
        centered = [v - mean for v in z]
        sigma = math.sqrt(sum(v * v for v in centered) / len(z))
        assert sigma > 0
        z = [v / sigma for v in centered]
    peak = max(z)
    logden = math.log(sum(math.exp(v - peak) for v in z))
    return sum(float(q) * (math.log(float(q)) - v + peak + logden) for q, v in zip(target, z))


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic()
    m = read(run / 'metadata.json')
    cfg = m['config']
    timer(cfg['budget']['CPU_analysis_seconds'])
    assert m['status'] == 'full_completed' and not m['formal_outcomes_opened']
    legacy.verify(run, m)
    assert all(m['stages'][s]['status'] == 'completed' for s in ['smoke', 'replay', 'full'])
    assert sum(v['elapsed_seconds'] for v in m['stages'].values()) <= cfg['budget']['GPU_total_seconds_including_all_attempts']
    parent = ROOT / cfg['raw_parent']
    old = {(r['task_id'], r['condition']): r for r in map(json.loads, (parent / 'full_conditions.jsonl').read_text().splitlines())}
    splits = read(run / 'splits.json')
    inputs = {r['task_id']: r for r in read(run / 'inputs.json')}
    targets = npdata(run / 'targets.npz')
    states = steps = normalized_samples = raw_samples = 0
    maxaux = maxsoft = 0.
    for stage, expected_rows in [('smoke', 4), ('replay', 2), ('full', 8)]:
        records = [json.loads(x) for x in (run / (stage + '_conditions.jsonl')).read_text().splitlines()]
        assert len(records) == expected_rows == m['stages'][stage]['completed_fits']
        for row in records:
            tid, condition = row['task_id'], row['condition']
            for key in ['output', 'adapters', 'trajectory']:
                assert sha(run / row[key]) == row[key + '_sha256']
            ck = torch.load(run / row['adapters'], map_location='cpu', weights_only=True)
            names = list(ck['trained'])
            assert len(names) == len(ck['initial']) == 145
            assert state_hash(ck['trained'], names) == row['trained_adapters_sha256']
            assert state_hash(ck['initial'], names) == row['initial_adapters_sha256'] == inputs[tid]['controls']['anchor_only']['initial_hash']
            if stage == 'replay':
                ref = inputs[tid]['controls']['anchor_only']
                historical = torch.load(ref['checkpoint'], map_location='cpu', weights_only=True)
                assert all(torch.equal(ck['trained'][name], historical['trained'][name]) for name in names)
                assert row['trained_adapters_sha256'] == ref['trained_hash'] and row['replay_exact']
                got, before = npdata(run / row['output']), npdata(ref['path'])
                for key in ['original', 'changed']:
                    np.testing.assert_array_equal(got[key], before[key])
                del historical
            del ck
            trace = read(run / row['trajectory'])
            previous = read(parent / old[tid, 'teacher_reference']['trajectory'])['trajectory']
            expected_steps = cfg['budget']['smoke_steps'] if stage == 'smoke' else cfg['training']['steps']
            assert row['steps'] == expected_steps == len(trace['trajectory'])
            assert trace['response_weight'] == 0 and trace['anchor_weight'] == 1
            assert len(trace['actual_lora_optimizer_steps']) == 144 and all(v == expected_steps for v in trace['actual_lora_optimizer_steps'].values())
            assert trace['CoOp_update_steps'] == expected_steps and trace['labeled_rows'] == list(range(25))
            assert trace['evaluation_rows'] == splits[tid]['E'] and trace['anchor_allowed_rows'] == splits[tid]['U40']
            assert not row['heldout_E_used_for_adaptation'] and not row['query_labels_passed_to_model'] and row['frozen_parameters_exact']
            dispatch = trace['standardized_loss_dispatch']
            assert dispatch['stage'] == stage and dispatch['normalized'] == (stage != 'replay')
            assert dispatch['calls'] == 3 * expected_steps and dispatch['original_training_code_object_unchanged'] and dispatch['global_torch_functional_unmodified']
            for j, line in enumerate(trace['trajectory']):
                assert line['step'] == j and line['view'] == previous[j]['view']
                assert line['support_permutation'] == previous[j]['support_permutation']
                assert line['auxiliary_indices'] == previous[j]['auxiliary_indices'] == splits[tid]['schedules']['U40'][j]
                assert line['auxiliary_RNG_unchanged'] and not set(line['auxiliary_indices']) & set(splits[tid]['E'])
                z = np.array(line['training_logits'], float)
                q = targets[tid + '__point_q'].astype(np.float32)[line['support_permutation']]
                lp = z - z.max(1, keepdims=True)
                lp -= np.log(np.exp(lp).sum(1, keepdims=True))
                soft = -float((q * lp).sum(1).mean())
                maxsoft = max(maxsoft, abs(soft - line['softCE']))
                assert abs(soft - line['softCE']) < 2e-6
                assert abs(.5 * line['hardCE'] + .5 * line['softCE'] - line['point_loss']) < 5e-7 * max(1, abs(line['point_loss']))
                ids = line['auxiliary_indices'][10:]
                target = targets[row['target_key']][ids].astype(np.float32)
                vals = [scalar_loss(z[0], q, stage != 'replay') for z, q in zip(line['auxiliary_logits'][10:], target)]
                error = abs(sum(vals) / 15 - line['anchor_loss'])
                maxaux = max(maxaux, error)
                assert error < 2e-5, (tid, stage, j, error)
                if stage == 'replay':
                    raw_samples += 15
                else:
                    normalized_samples += 15
                steps += 1
            if stage == 'smoke':
                technical = read(run / 'smoke_outputs' / (tid + '_' + condition + '_technical.json'))
                assert technical['status'] == 'passed' and technical['automatic_vs_manual_output_chain_relative_error'] < .01
            states += 1
    cached_states = 0
    for tid, item in inputs.items():
        for alias in ['anchor_only', 'raw_rank']:
            ref = item['controls'][alias]
            assert sha(ref['checkpoint']) == ref['checkpoint_sha256'] and sha(ref['path']) == ref['sha256']
            ck = torch.load(ref['checkpoint'], map_location='cpu', weights_only=True)
            names = list(ck['trained'])
            assert len(names) == 145
            assert state_hash(ck['trained'], names) == ref['trained_hash']
            assert state_hash(ck['initial'], names) == ref['initial_hash']
            del ck
            cached_states += 1
    assert (states, cached_states, steps, normalized_samples, raw_samples) == (14, 8, 1008, 12120, 3000)
    result = dict(status='passed', UTC=datetime.now(timezone.utc).isoformat(), CPU_seconds=time.monotonic() - start, GPU_seconds=0,
        new_tensor_states=states, cached_raw_tensor_states=cached_states, trajectory_steps=steps,
        independent_scalar_normalized_auxiliary_samples=normalized_samples, independent_scalar_raw_replay_samples=raw_samples,
        max_auxiliary_loss_error=maxaux, max_point_softCE_error=maxsoft, full100step_replay_tensors_and300view_outputs_bitexact=True,
        source_support_auxiliary_schedules_verified=True,
        all145_parameter_states_and144_LoRA_step_counts_verified=True, E_excluded_from_adaptation=True,
        source_sha256=sha(Path(__file__)), command=[sys.executable, *sys.argv])
    write(run / 'independent_execution_audit.json', result)
    m.update(status='execution_audited_before_accuracy', independent_execution_audit_sha256=sha(run / 'independent_execution_audit.json'))
    write(run / 'metadata.json', m)
    timer(0)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
