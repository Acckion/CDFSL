"""Pre-target registered cross-stage accounting; no fitting or model forward."""
import argparse
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer


ARMS = ['baseline', 'labels', 'teacher', 'within_class_shuffle']
STAGES = ['frozen_ridge', 'initial_text', 'joint_ridge', 'joint_text']
BITS = list(product([0, 1], repeat=4))


def pattern_name(bits):
    return '_'.join(k+str(v) for k, v in zip(['S', 'I', 'V', 'J'], bits))


def summarize_patterns(patterns):
    marginal = {stage: sum(patterns[pattern_name(bits)]
                           for bits in BITS if bits[i])
                for i, stage in enumerate(STAGES)}
    pairs = {}
    for name, i, j in [('source_visual_to_joint_visual', 0, 2),
                       ('source_visual_to_joint_text', 0, 3),
                       ('joint_visual_to_joint_text', 2, 3)]:
        pairs[name] = {str(a)+str(b): sum(
            patterns[pattern_name(bits)] for bits in BITS
            if bits[i] == a and bits[j] == b)
            for a, b in product([0, 1], repeat=2)}
    return dict(patterns=patterns, correct=marginal, pair_transitions=pairs)


def aggregate(rows):
    result = {}
    for cohort in rows[0]['cohorts']:
        count = sum(r['cohorts'][cohort]['count'] for r in rows)
        arms = {}
        for arm in ARMS:
            patterns = {pattern_name(bits): sum(
                r['cohorts'][cohort]['arms'][arm]['patterns'][pattern_name(bits)]
                for r in rows) for bits in BITS}
            assert sum(patterns.values()) == count
            arms[arm] = summarize_patterns(patterns)
        result[cohort] = dict(count=count, arms=arms)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['register', 'analyze'])
    p.add_argument('--run', required=True)
    args = p.parse_args()
    run = ROOT / args.run
    cfg = read(run/'registration.json')['config']
    parent = ROOT/cfg['parent_run']
    old = read(parent/'registration.json')['config']
    target = ROOT/old['target_run']
    tasks = read(run/'tasks.json')
    regpath = run/'transition_accounting_registration.json'
    timer(120)
    if args.stage == 'register':
        assert not regpath.exists()
        state = read(run/'state.json')
        assert state['target_fits_completed'] == 0
        assert not (run/'target_records.json').exists()
        assert not (run/'analysis.json').exists()
        files = [Path(__file__), run/'registration.json', run/'tasks.json',
                 run/'teacher_origin_registration.json',
                 parent/'teacher_origin.json']
        files += [target/'scores'/f"{t['task_id']}.npz" for t in tasks]
        write(regpath, dict(
            status='registered_before_any_new_target_fit',
            UTC=datetime.now(timezone.utc).isoformat(),
            input_hashes={str(f): sha(f) for f in files},
            observed_state=state,
            arms=ARMS, stages=STAGES,
            cohorts='All8 archived baseline joint-text/frozen-visual/Qwen-correctness cells;'
                    'fixed original full5shot teacher,all80 exposed development tasks.',
            patterns='All16 correctness patterns of source-merged frozen visual ridge(S),'
                     'initial text(I),postadaptation visual ridge(V),final text(J),'
                     'for every arm and cohort. All domains reported.',
            interpretation='S1/V0 is loss under the tested common visual-ridge family;'
                'S1/J0 additionally changes readout and cannot alone be called forgetting.'
                'S1/V1/J0 identifies a tested final-text cost;S1/V0/J0 is failure of both '
                'tested final readouts,not proof of information destruction. B0/F0/T1 '
                'source-visual gains need matched label/shuffle comparisons before '
                'being attributed to teacher-specific acquisition.',
            labels='Diagnostic conditioning only;no query-label training,gate or selection.',
            primary_contrasts_changed=False,
            analysis_kind='Exhaustive descriptive accounting,no selected cohort or new CI.',
            new_GPU_seconds=0, new_neural_fits=0, CPU_seconds_cap=120,
            independent_confirmation=False, new_method_claim=False, goal_complete=False))
        print('All-arm cross-stage accounting registered before target fits.')
        return
    start = time.monotonic()
    reg = read(regpath)
    for f, h in reg['input_hashes'].items():
        assert sha(f) == h, f
    assert read(run/'audit.json')['status'].startswith('passed_')
    assert read(run/'canonical_recovery_audit.json')['status'].startswith('passed_')
    origin = read(run/'teacher_origin.json')
    origin_rows = {r['task_id']: r for r in origin['rows']}
    analysis = read(run/'analysis.json')
    with np.load(run/'analysis_predictions.npz') as z:
        predictions = {k: z[k].copy() for k in z.files}
    rows = []
    truth = np.repeat(np.arange(5), 15)
    for task in tasks:
        tid = task['task_id']
        with np.load(target/'scores'/f'{tid}.npz') as z:
            teacher_correct = z['V_ridge'].argmax(1) == truth
        base_joint = predictions[tid+'__baseline_joint_text'] == truth
        base_frozen = predictions[tid+'__baseline_frozen_ridge'] == truth
        arrays = {arm: [predictions[tid+'__'+arm+'_'+stage] == truth
                        for stage in STAGES] for arm in ARMS}
        cohorts = {}
        for cohort_bits in product([0, 1], repeat=3):
            cohort = '_'.join(k+str(v) for k, v in
                              zip(['B', 'F', 'T'], cohort_bits))
            mask = ((base_joint == cohort_bits[0]) &
                    (base_frozen == cohort_bits[1]) &
                    (teacher_correct == cohort_bits[2]))
            selected = np.flatnonzero(mask).tolist()
            assert len(selected) == origin_rows[tid]['cells'][cohort]['count']
            arms = {}
            for arm in ARMS:
                patterns = {pattern_name(bits): 0 for bits in BITS}
                for i in selected:
                    bits = tuple(int(v[i]) for v in arrays[arm])
                    patterns[pattern_name(bits)] += 1
                assert sum(patterns.values()) == len(selected)
                arms[arm] = summarize_patterns(patterns)
                for k, stage in enumerate(STAGES):
                    assert arms[arm]['correct'][stage] == int((mask & arrays[arm][k]).sum())
                    assert arms[arm]['correct'][stage] == origin_rows[tid]['cells'][cohort]['correct'][arm+'_'+stage]
                for name, i, j in [('source_visual_to_joint_visual', 0, 2),
                                   ('source_visual_to_joint_text', 0, 3),
                                   ('joint_visual_to_joint_text', 2, 3)]:
                    for a, b in product([0, 1], repeat=2):
                        assert arms[arm]['pair_transitions'][name][str(a)+str(b)] == int(
                            (mask & (arrays[arm][i] == a) & (arrays[arm][j] == b)).sum())
            cohorts[cohort] = dict(count=len(selected), arms=arms)
        assert sum(c['count'] for c in cohorts.values()) == 75
        rows.append(dict(task_id=tid, dataset=task['dataset'], cohorts=cohorts))
    total = aggregate(rows)
    by_dataset = {d: aggregate([r for r in rows if r['dataset'] == d])
                  for d in cfg['datasets']}
    for arm in ARMS:
        for stage in STAGES:
            n = sum(c['arms'][arm]['correct'][stage] for c in total.values())
            assert n == analysis['target_counts'][arm+'_'+stage]
    result = dict(status='completed_scalar_patterns_and_vectorized_cells_reconciled',
        total=total, by_dataset=by_dataset, rows=rows,
        bit_order=dict(S=STAGES[0], I=STAGES[1], V=STAGES[2], J=STAGES[3]),
        registration_sha256=sha(regpath), main_audit_sha256=sha(run/'audit.json'),
        canonical_audit_sha256=sha(run/'canonical_recovery_audit.json'),
        teacher_origin_sha256=sha(run/'teacher_origin.json'), script_sha256=sha(__file__),
        CPU_seconds=time.monotonic()-start, new_GPU_seconds=0, new_neural_fits=0,
        primary_contrasts_changed=False, independent_confirmation=False,
        new_method_claim=False, goal_complete=False)
    write(run/'transition_accounting.json', result)
    write(ROOT/'experiments/results/source_task_direction_transitions_20261023.json',
          {k: v for k, v in result.items() if k != 'rows'})
    print({'status': result['status'], 'B0_F0_T1': total['B0_F0_T1'],
           'CPU_seconds': result['CPU_seconds']})


if __name__ == '__main__':
    main()
