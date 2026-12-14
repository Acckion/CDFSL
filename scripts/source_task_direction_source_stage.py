"""Evaluate the originally registered source endpoints while target fits continue."""
import argparse
from datetime import datetime, timezone
import sys
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer
from source_task_direction_kd import check, task_numpy
from audit_source_task_direction_kd import primal
from run_observer_readout_match import unit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--reconcile', action='store_true')
    args = p.parse_args()
    run = ROOT/args.run
    reg = check(run, full=True)
    cfg = reg['config']
    timer(120)
    start = time.monotonic()
    if args.reconcile:
        assert read(run/'audit.json')['status'].startswith('passed_')
        assert read(run/'canonical_recovery_audit.json')['status'].startswith('passed_')
        a = read(run/'analysis.json')
        s = read(run/'source_stage_analysis.json')
        assert a['source'] == s['source']
        assert a['source_rows'] == s['source_rows']
        receipt = dict(status='passed_exact_reconciliation_with_final_registered_analysis',
            source_stage_sha256=sha(run/'source_stage_analysis.json'),
            final_analysis_sha256=sha(run/'analysis.json'),
            CPU_seconds=time.monotonic()-start, new_GPU_seconds=0)
        write(run/'source_stage_reconciliation.json', receipt)
        path = ROOT/'experiments/results/source_task_direction_source_stage_20261023.json'
        cur = read(path)
        cur['final_reconciliation'] = receipt
        write(path, cur)
        print(receipt)
        return
    assert not (run/'source_stage_analysis.json').exists()
    state = read(run/'state.json')
    assert state['source_conditions_completed'] == cfg['source']['conditions']
    features = {}
    parent = ROOT/cfg['parent_run']
    old = read(parent/'registration.json')['config']
    with np.load(ROOT/old['source_run']/'source_features.npz') as z:
        features['baseline'] = {sp: z[sp+'_X'].copy() for sp in ['train', 'validation']}
    with np.load(ROOT/cfg['source_teacher_run']/'source_qwen_features.npz') as z:
        features['Qwen'] = {sp: z[sp+'_V'].copy() for sp in ['train', 'validation']}
    for c in cfg['source']['conditions']:
        r = read(run/f'source_{c}_record.json')
        assert r['steps'] == 512 and r['merged_feature_bitexact']
        assert r['deployment_base_parameters_bitexact']
        for f, h in r['output_hashes'].items():
            assert sha(run/f) == h, f
        with np.load(run/f'source_{c}_features.npz') as z:
            features[c] = {sp: z[sp].copy() for sp in ['train', 'validation']}
    rows = []
    maximum = 0.
    truth = np.repeat(np.arange(5), 5)
    for task in read(ROOT/cfg['source_teacher_run']/'tasks.json'):
        ids = task['assignments']['rows']
        sp = task['split']
        scores = {k: task_numpy(v[sp][ids]) for k, v in features.items()}
        for k, v in features.items():
            other = primal(v[sp][ids])
            maximum = max(maximum, float(np.max(abs(scores[k]-other))))
            np.testing.assert_allclose(scores[k], other, atol=1e-9, rtol=0)
            np.testing.assert_array_equal(scores[k].argmax(1), other.argmax(1))
        pred = {k: v.argmax(1) for k, v in scores.items()}
        bc = pred['baseline'] == truth
        tc = pred['Qwen'] == truth
        with np.load(ROOT/cfg['source_teacher_run']/'outputs'/f"{task['task_id']}.npz") as z:
            np.testing.assert_allclose(scores['baseline'], z['CLIP_scores'][25:], atol=1e-9, rtol=0)
            np.testing.assert_allclose(scores['Qwen'], z['Qwen_scores'][25:], atol=1e-9, rtol=0)
        rows.append(dict(task_id=task['task_id'], split=sp, nquery=25,
            counts={k: int((v == truth).sum()) for k, v in pred.items()},
            direction_MSE={k: float(np.square(unit(v)-unit(scores['Qwen'])).mean())
                           for k, v in scores.items()},
            corrects_baseline={k: int((~bc & (v == truth)).sum()) for k, v in pred.items()},
            breaks_baseline={k: int((bc & (v != truth)).sum()) for k, v in pred.items()},
            teacher_exclusive_count=int((~bc & tc).sum()),
            teacher_exclusive_correct={k: int((~bc & tc & (v == truth)).sum())
                                       for k, v in pred.items()}))
    source = {}
    for sp in ['train', 'validation']:
        rr = [r for r in rows if r['split'] == sp]
        source[sp] = dict(tasks=len(rr), nquery=sum(r['nquery'] for r in rr),
            correct={k: sum(r['counts'][k] for r in rr) for k in features},
            mean_direction_MSE={k: float(np.mean([r['direction_MSE'][k] for r in rr]))
                                for k in features},
            corrects_baseline={k: sum(r['corrects_baseline'][k] for r in rr) for k in features},
            breaks_baseline={k: sum(r['breaks_baseline'][k] for r in rr) for k in features},
            teacher_exclusive_count=sum(r['teacher_exclusive_count'] for r in rr),
            teacher_exclusive_correct={k: sum(r['teacher_exclusive_correct'][k] for r in rr)
                                       for k in features})
    result = dict(status='completed_registered_source_stage_only_target_pending',
        source=source, source_rows=rows,
        original_registration_sha256=sha(run/'registration.json'),
        predeclared_analysis_script_sha256=reg['source_hashes'][str(ROOT/'scripts/analyze_source_task_direction_kd.py')],
        script_sha256=sha(__file__), command=[sys.executable, *sys.argv],
        independently_replayed_primal_solutions=len(rows)*len(features),
        primal_dual_max_score_error=maximum,
        target_fits_completed_at_start=state['target_fits_completed'],
        new_target_outputs_opened=False, primary_contrasts_changed=False,
        source_checkpoint_or_hyperparameter_selection=False,
        CPU_seconds=time.monotonic()-start, new_GPU_seconds=0, new_neural_fits=0,
        stage_scope='Same originally registered source endpoints on all224fixed tasks. '
            'Source validation classes are disjoint from source-training classes,but '
            'these validation tasks have prior development exposure. No target result '
            'or overall method conclusion;full final-analysis reconciliation required.',
        UTC=datetime.now(timezone.utc).isoformat(),
        independent_confirmation=False, new_method_claim=False, goal_complete=False)
    write(run/'source_stage_analysis.json', result)
    write(ROOT/'experiments/results/source_task_direction_source_stage_20261023.json',
          {k: v for k, v in result.items() if k != 'source_rows'})
    print({k: v for k, v in result.items() if k not in ['source_rows', 'stage_scope']})


if __name__ == '__main__':
    main()
