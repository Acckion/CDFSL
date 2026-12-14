"""Independent integer accounting and bootstrap audit of completed source arms."""
import argparse
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p): return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True); args = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''; begin = time.monotonic()
    run = (ROOT / args.run).resolve(); reg = read(run / 'registration.json'); cfg = reg['config']
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('registered CPU audit cap')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_seconds'])
    for paths in [reg['source_hashes'], reg['input_hashes']]:
        for path, expected in paths.items(): assert sha(Path(path)) == expected, path
    for path, h in reg['manifest_hashes'].items(): assert sha(run / path) == h
    analysis = read(run / 'analysis.json'); process = read(run / 'process.json')
    assert process['status'] == 'completed' and process['CPU_analysis_exit_code'] == 0
    assert process['GPU_process_seconds'] <= cfg['budget']['GPU_total_seconds'] == 2700
    assert process['peak_observed_GPU_MiB'] <= 2.75 * 1024
    assert read(run / 'gpu_smoke.json')['status'] == 'passed'
    assert all(r['two_update_losses_gradients_deltas_bitexact'] for r in read(run / 'gpu_smoke.json')['original_source_replays'])
    conditions = cfg['source']['conditions']; parent, ev = ROOT / cfg['parent_run'], ROOT / cfg['evaluation_run']
    for condition in conditions:
        rec = read(run / f'source_{condition}_record.json')
        assert rec['steps'] == 512 and rec['successful_optimizer_steps_range'] == [512, 512]
        assert len(rec['trainable_names']) == 72 and rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
        assert rec['teacher_reference_per_class'] == 27 and rec['teacher_reference_ridge'] == 5.4
        assert rec['source_query_class_labels_used_for_control_permutation'] == condition.endswith('_shuffle')
        assert not rec['source_query_class_labels_used_for_target_repair'] and not rec['target_query_labels_used']
        assert sha(run / rec['original_fitter_record']) == rec['original_fitter_record_sha256']
        for path, h in rec['output_hashes'].items(): assert sha(run / path) == h
    for item in read(run / 'features_frozen_before_correctness.json')['banks']:
        assert sha(run / item['path']) == item['sha256'] and item['first10_source_features_bitexact']
    assert sha(run / 'scores.npz') == read(run / 'scores_frozen_before_correctness_join.json')['sha256']
    old = read(parent / 'analysis.json'); names = list(old['summary']['uniform']['focal']['correct']) + conditions
    tasks = read(ev / 'tasks.json'); truth = np.arange(5).repeat(224)
    counts = np.zeros((2, 16, 224, 20), dtype=np.int16); new_focal = {m: [] for m in ['uniform', 'similar']}
    scalar_rows = 0; expected_rows = {(r['task_id'], r['mode']): r for r in analysis['rows']}
    with np.load(parent / 'per_unique_query_image_counts.npz') as z: counts[:, :, :, :17] = z['correct']
    with np.load(run / 'scores.npz') as z:
        assert len(z.files) == 1152
        for task in tasks:
            mi = ['uniform', 'similar'].index(task['mode']); f = task['focal_local']; sl = slice(224*f, 224*(f+1))
            expected = expected_rows[task['task_id'], task['mode']]
            rows = []
            for j, condition in enumerate(conditions):
                score = z[task['task_id'] + '__' + task['mode'] + '__' + condition]
                good = np.array([max(range(5), key=lambda c: float(v[c])) == int(y) for v, y in zip(score, truth)])
                scalar_rows += len(good)
                assert int(good.sum()) == expected['full']['correct'][condition]
                assert int(good[sl].sum()) == expected['focal']['correct'][condition]
                counts[mi, task['focal_class'], :, 17+j] += good[sl]
                rows.append(good[sl])
            new_focal[task['mode']].append(np.array(rows))
    assert scalar_rows == 1290240
    with np.load(run / 'per_unique_query_image_counts.npz') as z:
        np.testing.assert_array_equal(counts, z['correct']); membership = z['cell_membership'].copy(); cells = z['cell_correct'].copy()
    assert np.all(counts >= 0) and np.all(counts <= 12)
    with np.load(ev / 'image_bootstrap_draws.npz') as z: draws = z['draws'].copy()
    sample = np.zeros((2, 4000, 20), dtype=np.float64)
    for c in range(16):
        frequency = np.zeros((4000, 224), dtype=np.int32)
        np.add.at(frequency, (np.arange(4000)[:, None], draws[c]), 1)
        for mode_i in range(2): sample[mode_i] += frequency @ counts[mode_i, c] * (100 / 43008)
    Q, S, C = conditions; R = 'raw_ce_kd_real'; primaries = [(Q, R), (Q, S), (Q, C)]
    intervals = 0
    for mi, mode in enumerate(['uniform', 'similar']):
        pooled = analysis['summary'][mode]['focal']
        assert pooled['n'] == 43008
        for j, name in enumerate(names):
            assert int(counts[mi, :, :, j].sum()) == pooled['correct'][name]
            assert abs(100 * counts[mi, :, :, j].sum() / 43008 - pooled['accuracy_percent'][name]) < 1e-11
        for pair, expected in analysis['summary'][mode]['comparisons'].items():
            left, right = pair.split('__minus__'); i, j = names.index(left), names.index(right)
            delta = sample[mi, :, i] - sample[mi, :, j]
            np.testing.assert_allclose(np.quantile(delta, [.025, .975]), expected['conditional_image_CI95'], atol=1e-10, rtol=0)
            intervals += 1
        if mi == 0:
            for left, right in primaries:
                i, j = names.index(left), names.index(right); expected = analysis['primary_uniform_focal'][left + '__minus__' + right]
                delta = sample[mi, :, i] - sample[mi, :, j]
                np.testing.assert_allclose(np.quantile(delta, [1/120, 119/120]), expected['conditional_image_CI98_333333'], atol=1e-10, rtol=0)
                intervals += 1
    with np.load(run / 'seen_comparison_scores.npz') as z:
        y = np.arange(5).repeat(5)
        for name in names:
            assert int((z[name].argmax(2) == y).sum()) == analysis['source_correct_counts'][name]
    core_names = ['baseline', 'raw_ce_labels', 'Qwen', R]
    core_good = {mode: [] for mode in ['uniform', 'similar']}
    with np.load(parent / 'scores.npz') as raw, np.load(ev / 'scores.npz') as original:
        for task in tasks:
            f = task['focal_local']; sl = slice(224*f, 224*(f+1)); vals = []
            for name in core_names:
                bank = original if name in ['baseline', 'Qwen'] else raw
                vals.append(bank[task['task_id']+'__'+task['mode']+'__'+name][sl].argmax(1) == f)
            core_good[task['mode']].append(np.array(vals))
    for mode in ['uniform', 'similar']:
        base, labels, teacher, oldR = np.concatenate(core_good[mode], axis=1)
        new = np.concatenate(new_focal[mode], axis=1)
        cohort = ~base & ~labels & teacher; useful = cohort & oldR
        ret = analysis['teacher_exclusive_retention'][mode]
        assert ret['cohort_n'] == int(cohort.sum()) and ret['original_R_correct'] == int(useful.sum())
        for j, name in enumerate(conditions):
            expected = ret['new_students'][name]
            assert expected == dict(correct=int((cohort & new[j]).sum()), retained_original=int((useful & new[j]).sum()),
                lost_original=int((useful & ~new[j]).sum()), new_in_cohort=int((cohort & ~useful & new[j]).sum()))
        if mode == 'uniform':
            assert cohort.sum() == 262 and useful.sum() == 74
            with np.load(ROOT/cfg['diagnostic_run']/'scores.npz') as z: rich = z['validation'][1].argmax(2)
            y = np.concatenate([np.full(224, t['focal_local']) for t in tasks if t['mode'] == mode])
            for pi, policy in enumerate(['rich_fixed_sum', 'rich_fixed_mean'], 1):
                groups = dict(old_teacher_wrong_rich_correct=~teacher & (rich[pi] == y),
                    old_teacher_wrong_rich_wrong=~teacher & (rich[pi] != y), teacher_correct=teacher)
                for label, mask in groups.items():
                    expected = analysis['fixed_teacher_error_partitions'][policy][label]
                    assert expected['n'] == int(mask.sum())
                    for j, name in enumerate(conditions): assert expected['correct'][name] == int((mask & new[j]).sum())
                    for (left, right), a, b in zip(primaries, [new[0]]*3, [oldR, new[1], new[2]]):
                        assert expected['transitions'][left+'__minus__'+right] == dict(wins=int((mask & a & ~b).sum()), losses=int((mask & ~a & b).sum()))
    assert analysis['independent_primal_solutions'] == 2688 and analysis['legacy_event_replays'] == 39168
    table = ROOT / 'experiments/results/source_teacher_context_accuracy_20261025.tsv'
    with table.open('x', newline='') as f:
        writer = csv.writer(f, delimiter='\t'); writer.writerow(['mode', 'scope', 'method', 'correct', 'n', 'accuracy_percent'])
        for mode in ['uniform', 'similar']:
            for scope in ['focal', 'full']:
                row = analysis['summary'][mode][scope]
                for name in names: writer.writerow([mode, scope, name, row['correct'][name], row['n'], row['accuracy_percent'][name]])
    out = dict(status='independently_curated', UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
        primary_uniform_focal=analysis['primary_uniform_focal'], all_completed_three_source_fits_and_hashes_passed=True,
        scalar_new_query_classifications=scalar_rows, original17bank_image_counts_replayed=True,
        independent_frequency_bootstrap_intervals=intervals, draws_per_interval=4000,
        independent_primal_solutions=2688, CPU_seconds=time.monotonic()-begin,
        peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_seconds=0, new_neural_fits=0, new_target_fits=0,
        analysis_sha256=sha(run/'analysis.json'), curator_sha256=sha(Path(__file__).resolve()),
        table=str(table.relative_to(ROOT)), table_sha256=sha(table), goal_complete=False)
    assert out['CPU_seconds'] < cfg['budget']['CPU_audit_seconds']
    with (run/'curation.json').open('x') as f: json.dump(out,f,ensure_ascii=False,indent=2); f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0); print(json.dumps(out),flush=True)


if __name__ == '__main__': main()
