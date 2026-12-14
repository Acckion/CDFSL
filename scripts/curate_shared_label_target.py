"""Export the completed, fixed common-label control; no new fits or selection."""
import argparse
import csv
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
METHODS = ['baseline', 'labels', 'teacher', 'within_class_shuffle',
           'shared_label_teacher', 'shared_label_shuffle']
HEADS = ['initial_text', 'frozen_ridge', 'joint_ridge', 'joint_text']
DOMAINS = ['CropDiseases', 'EuroSAT RGB', 'ISIC 2018 Task 3', 'ChestX']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU cap')))
    signal.setitimer(signal.ITIMER_REAL, 60)
    started = time.monotonic()
    run = (ROOT / args.run).resolve()
    finalizer = read(run / 'checkpoint_finalizer_process.json')
    analysis = read(run / 'target_analysis.json')
    process = read(run / 'target_process.json')
    assert finalizer['status'] == 'completed_fixed_target_analysis_and_audit'
    assert finalizer['analysis_sha256'] == sha(run / 'target_analysis.json')
    assert process['status'] == 'completed' and process['exit_code'] == 0
    assert analysis['new_target_fits'] == 160
    assert analysis['all_legacy_target_counts_reconciled']
    assert analysis['three_primary_intervals_scalar_replayed']
    assert analysis['independent_primal_solutions'] == 960
    paths = [Path(__file__), run / 'target_analysis.json', run / 'target_predictions.npz',
             run / 'target_process.json', run / 'target_registration.json',
             run / 'checkpoint_finalizer_process.json', run / 'source_analysis.json']
    pins = {str(p): sha(p) for p in paths}
    write(run / 'target_curation_registration.json', dict(
        UTC=datetime.now(timezone.utc).isoformat(),
        status='registered_after_fixed_aggregate_analysis_before_event_level_exports',
        scope='All six methods,four heads,four datasets;four registered final-text comparators;'
              'native-correct/error accounting and exact frozen/adaptation/readout identity. '
              'Descriptive exports of exposed outcomes;no new inferential test or method choice.',
        input_hashes=pins, command=[sys.executable, *sys.argv], CPU_seconds_cap=60,
        new_GPU_seconds=0, new_fits=0, new_method_claim=False))
    truth = np.repeat(np.arange(5), 15)
    rows = analysis['target_rows']
    assert len(rows) == 80 and all(sum(r['dataset'] == d for r in rows) == 20 for d in DOMAINS)
    predictions = {}
    with np.load(run / 'target_predictions.npz') as bank:
        for row in rows:
            for method in METHODS:
                for head in HEADS:
                    key = method + '_' + head
                    pred = bank[row['task_id'] + '__' + key].copy()
                    assert pred.shape == (75,)
                    assert int((pred == truth).sum()) == row['counts'][key]
                    predictions[row['task_id'], key] = pred
    table = []
    by_domain = {}
    for domain in DOMAINS:
        rr = [r for r in rows if r['dataset'] == domain]
        counts = {m + '_' + h: sum(r['counts'][m + '_' + h] for r in rr)
                  for m in METHODS for h in HEADS}
        by_domain[domain] = counts
        for method in METHODS:
            for head in HEADS:
                value = counts[method + '_' + head]
                table.append(dict(dataset=domain, method=method, head=head,
                                  correct=value, nquery=1500, accuracy_percent=100 * value / 1500))
    assert len(table) == 96
    for key, count in analysis['target_counts'].items():
        assert sum(v[key] for v in by_domain.values()) == count
    comparisons = {}
    for reference in ['baseline', 'labels', 'shared_label_shuffle', 'teacher']:
        domain_counts = {}
        for domain in DOMAINS:
            state = dict(n=0, wins=0, losses=0, fewer_native_errors_corrected=0,
                         fewer_native_successes_broken=0)
            for row in rows:
                if row['dataset'] != domain:
                    continue
                tid = row['task_id']
                left = predictions[tid, 'shared_label_teacher_joint_text'] == truth
                right = predictions[tid, reference + '_joint_text'] == truth
                native = predictions[tid, 'baseline_joint_text'] == truth
                state['n'] += 75
                state['wins'] += int((left & ~right).sum())
                state['losses'] += int((~left & right).sum())
                state['fewer_native_errors_corrected'] += int((right & ~native).sum() - (left & ~native).sum())
                state['fewer_native_successes_broken'] += int((~right & native).sum() - (~left & native).sum())
            domain_counts[domain] = state
        total = {k: sum(v[k] for v in domain_counts.values()) for k in state}
        net = total['wins'] - total['losses']
        assert net == (analysis['target_counts']['shared_label_teacher_joint_text'] -
                       analysis['target_counts'][reference + '_joint_text'])
        assert net == total['fewer_native_successes_broken'] - total['fewer_native_errors_corrected']
        comparisons[reference] = dict(pooled=total, by_dataset=domain_counts, net_correct=net)
    stage_identities = {}
    for reference in ['baseline', 'labels', 'shared_label_shuffle', 'teacher']:
        counts = analysis['target_counts']
        def value(method, head):
            return counts[method + '_' + head]
        left = 'shared_label_teacher'
        frozen_gap = value(left, 'frozen_ridge') - value(reference, 'frozen_ridge')
        adaptation_gap = ((value(left, 'joint_ridge') - value(left, 'frozen_ridge')) -
                          (value(reference, 'joint_ridge') - value(reference, 'frozen_ridge')))
        readout_gap = ((value(left, 'joint_text') - value(left, 'joint_ridge')) -
                       (value(reference, 'joint_text') - value(reference, 'joint_ridge')))
        final_gap = value(left, 'joint_text') - value(reference, 'joint_text')
        assert frozen_gap + adaptation_gap + readout_gap == final_gap
        stage_identities[reference] = dict(frozen_gap=frozen_gap,
            adaptation_net_gain_difference=adaptation_gap, readout_gap_difference=readout_gap,
            final_text_gap=final_gap, causal_decomposition=False)
    output = ROOT / 'experiments/results/source_shared_label_accuracy_20261024.tsv'
    assert not output.exists()
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(table)
    for p, digest in pins.items():
        assert sha(Path(p)) == digest, p
    result = dict(status='completed_all96rows_and_registered_event_accounting_reconciled',
        UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
        table=str(output.relative_to(ROOT)), table_sha256=sha(output), table_rows=96,
        by_dataset_counts=by_domain, final_text_comparisons=comparisons,
        endpoint_identities=stage_identities, primary=analysis['target_primary'],
        primary_contrasts_changed=False, CPU_seconds=time.monotonic() - started,
        new_GPU_seconds=0, new_fits=0, input_hashes=pins,
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        python=sys.version, numpy=np.__version__,
        scope='Core80development tasks;6000repeated query allocations,not independent images or patients. '
              'Correctness accounting identifies decision differences,not causal feature destruction '
              'or exclusive acquisition of teacher information.',
        independent_confirmation=False, new_method_claim=False, goal_complete=False)
    shutil.copy2(__file__, run / 'source_code/curate_shared_label_target.py')
    write(run / 'target_curation.json', result)
    write(ROOT / 'experiments/results/source_shared_label_target_decisions_20261024.json', result)
    print(json.dumps(dict(status=result['status'], comparisons=comparisons,
                         endpoint_identities=stage_identities), ensure_ascii=False))


if __name__ == '__main__':
    main()
