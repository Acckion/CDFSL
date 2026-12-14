"""Curate the single completed self-teacher control without another fit."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(path, value):
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('60s CPU curation cap')))
    signal.alarm(60)
    started = time.monotonic()
    run = ROOT / args.run
    analysis = read(run / 'analysis.json')
    process = read(run / 'process.json')
    assert process['exit_code'] == process['CPU_analysis_exit_code'] == 0
    assert process['wall_seconds'] <= process['GPU_process_seconds_cap'] == 900
    assert process['peak_child_RSS_bytes'] <= 6 * 1024**3
    assert process['peak_observed_GPU_MiB'] <= 2.75 * 1024
    assert not any(Path('/proc', str(process[k])).exists() for k in ['supervisor_pid', 'child_pid'])
    assert analysis['independent_primal_solutions'] == 224
    assert analysis['old_count_MSE_replays'] == 2240
    assert analysis['both_primary_intervals_scalar_replayed']
    record = read(run / 'source_ce_kd_self_record.json')
    assert record['steps'] == 512 and record['successful_optimizer_steps_range'] == [512, 512]
    assert record['frozen_parameters_exact'] and record['merged_feature_bitexact']
    for name, expected in record['output_hashes'].items():
        assert sha(run / name) == expected, name
    sources = [run / name for name in ['registration.json', 'analysis.json', 'process.json',
               'source_scores.npz', 'gpu_smoke.json', 'baseline_CE_smoke_replay.json',
               'teacher_confound_descriptives.json', 'source_ce_kd_self_record.json']]
    sources.append(Path(__file__).resolve())
    pins = {str(path): sha(path) for path in sources}
    create(run / 'curation_registration.json', {
        'UTC': datetime.now(timezone.utc).isoformat(),
        'scope': 'All 11 banks, both source splits, all eight registered B/L/T cells. Fixed accuracy and event accounting; no additional inferential test or selection.',
        'input_hashes': pins, 'CPU_cap_seconds': 60, 'new_GPU_seconds': 0, 'new_fits': 0})
    table = []
    for split, summary in analysis['summary'].items():
        assert len(summary['correct']) == 11
        assert sum(cell['n'] for cell in summary['cells'].values()) == summary['query_allocations']
        for method, count in summary['correct'].items():
            assert sum(cell['correct'][method] for cell in summary['cells'].values()) == count
            low, high = summary['descriptive_accuracy95CI_percent'][method]
            table.append(dict(dataset='miniImageNet', split=split,
                head='frozen_source_visual_ridge', method=method, correct=count,
                query_allocations=summary['query_allocations'],
                accuracy_percent=summary['accuracy_percent'][method],
                descriptive_CI95_low=low, descriptive_CI95_high=high,
                source_validation_exposed=True))
        for pair in summary['pairs'].values():
            assert pair['wins'] - pair['losses'] == (pair['rescued_native_errors_difference']
                                                    - pair['damaged_native_successes_difference'])
    target = ROOT / 'experiments/results/source_native_self_teacher_accuracy_20261024.tsv'
    assert not target.exists()
    with target.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(table)
    assert len(table) == 22
    for path, expected in pins.items():
        assert sha(Path(path)) == expected, path
    output = dict(status='completed_single_source_self_teacher_control',
        UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
        source_summary=analysis['summary'],
        teacher_confound_descriptives=read(run / 'teacher_confound_descriptives.json'),
        resources={k: process[k] for k in ['wall_seconds', 'GPU_process_seconds_cap',
                   'peak_child_RSS_bytes', 'peak_observed_GPU_MiB', 'GPU_memory_monitor_failures']},
        output_hashes=record['output_hashes'], all_22_accuracy_rows_checked=True,
        input_hashes=pins, table=str(target.relative_to(ROOT)), table_sha256=sha(target),
        limits=['Reused source development tasks, one training seed; descriptive task intervals do not measure training-seed uncertainty.',
                'Changing teacher also changes accuracy, entropy and probability geometry; this is not a unique causal decomposition.',
                'No new target fits or four-domain improvement. Same unit score normalization and finite 512-step recipe.',
                'A self-teacher benefit can occur without external model information; it does not imply that all Qwen information is redundant.',
                'An interval spanning zero is inconclusive, not evidence of equivalence or a reason to reject all KD.'],
        CPU_seconds=time.monotonic()-started, new_GPU_seconds_for_curation=0,
        new_target_fits=0, new_method_claim=False, major_progress_claim=False, goal_complete=False)
    create(run / 'curation.json', output)
    create(ROOT / 'experiments/results/source_native_self_teacher_interpretation_20261024.json', output)
    print(json.dumps(dict(status=output['status'], validation=analysis['summary']['validation']), ensure_ascii=False))


if __name__ == '__main__':
    main()
