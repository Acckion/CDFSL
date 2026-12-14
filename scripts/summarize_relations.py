"""Curate the fixed relation pilot, retaining every method and condition."""
import argparse
import json
from pathlib import Path
import statistics
import math


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run/'summary.json').read_text())
    metadata = json.loads((args.run/'metadata.json').read_text())
    summary['provenance'] = {k: metadata[k] for k in [
        'git_commit', 'git_status', 'command', 'weights_sha256',
        'torch', 'cuda_build', 'gpu', 'cuda_visible_devices', 'elapsed_seconds', 'failures']}
    summary['completed_episodes'] = len(metadata['completed'])
    for condition in summary['conditions']:
        records = [json.loads((args.run/r['file']).read_text())
                   for r in metadata['completed']
                   if r['dataset'] == condition['dataset'] and r['shot'] == condition['shot']]
        stage = condition['stage']
        for other in ['B1_attribute', 'B2_covariance', 'B4_shuffled', 'B5_random_graph']:
            left, right = 'fused_B3_organization', 'fused_'+other
            values = [r[stage]['evaluation'][left]['accuracy_pct'] -
                      r[stage]['evaluation'][right]['accuracy_pct'] for r in records]
            condition['paired_differences_pp'][left+'_minus_'+right] = {
                'n': len(values), 'mean': statistics.mean(values),
                'ci95_normal_halfwidth': 1.96*statistics.pstdev(values)/math.sqrt(len(values)) if len(values)>1 else None}
    summary['peak_gpu_allocated_gib'] = max((r['peak_gpu_memory_bytes'] or 0) for r in metadata['completed']) / 1024**3
    summary['macro_descriptive'] = {}
    for stage in ['initial', 'adapted']:
        rows = [r for r in summary['conditions'] if r['stage'] == stage]
        if not rows:
            continue
        def avg(name):
            return statistics.mean(r['methods'][name]['accuracy']['mean'] for r in rows)
        summary['macro_descriptive'][stage] = {
            'conditions': len(rows),
            'accuracy_pct': {name: avg(name) for name in rows[0]['methods']},
            'corrected': {name: sum(r['methods'][name]['corrected'] for r in rows) for name in rows[0]['methods']},
            'harmed': {name: sum(r['methods'][name]['harmed'] for r in rows) for name in rows[0]['methods']}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({'status': summary['status'], 'episodes': summary['completed_episodes'],
                      'macro': summary['macro_descriptive']}, indent=2))


if __name__ == '__main__':
    main()
