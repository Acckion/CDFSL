"""Audit completed source-only comparison diversity repairs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_ci(values):
    return {'mean': statistics.mean(values),
            'ci95': 1.96 * statistics.pstdev(values) / math.sqrt(len(values))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    meta = json.loads((run/'metadata.json').read_text())
    assert meta['status'] == 'completed' and not meta['smoke_only'] and not meta['failures']
    assert not meta['target_labels_or_features_used']
    source = Path(meta['source_reference'])
    original = json.loads((source/'source_validation.json').read_text())
    original_diagnostic = json.loads((run/'original_diagnostic.json').read_text())
    for split, expected in meta['source_cache_sha256'].items():
        assert digest(source/(split+'_features.pt')) == expected
    records = []
    for variant in ['residual', 'competitive', 'diverse']:
        directory = run/variant
        receipt = json.loads((directory/'metadata.json').read_text())
        assert receipt['status'] == 'completed' and receipt['completed_steps'] == 600
        assert not receipt['smoke_only'] and not receipt['failures']
        assert digest(directory/'head_final.pt') == receipt['checkpoint_sha256']
        episodes = json.loads((directory/'validation.json').read_text())
        training = json.loads((directory/'training.json').read_text())
        diagnostic = json.loads((directory/'diagnostic.json').read_text())
        assert len(episodes) == len(original) == 40 and len(training) == 600
        for new, old in zip(episodes, original):
            for key in ['episode_id', 'classes', 'support_cache_ids', 'query_cache_ids', 'global_accuracy']:
                assert new[key] == old[key]
            assert not set(new['support_cache_ids']) & set(new['query_cache_ids'])
        assert len(diagnostic['cases_raw']) == diagnostic['cases'] == 400
        for key, value in diagnostic['means'].items():
            assert abs(statistics.mean(r[key] for r in diagnostic['cases_raw'])-value) < 1e-10
        accuracy = mean_ci([e['head_accuracy'] for e in episodes])
        assert abs(accuracy['mean']-receipt['source_validation_head_mean']) < 1e-9
        records.append({'variant': variant, 'source_accuracy_percent': accuracy,
                        'paired_delta_pp': mean_ci([e['head_accuracy']-o['head_accuracy'] for e,o in zip(episodes, original)]),
                        'diagnostic_means': diagnostic['means'],
                        'checkpoint_sha256': receipt['checkpoint_sha256'],
                        'per_episode_accuracy': [e['head_accuracy'] for e in episodes]})
    gate = records[-1]['source_accuracy_percent']['mean'] >= statistics.mean(e['head_accuracy'] for e in original) and records[-1]['diagnostic_means']['attention_map_cosine'] <= .8
    assert gate == meta['source_gate_passed']
    result = {'status': 'audited', 'run': str(run), 'source_run': str(source),
              'original': {'source_accuracy_percent': mean_ci([e['head_accuracy'] for e in original]),
                           'diagnostic_means': original_diagnostic['means']},
              'variants': records, 'primary': 'diverse, predeclared', 'source_gate_passed': gate,
              'target_data_used': False, 'settings': meta['settings'],
              'git_commit': meta['git_commit'], 'elapsed_seconds': meta['elapsed_seconds'],
              'peak_gpu_memory_bytes': meta['peak_gpu_memory_bytes'],
              'ci_definition': '1.96 * population episode std / sqrt(40); reused small validation image pool, exploratory only',
              'audit': 'source cache and checkpoint hashes; identical validation assignments, disjoint support/query; 600 finite training updates; diagnostic means recomputed',
              'postprocessor_sha256': digest(Path(__file__))}
    assert all(math.isfinite(t['loss']) for v in records for t in json.loads((run/v['variant']/'training.json').read_text()))
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
