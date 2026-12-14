"""Descriptive paired summaries; never treats patches as independent episodes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def summarize(directory):
    metadata = json.loads((directory / 'metadata.json').read_text())
    result = {'run': str(directory.resolve()), 'smoke_only': metadata['smoke_only'],
              'summary_implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'metadata_sha256': hashlib.sha256((directory / 'metadata.json').read_bytes()).hexdigest(),
              'protocol': {key: metadata[key] for key in ('settings', 'seed', 'episode_ids', 'query_selection',
                   'layer_one_based', 'projection', 'intervention', 'group_fraction', 'weights_sha256',
                   'git_commit', 'implementation_sha256', 'baseline_harness_sha256', 'status') if key in metadata},
              'limitations': 'One episode per condition, five diagnostic query images; descriptive means only, no confidence intervals or significance claims.',
              'conditions': []}
    for path in sorted(directory.glob('*shot.json')):
        record = json.loads(path.read_text())
        item = {'dataset': record['dataset'], 'shot': record['shot'], 'episode_id': record['episode_id'],
                'manifest_sha256': record['manifest_sha256'], 'index_sha256': record['index_sha256'],
                'raw_record_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'peak_gpu_memory_bytes': record.get('peak_gpu_memory_bytes'),
                'steps': record['training']['steps'], 'elapsed_seconds': record['elapsed_seconds'], 'measurements': []}
        for stage in ('initial', 'adapted'):
            for strength in (0.5, 1.0):
                rows = [row for row in record[stage] if row['strength'] == strength]
                paired = [row for row in rows if row['rho_semantic_effect'] is not None and row['rho_contrast_effect'] is not None]
                effects = [value for row in rows for value in row['margin_drop']]
                item['measurements'].append({'stage': stage, 'strength': strength, 'images': len(rows),
                    'correct_images_before': sum(row['correct_before'] for row in rows),
                    'valid_correlation_pairs': len(paired),
                    'mean_rho_semantic_effect': mean(row['rho_semantic_effect'] for row in paired) if paired else None,
                    'mean_rho_contrast_effect': mean(row['rho_contrast_effect'] for row in paired) if paired else None,
                    'mean_paired_rho_difference': mean(row['rho_contrast_effect'] - row['rho_semantic_effect'] for row in paired) if paired else None,
                    'contrast_rho_higher_images': sum(row['rho_contrast_effect'] > row['rho_semantic_effect'] for row in paired),
                    'zero_single_patch_effect_fraction': sum(value == 0 for value in effects) / len(effects),
                    'unique_single_patch_effect_counts_by_image': [len(set(row['margin_drop'])) for row in rows],
                    'mean_group_margin_drop': {name: mean(row['group_margin_drop'][name] for row in rows)
                                               for name in ('semantic_top', 'contrast_top', 'random')}})
        result['conditions'].append(item)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = summarize(args.directory)
    content = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    print(content)
