"""Curate the declared comparisons only after independent replay passes."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import compare_adaptation as base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    metadata = json.loads((run / 'metadata.json').read_text())
    audit = json.loads((run / 'audit_report.json').read_text())
    assert metadata['status'] == 'completed' and not metadata['smoke_only']
    assert metadata['completed_episodes'] == audit['episodes'] == 80 and audit['status'] == 'passed'
    assert base.sha256(run / 'summary.json') == metadata['results_sha256']['summary.json']
    summary = json.loads((run / 'summary.json').read_text())
    episodes = json.loads((run / 'per_episode.json').read_text())
    supplementary = {}
    for a, b in [('full_continuous/full_support', 'full_cosine5'),
                 ('pca32_threshold/generation', 'old/generation')]:
        values = np.asarray([r['metrics'][a]['accuracy'] - r['metrics'][b]['accuracy'] for r in episodes])
        supplementary[a + ' minus ' + b] = {'n': len(values), 'mean': float(values.mean()),
                                             'ci95_half_width': float(1.96 * values.std(ddof=1) / math.sqrt(len(values))),
                                             'status': 'reporting-only paired contrast; no selection or refitting'}
    result = {'study': metadata['config']['study'], 'date': '2026-10-10',
              'status': 'completed_and_independently_audited', 'run': str(run.relative_to(base.ROOT)),
              'config': 'experiments/configs/oblique_rule_audit_pilot.json',
              'git_commit': metadata['git_commit'], 'exact_sources_and_dirty_state_archived': True,
              'target_data_used': False, 'trainable_parameters': 0, 'protocol': metadata['config'],
              'runtime': {'evaluation_seconds': metadata['elapsed_seconds'], 'audit_seconds': audit['elapsed_seconds'],
                          'cpu_threads': 2, 'gpu_used': False},
              'hashes': {'clip_weights': metadata['clip_weights_sha256'], 'source_cache': metadata['source_train_cache_sha256'],
                         'validation_cache': metadata['validation_cache_sha256'], 'episode_manifest': metadata['episode_manifest_sha256'],
                         'reference': metadata['reference_hashes'], 'results': metadata['results_sha256'],
                         'source_snapshots': metadata['source_snapshot_sha256']},
              'summary': summary,
              'supplementary_reporting_contrasts': supplementary,
              'reporting_script_sha256': base.sha256(__file__),
              'audit': {'status': 'passed', 'auditor_sha256': audit['auditor_sha256'],
                        'five_way_tie_count': len(audit['five_way_numerical_ties']),
                        'binary_tie_count': len(audit['binary_numerical_ties']),
                        'original_outputs_preserved': audit['original_outputs_preserved'],
                        'canonical_tie_sensitivity_accuracy': audit['canonical_tie_sensitivity_accuracy']},
              'limitations': ['existing covariance-regularized linear directions, not a novel trained semantic-rule method',
                              'no query-label parameter tuning or family selection; full_continuous declared primary',
                              'one reused miniImageNet validation pool/manifest; exploratory conditional intervals',
                              'source covariance/scale adds a declared prior; source transfer can be wrong',
                              'threshold/continuous changes boundary and probability model, not quantization alone',
                              'candidate penalties do not necessarily induce different functional hypotheses',
                              'frozen source diagnostic, not joint CoOp+LoRA or results on the four target datasets']}
    if (run / 'audit_attempts.json').exists():
        result['audit']['earlier_attempts'] = json.loads((run / 'audit_attempts.json').read_text())['attempts']
    output = base.ROOT / 'experiments/results/oblique_rule_audit_pilot_20261010.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(output)


if __name__ == '__main__':
    main()
