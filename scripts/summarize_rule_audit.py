"""Curate only audited results; retain raw rules and predictions in ignored runs."""
import argparse
import json
from pathlib import Path
import compare_adaptation as base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    metadata = json.loads((run / 'metadata.json').read_text())
    audit = json.loads((run / 'audit_report.json').read_text())
    assert metadata['status'] == 'completed' and not metadata['smoke_only']
    assert metadata['completed_episodes'] == 80 and audit['status'] == 'passed' and audit['episodes'] == 80
    assert base.sha256(run / 'summary.json') == metadata['results_sha256']['summary.json']
    prep = Path(metadata['validation_cache_run'])
    preparation = json.loads((prep / 'metadata.json').read_text())
    summary = json.loads((run / 'summary.json').read_text())
    curated = {'study': metadata['config']['study'], 'date': '2026-10-10', 'status': 'completed_and_independently_audited',
               'run': str(run.relative_to(base.ROOT)), 'preparation_run': str(prep.relative_to(base.ROOT)),
               'config': 'experiments/configs/pairwise_rule_audit_pilot.json', 'config_snapshot_sha256': metadata['source_snapshot_sha256']['pairwise_rule_audit_pilot.json'],
               'git_commit': metadata['git_commit'], 'exact_sources_archived': True, 'dirty_diff_and_status_archived': True,
               'target_data_used': False, 'trainable_parameters': 0,
               'protocol': 'miniImageNet16 validation classes;80 fixed5-way5-shot15-query episodes;3+2 generation/audit;frozen CLIP training-class PCA32;8 decision stumps per pair;one seed1420',
               'hashes': {'source_train_cache': metadata['source_train_cache_sha256'], 'validation_cache': metadata['validation_cache_sha256'],
                          'clip_weights': metadata['clip_weights_sha256'], 'source_audit': metadata['source_audit_sha256'],
                          'episode_manifest': metadata['episode_manifest_sha256'], 'summary': metadata['results_sha256']['summary.json']},
               'runtime': {'feature_extraction_seconds': preparation['elapsed_seconds'], 'gpu_peak_allocated_bytes': preparation['peak_gpu_memory_bytes'],
                           'gpu': preparation['gpu'], 'gpu_index': preparation['cuda_visible_devices'],
                           'evaluation_seconds': metadata['elapsed_seconds'], 'audit_seconds': audit['elapsed_seconds'], 'cpu_threads': 2},
               'summary': summary,
               'audit': {'status': audit['status'], 'auditor_sha256': audit['auditor_sha256'],
                         'five_way_replay_numerical_tie_count': len(audit['numerical_tie_disagreements']),
                         'binary_replay_numerical_tie_count': len(audit['binary_numerical_tie_disagreements']),
                         'original_predictions_preserved': True,
                         'canonical_tie_sensitivity': audit['canonical_tie_sensitivity_diagnostic_only']},
               'limitations': ['continuous-coordinate rule audit, not semantic or causal identification',
                               'query labels used only after weights fixed, including hindsight bad-rule diagnostics',
                               'fresh validation images but classes previously used for method development',
                               'repeated images across80 episodes; one seed; exploratory intervals',
                               'not a joint CoOp+LoRA or target-domain result; imported CoOp/LoRA/SDR baseline unchanged',
                               'full visual feature cosine has a richer input than individual PCA-coordinate stumps',
                               'CLIP pretraining image overlap not audited']}
    output = base.ROOT / 'experiments/results/pairwise_rule_audit_pilot_20261010.json'
    output.write_text(json.dumps(curated, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
