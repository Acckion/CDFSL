"""Curate already audited analysis and rotation, without modifying predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def read_run(path):
    path = Path(path)
    metadata = json.loads((path / 'metadata.json').read_text())
    audit = json.loads((path / 'audit_report.json').read_text())
    assert metadata['status'] == 'completed' and audit['status'] == 'passed'
    assert audit['episodes'] == metadata['completed_episodes']
    for name, value in metadata['results_sha256'].items():
        assert sha(path / name) == value
    return path, metadata, audit, json.loads((path / 'summary.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis'); parser.add_argument('rotation'); parser.add_argument('--smoke', required=True)
    args = parser.parse_args()
    ap, am, aa, analysis = read_run(args.analysis)
    rp, rm, ra, rotation = read_run(args.rotation)
    sp, sm, sa, _ = read_run(args.smoke)
    assert am['stage'] == 'analysis' and rm['stage'] == sm['stage'] == 'rotation'
    assert not am['smoke_only'] and not rm['smoke_only'] and sm['smoke_only']
    assert am['config_sha256'] == rm['config_sha256'] == sm['config_sha256']
    assert am['episode_manifest_sha256'] == rm['episode_manifest_sha256'] == rm['reference_manifest_sha256']
    assert Path(rm['analysis_run']).resolve() == ap.resolve()
    assert am['completed_episodes'] == rm['completed_episodes'] == 80
    records = json.loads((rp / 'per_episode.json').read_text())
    y = np.repeat(np.arange(5), 15); primary = rm['config']['primary']
    transitions = {}
    for key in rotation['paired']:
        corrected, harmed = 0, 0
        for record in records:
            chosen = np.array(record['predictions'][primary]) == y
            reference = np.array(record['predictions'][key]) == y
            corrected += int((chosen & ~reference).sum()); harmed += int((~chosen & reference).sum())
        assert abs(100 * (corrected - harmed) / 6000 - rotation['paired'][key]['mean']) < 1e-10
        transitions[key] = {'corrected': corrected, 'harmed': harmed}
    reporting_only = {'primary_corrected_harmed_vs_controls': transitions,
                      'note': 'Uses saved query predictions for reporting only; no inference updates.'}
    result = {'date': '2026-10-12', 'status': 'completed_independently_replayed',
              'scope': 'Frozen CLIP miniImageNet mechanism diagnostic, not joint CoOp+LoRA or four-target validation.',
              'config': rm['config'], 'analysis': analysis, 'rotation': rotation, 'reporting_only': reporting_only,
              'provenance': {'analysis_run': str(ap), 'rotation_run': str(rp), 'smoke_run': str(sp),
                             'git_base': rm['git_commit'], 'executed_sources': rm['code_sha256'],
                             'protocol_sha256': sha(rp / 'protocol.md'), 'config_sha256': rm['config_sha256'],
                             'source_measurements_sha256': rm['reference_measurements_sha256'],
                             'source_calibration_sha256': rm['reference_source_calibration_sha256'],
                             'manifest_sha256': rm['episode_manifest_sha256'], 'clip_weights_sha256': rm['clip_weights_sha256'],
                             'baseline_temperature': rm['baseline_temperature'], 'data': rm['data'], 'environment': rm['environment'],
                             'analysis_seconds': am['elapsed_seconds'], 'rotation_seconds': rm['elapsed_seconds'],
                             'analysis_audit': aa, 'rotation_audit': ra, 'smoke_audit': sa,
                             'analysis_output_hashes': am['results_sha256'], 'rotation_output_hashes': rm['results_sha256'],
                             'commands': [am['command'], sm['command'], rm['command']], 'postprocessor_sha256': sha(__file__)},
              'limitations': ['One reused image pool/episode seed; descriptive correlated-episode intervals.',
                              'Three-support stability analysis is not independent replication or semantic correctness.',
                              'Moving fixed3+2 to rotating4+1 changes generation and audit counts as well as aggregation.',
                              'Two held-out images per pair/fold and overlapping folds provide limited audit evidence.',
                              'No query-label tuning, stability gate, semantic observer training, or source temperature refit.']}
    output = ROOT / 'experiments/results/rotating_rule_audit_pilot_20261012.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (rp / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'curated': str(output), 'sha256': sha(output), 'primary_accuracy': rotation['methods'][rm['config']['primary']]['accuracy']}))


if __name__ == '__main__':
    main()
