"""Curate independently replayed results and explicitly post-hoc diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interval(values):
    x = np.asarray(values, dtype=float)
    return {'n': len(x), 'mean': float(x.mean()), 'ci95_half_width': float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('run'); p.add_argument('--smoke-run', required=True); args = p.parse_args()
    root = Path(__file__).resolve().parents[1]; run = Path(args.run); smoke = Path(args.smoke_run)
    meta = json.loads((run / 'metadata.json').read_text()); audit = json.loads((run / 'audit_report.json').read_text())
    assert meta['status'] == 'completed' and not meta['smoke_only'] and audit['status'] == 'passed' and audit['episodes'] == 80
    sm = json.loads((smoke / 'metadata.json').read_text()); sa = json.loads((smoke / 'audit_report.json').read_text())
    assert sm['smoke_only'] and sm['status'] == 'completed' and sa['status'] == 'passed' and sm['config'] == meta['config']
    for name, digest in meta['results_sha256'].items(): assert sha(run / name) == digest
    summary = json.loads((run / 'summary.json').read_text()); records = json.loads((run / 'per_episode.json').read_text())
    posthoc = {'status': 'reporting_only_no_rule_or_weight_updates', 'interpretation': 'Query NLL gain is statistical utility in this finite sample, not semantic truth or causal evidence.', 'banks': {}}
    for bank in meta['config']['banks']:
        pairs = [p['banks'][bank] for row in records for p in row['pairs']]
        gains = np.asarray([p['query_gain_vs_null'][1:] for p in pairs]); audgain = np.asarray([p['audit_gain_vs_null'][1:] for p in pairs])
        eligible = audgain > 1e-12; bad = gains < -1e-12; useful = gains > 1e-12
        stats = {'candidate_cases': int(gains.size), 'eligible_cases': int(eligible.sum()),
                 'eligible_query_nll_harm_fraction': float(bad[eligible].mean()),
                 'ineligible_query_nll_benefit_fraction': float(useful[~eligible].mean()),
                 'all_query_nll_benefit_fraction': float(useful.mean()),
                 'family_query_nll_gain': {}}
        for family in meta['config']['families']:
            values = [p['query_gain_vs_null'][i + 1] for p in pairs for i, rule in enumerate(p['rules']) if rule['family'] == family]
            stats['family_query_nll_gain'][family] = float(np.mean(values)) if values else None
        for variant in meta['config']['variants']:
            per_episode = []; harmful = []
            for record in records:
                losses = []; mass = []
                for entry in record['pairs']:
                    a, b = entry['classes']; state = entry['banks'][bank]
                    labels = np.repeat(np.arange(5), 15); mask = (labels == a) | (labels == b)
                    prob = np.array(state['query_probability_a'][variant])[mask]; truth = labels[mask] == a
                    losses.append(float(-np.mean(np.where(truth, np.log(prob), np.log1p(-prob)))))
                    gain = np.asarray(state['query_gain_vs_null']); weights = np.asarray(state['weights'][variant])
                    mass.append(float(weights[gain < -1e-12].sum()))
                per_episode.append(np.mean(losses)); harmful.append(np.mean(mass))
            stats[variant + '_pair_query_nll'] = interval(per_episode)
            stats[variant + '_query_harmful_candidate_mass'] = interval(harmful)
        posthoc['banks'][bank] = stats
    (run / 'posthoc_diagnostics.json').write_text(json.dumps(posthoc, indent=2) + '\n')
    result = {'date': '2026-10-12', 'status': 'completed_independently_replayed', 'run': str(run.relative_to(root)) if run.is_absolute() else str(run),
              'scope': 'Frozen official CLIP miniImageNet 5-way5-shot mechanism pilot; not joint CoOp+LoRA or four-target evidence.',
              'config': meta['config'], 'summary': summary, 'posthoc_diagnostics': posthoc,
              'corrected_harmed_totals': {name: {field: int(sum(row['metrics'][name][field] for row in records))
                                  for field in ('corrected_vs_generation', 'harmed_vs_generation', 'corrected_vs_cosine5', 'harmed_vs_cosine5')}
                                        for name in summary['methods']},
              'provenance': {'git_base': meta['git_commit'], 'exact_source_hashes': meta['code_sha256'],
                             'manifest_sha256': meta['episode_manifest_sha256'], 'source_calibration_sha256': meta['source_calibration_sha256'],
                             'clip_weights_sha256': meta['clip_weights_sha256'], 'data': meta['data'],
                             'source_train_cache_sha256': meta['source_train_cache_sha256'], 'validation_cache_sha256': meta['validation_cache_sha256'],
                             'token_cache_sha256': meta['token_cache_sha256'], 'baseline_temperature': meta['baseline_temperature'],
                             'preparation_seconds': json.loads((Path(meta['token_run']) / 'metadata.json').read_text())['elapsed_seconds'],
                             'evaluation_seconds': meta['elapsed_seconds'], 'independent_replay': audit,
                             'smoke_run': str(smoke), 'smoke_independent_audit_sha256': sha(smoke / 'audit_report.json'),
                             'environment': {k: meta[k] for k in ('python', 'torch', 'numpy', 'cuda_build', 'device', 'cpu_threads')},
                             'raw_run_hash': sha(run / 'metadata.json'), 'postprocessor_sha256': sha(__file__)},
              'limitations': ['Reused development pool and one episode seed, conditional descriptive intervals.',
                              'Computational operator validation does not certify semantic or clinical content detection.',
                              'Query-label diagnostics are hindsight and never change inference.',
                              'Three generation images versus five-image baseline entails an audit sample cost.',
                              'Correction magnitudes and observation dictionary are fixed; no result-driven sweep.']}
    target = root / 'experiments/results/content_rule_audit_pilot_20261012.json'
    target.write_text(json.dumps(result, indent=2) + '\n')
    (run / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'result': str(target), 'primary_totals': result['corrected_harmed_totals'][summary['primary']], 'posthoc_structured': posthoc['banks']['structured']}), flush=True)


if __name__ == '__main__':
    main()
