"""Replay fixed risk predictions and outcome accounting without fitting a model."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from run_kd_readout_replication import read, sha, write


def main(run):
    begin = time.monotonic()
    summary = read(run / 'summary.json')
    cfg = read(run / 'registration.json')['config']
    parent = read(cfg['target_result'])
    pconf = read(Path(parent['run']) / 'registration.json')['config']
    replacement = read(pconf['parent_result'])
    original = read(Path(replacement['run']) / 'registration.json')['config']['source_run']
    splits = read(Path(original) / 'splits.json')
    with np.load(run / 'predictions.npz', allow_pickle=False) as z:
        bank = {k: z[k] for k in z.files}
    with np.load(run / 'models.npz', allow_pickle=False) as z:
        models = {k: z[k] for k in z.files}
    records = {r['key']: r for r in summary['episodes']}
    max_error = 0.
    proper = {c: {m: [] for m in summary['fit_records']} for c in summary['aggregate']}
    for d in read(run / 'prediction_descriptors.json'):
        key = d['key']; co = d['cohort']; tid = d['task_id']
        a, b, x = [bank[key + '__' + suffix] for suffix in ['A', 'B', 'X']]
        y = np.repeat(np.arange(5), 5) if co == 'source_validation' else np.repeat(
            np.arange(5), 15)[np.asarray(splits[tid]['E']) - 25]
        changed = a != b
        for name in summary['fit_records']:
            par = {k: models[name + '__' + k] for k in ['columns', 'mean', 'std', 'beta0', 'beta1']}
            xx = (x[:, par['columns']] - par['mean']) / par['std']
            xx = np.column_stack([np.ones(len(xx)), xx])
            p = 1 / (1 + np.exp(-xx @ par['beta0']))
            q = 1 / (1 + np.exp(-xx @ par['beta1']))
            qe = q if name == 'direct_risk' else 1 - p * q
            risk = np.column_stack([p, qe]); saved = bank[key + '__' + name + '_risk']
            max_error = max(max_error, float(np.max(np.abs(saved - risk))))
            pred = np.where(changed & (p > qe), b, a)
            assert np.array_equal(pred, bank[key + '__' + name])
            row = records[key]
            assert int((pred == y).sum()) == row['correct'][name]
            rescues = int(((pred == y) & (a != y)).sum())
            breaks = int(((pred != y) & (a == y)).sum())
            assert rescues == row['utility'][name]['rescues']
            assert breaks == row['utility'][name]['breaks']
            truth = np.column_stack([a != y, b != y]).astype(float)[changed]
            pp = risk[changed]
            proper[co][name].extend(np.column_stack([((pp - truth) ** 2).mean(1),
                -(truth * np.log(np.clip(pp, 1e-12, 1)) + (1 - truth) * np.log(
                    np.clip(1 - pp, 1e-12, 1))).mean(1)]).tolist())
    assert max_error < 1e-12
    for co in proper:
        for name, rows in proper[co].items():
            brier, nll = np.mean(rows, axis=0)
            assert abs(brier - summary['proper_scores'][co][name]['mean_Brier']) < 1e-12
            assert abs(nll - summary['proper_scores'][co][name]['mean_NLL']) < 1e-12
    pins = read(run / 'final_input_hashes.json')
    assert pins == {p: sha(p) for p in pins}
    for name, field, target in [('models_frozen_before_validation_and_target_labels.json', 'models_sha256',
                                'models.npz'), ('predictions_frozen_before_truth_join.json', 'predictions_sha256',
                                                'predictions.npz')]:
        assert read(run / name)[field] == sha(run / target)
    write(run / 'runnable_audit.json', dict(status='passed', summary_sha256=sha(run / 'summary.json'),
        audit_source_sha256=sha(Path(__file__)), model_prediction_replay_max_error=max_error,
        descriptors=len(records), proper_scores_and_outcomes_replayed=True, input_hashes_unchanged=True,
        CPU_wall_seconds=time.monotonic() - begin, GPU_seconds=0, new_fits=0))
    print(json.dumps(read(run / 'runnable_audit.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True)
    main(Path(parser.parse_args().run))
