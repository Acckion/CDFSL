"""Post-hoc accounting of existing TIR controls; no model fitting or selection."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/runs/20261018T052831_406772Z_atha_specificity'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    previous = read(SOURCE/'metadata.json')
    assert read(SOURCE/'stage_A_audit.json')['status'] == 'passed'
    assert previous['decision']['stage_B_status'] == 'skipped_gate_failed'
    cfg = previous['config']
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_atha_control_accounting')
    run.mkdir(exist_ok=False)
    rows = [json.loads(l) for l in (SOURCE/'A_conditions.jsonl').read_text().splitlines()]
    rows = [r for r in rows if r['condition'] == 'full']
    plan = {'status':'post_hoc_descriptive_only', 'source':str(SOURCE),
            'script_sha256':sha(Path(__file__)), 'source_conditions_sha256':sha(SOURCE/'A_conditions.jsonl'),
            'random_seeds':cfg['random_seeds'], 'CPU_seconds_limit':60, 'CPU_threads':2,
            'GPU_seconds':0, 'new_fits':0, 'query_label_tuning':False,
            'measurements':['individual random accuracy averaged over every seed, versus accuracy of mean scores',
                            'paired episode intervals for high minus average individual random accuracy',
                            'prediction agreement among all random controls; no best-seed selection'],
            'decision':'Original conjunctive gate and Stage B stop are unchanged.'}
    (run/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    all_scores = []; fingerprints = {}
    for row in rows:
        p = SOURCE/row['output']
        assert sha(p) == row['output_sha256']
        fingerprints[str(p)] = row['output_sha256']
        with np.load(p) as raw:
            s = {k:raw[k] for k in raw.files}
        np.testing.assert_array_equal(s['random_mean'], np.mean([s[f'random_{seed}'] for seed in cfg['random_seeds']], axis=0))
        all_scores.append(s)
    assert len(rows) == 8
    labels = np.repeat(np.arange(5),15)
    random_scores = np.stack([[s[f'random_{seed}'][25:] for seed in cfg['random_seeds']] for s in all_scores])
    random_pred = random_scores.argmax(-1)
    individual_acc = (random_pred == labels).mean(-1)*100
    method_acc = {name:np.array([(s[name][25:].argmax(-1) == labels).mean()*100 for s in all_scores])
                  for name in ['full','high_half','low_half','no_amplify','uniform','random_mean']}
    method_acc['mean_individual_random'] = individual_acc.mean(1)
    rng = np.random.default_rng(2090)
    groups = {d:np.array([i for i,r in enumerate(rows) if r['dataset'] == d]) for d in cfg['datasets']}
    draws = {d:rng.choice(ids,(4000,2),replace=True) for d,ids in groups.items()}
    groups['macro'] = np.arange(8);draws['macro'] = np.hstack(list(draws.values()))
    def stats(v):
        return {d:{'mean':float(v[ids].mean()),'paired_bootstrap_95':np.quantile(v[draws[d]].mean(1),[.025,.975]).tolist()}
                for d,ids in groups.items()}
    comparisons = {name:stats(a-b) for name,a,b in [
        ('high_minus_mean_individual_random',method_acc['high_half'],method_acc['mean_individual_random']),
        ('random_ensemble_minus_mean_individual_random',method_acc['random_mean'],method_acc['mean_individual_random']),
        ('high_minus_random_ensemble',method_acc['high_half'],method_acc['random_mean'])]}
    unanimous = (random_pred == random_pred[:,:1]).all(1)
    per_seed = [{'seed':int(seed),'macro_accuracy':float(individual_acc[:,si].mean()),
                 'high_minus_random_pp':float((method_acc['high_half']-individual_acc[:,si]).mean())}
                for si,seed in enumerate(cfg['random_seeds'])]
    per_task = [{'task_id':r['task_id'],'dataset':r['dataset'],
                 'query_accuracy_pct':{k:float(v[i]) for k,v in method_acc.items()},
                 'individual_random_accuracies':individual_acc[i].tolist(),
                 'unanimous_random_query_predictions':int(unanimous[i].sum()),
                 'random_prediction_variation_images':int((~unanimous[i]).sum())} for i,r in enumerate(rows)]
    result = {**plan,'source_score_sha256':fingerprints,'paired_comparisons_pp':comparisons,
              'macro_accuracy_pct':{name:float(x.mean()) for name,x in method_acc.items()},
              'per_seed':per_seed,'per_episode':per_task,'query_assignments':600,
              'random_prediction_variation_images':int((~unanimous).sum()),
              'seedwise_wins_ties_losses_for_high':{'wins':sum(x['high_minus_random_pp'] > 1e-10 for x in per_seed),
                                                  'ties':sum(abs(x['high_minus_random_pp']) <= 1e-10 for x in per_seed),
                                                  'losses':sum(x['high_minus_random_pp'] < -1e-10 for x in per_seed)},
              'CPU_elapsed_seconds':time.monotonic()-started,
              'environment':{k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']}}
    assert result['CPU_elapsed_seconds'] < 60
    (run/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'run':str(run),'macro':result['macro_accuracy_pct'],
                      'comparisons':{k:v['macro'] for k,v in comparisons.items()},
                      'seedwise':result['seedwise_wins_ties_losses_for_high'],
                      'random_prediction_variation_images':result['random_prediction_variation_images'],
                      'CPU_elapsed_seconds':result['CPU_elapsed_seconds']},ensure_ascii=False))


if __name__ == '__main__':
    main()
