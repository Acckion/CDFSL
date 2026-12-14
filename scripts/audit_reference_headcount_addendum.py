"""Fixed cyclic5head controls; retrospective/explanatory, never select a winner."""
import hashlib
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    start = time.monotonic()
    cfgpath = ROOT/'experiments/configs/within5shot_reference_headcount_addendum.json'
    cfg = read(cfgpath)
    def timeout(*_): raise TimeoutError('Registered120second CPU limit')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_seconds_including_internal_audit'])
    run = ROOT/cfg['source_run']; primary = read(run/'results.json')
    assert sha(run/'results.json') == cfg['source_results_sha256']
    assert read(run/'independent_audit.json')['status'] == 'passed'
    assert not (run/'headcount_addendum.json').exists()
    predictions, checks = [], []
    max_weight_error = 0.
    for ep in primary['episodes']:
        assert sha(run/ep['path']) == ep['sha256']
        with np.load(run/ep['path'], allow_pickle=False) as f:
            z = f['cells'].copy(); held = f['held_primary'].copy(); seen = f['seen_matched'].copy()
        z -= z.max(-1, keepdims=True); cp = np.exp(z); cp /= cp.sum(-1, keepdims=True)
        cyclic = np.array([cp[np.arange(5), (np.arange(5)+d)%5].mean(0) for d in range(1,5)])
        np.testing.assert_allclose(cyclic.mean(0), seen, atol=1e-12, rtol=0)
        # Independent flattened weighting reconstructs each ensemble and the primary.
        allarrays = []
        for d in range(5):
            weights = np.zeros((5,5))
            for k in range(5): weights[k,(k+d)%5] = .2
            np.testing.assert_array_equal(weights.sum(0), np.repeat(.2,5))
            np.testing.assert_array_equal(weights.sum(1), np.repeat(.2,5))
            arr = np.einsum('ij,ijqc->qc', weights, cp)
            target = held if d == 0 else cyclic[d-1]
            max_weight_error = max(max_weight_error, float(abs(arr-target).max()))
            np.testing.assert_allclose(arr, target, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(arr.argmax(-1), target.argmax(-1)); allarrays.append(arr)
        with np.load(run/ep['path'], allow_pickle=False) as f:
            np.testing.assert_allclose(f['frozen_held'], f['frozen_seen'], atol=1e-12, rtol=0)
        for i in range(75):
            predictions.append({'task_id':ep['task_id'],'dataset':ep['dataset'],'position':i,
                                'correct':[bool(a[i].argmax() == i//15) for a in allarrays],
                                'seen20_correct':bool(seen[i].argmax() == i//15)})
        checks.append({'task_id':ep['task_id'],'readout_sha256':ep['sha256']})
    def summarize(rows):
        n = len(rows); counts = np.array([r['correct'] for r in rows]).sum(0)
        seen20 = sum(r['seen20_correct'] for r in rows)
        return {'n':n,'held5_correct':int(counts[0]),'cyclic_seen5_correct_counts':counts[1:].tolist(),
                'seen20_correct':seen20,'held_minus_each_cyclic5_pp':((counts[0]-counts[1:])*100/n).tolist(),
                'held_minus_mean_cyclic5_pp':float((counts[0]-counts[1:].mean())*100/n),
                'seen20_minus_mean_cyclic5_pp':float((seen20-counts[1:].mean())*100/n)}
    out = {'status':'completed_internally_audited','config':str(cfgpath.relative_to(ROOT)),
           'config_sha256':sha(cfgpath),'script_sha256':sha(Path(__file__)), 'command':sys.argv,
           'data_role':cfg['data_role'],'post_primary_explanatory':True,
           'summary':summarize(predictions),
           'by_dataset':{d:summarize([r for r in predictions if r['dataset']==d]) for d in primary['by_dataset']},
           'episodes':{e['task_id']:summarize([r for r in predictions if r['task_id']==e['task_id']]) for e in primary['episodes']},
           'audit':{'flattened_weight_vs_direct_selection_max_error':max_weight_error,
                    'all_predictions_and_marginal_weights_verified':True,'seen20_is_mean_of_four_cyclic_probability_arrays':True,
                    'n_query_assignments':len(predictions),'parent_sources':checks},
           'CPU_seconds':time.monotonic()-start,'GPU_seconds':0,'new_neural_fits':0,'offset_selected':False}
    (run/'headcount_addendum.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['status','summary','by_dataset','CPU_seconds']},ensure_ascii=False))


if __name__ == '__main__': main()
