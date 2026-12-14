"""Independent SVD classifier, native-pixel and paired-statistics replay."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(features):
    x = np.asarray(features, dtype=np.float64)
    return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def independent_readouts(features, train, labels):
    x = normalized(features)
    center = x[train].mean(0)
    z = x-center
    z /= np.sqrt(np.mean(np.sum(z[train]**2, axis=1)))
    targets = np.eye(5)[labels]
    target_mean = targets.mean(0)
    u, s, vt = np.linalg.svd(z[train], full_matrices=False)
    beta = vt.T @ ((s/(s*s+1))[:, None] * (u.T @ (targets-target_mean)))
    ridge = z @ beta+target_mean
    means = np.array([x[train][labels == c].mean(0) for c in range(5)])
    residual = x[train]-means[labels]
    floor = np.sum(residual**2)/(len(train)-1)
    assert floor > 0
    _, eigenvalues, eigenvectors = np.linalg.svd(residual, full_matrices=False)
    shrink = eigenvalues**2/(floor*(eigenvalues**2+floor))
    precision_means = means.T/floor-eigenvectors.T @ (shrink[:, None]*(eigenvectors @ means.T))
    weights = x.shape[1]*precision_means
    logits = x @ weights-.5*np.einsum('cd,dc->c', means, weights)
    logits += np.log(np.bincount(labels, minlength=5)/len(train))
    logits /= 10
    exp = np.exp(logits-logits.max(1, keepdims=True))
    return {'ridge': ridge, 'GDA': exp/exp.sum(1, keepdims=True)}


def fuse(left, right):
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    a = a-a.mean(1, keepdims=True)
    b = b-b.mean(1, keepdims=True)
    return (a/np.linalg.norm(a, axis=1, keepdims=True)+b/np.linalg.norm(b, axis=1, keepdims=True))/2


def independent_scores(visual, frozen, native):
    labels = np.repeat(np.arange(5), 5)
    out = {'native': native[25:], 'duplicate_native': fuse(native[25:], native[25:])}
    for bank, values in [('V', visual), ('F0', frozen)]:
        for kind, score in independent_readouts(values, np.arange(25), labels).items():
            out[f'{bank}_{kind}'] = score[25:]
            out[f'J_{bank}_{kind}'] = fuse(native[25:], score[25:])
    return out


def audit(run):
    start = time.monotonic()
    m = read(run/'metadata.json')
    cfg = m['config']
    assert m['status'] == 'completed_pending_audit'
    def timeout(*_):
        raise TimeoutError('Registered CPU audit cap')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_max_seconds'])
    try:
        for path, expected in m['source_hashes'].items():
            assert sha(ROOT/path) == expected == sha(run/Path(path).name)
        for path, expected in m['imported_source_sha256'].items():
            assert sha(ROOT/'clip_baseline'/path) == expected
        for path, expected in m['parent_hashes'].items():
            assert sha(ROOT/path) == expected
        for name in ['tasks', 'images']:
            assert sha(run/(name+'.json')) == m[name+'_sha256']
        tasks, registry = read(run/'tasks.json'), read(run/'images.json')
        for record in registry.values():
            assert sha(record['path']) == record['sha256']
        for provenance in m['source_provenance'].values():
            folder = ROOT/'datasets'/provenance['disk']
            assert sha(folder/'novel.json') == provenance['index_sha256']
            assert sha(folder/'episodes_5shot_seed0.json') == provenance['manifest_sha256']
        feature_records = read(run/'feature_records.json')
        assert len(feature_records) == len(tasks) == 80
        for task, record in zip(tasks, feature_records):
            assert task['task_id'] == record['task_id']
            assert sha(run/'features'/f"{task['task_id']}.npz") == record['sha256']
        gpu = m['stages']['GPU']
        assert gpu['status'] == 'completed' and gpu['images_completed'] == 7200
        assert gpu['parameter_hash_before'] == gpu['parameter_hash_after'] == m['expected_parameter_hash']
        assert gpu['elapsed_seconds'] <= cfg['budget']['GPU_total_seconds']
        assert gpu['peak_GPU_bytes'] <= 5*1024**3
        assert read(run/'GPU_smoke.json')['status'] == 'passed'
        # The native full processor provides a second path for every extracted batch.
        from run_multiimage_support import processor
        from multiimage_support import geometry
        p = processor(ROOT/cfg['model_folder'])
        by_id = {t['task_id']: t for t in tasks}
        batches = read(run/'batch_records.json')
        assert len(batches) == 1440
        for record in batches:
            task = by_id[record['task_id']]
            pos = record['position']
            keys = task['image_keys'][pos:pos+5]
            messages = []
            for key in keys:
                image = geometry(registry[key]['path'])
                assert hashlib.sha256(np.asarray(image).tobytes()).hexdigest() == registry[key]['crop224_sha256']
                messages.append([dict(role='user', content=[dict(type='image', image=image),
                    dict(type='text', text='What is the object in this image? Answer in one word.')])])
            inputs = p.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors='pt', padding=True)
            assert inputs['image_grid_thw'].tolist() == [[1, 14, 14]]*5
            assert hashlib.sha256(inputs['pixel_values'].float().numpy().tobytes()).hexdigest() == record['pixel_values_sha256']
        summary = read(run/'summary.json')
        assert len(summary['episodes']) == 80
        maximum = 0.
        truth = np.repeat(np.arange(5), 15)
        support_truth = np.repeat(np.arange(5), 5)
        for task, row in zip(tasks, summary['episodes']):
            assert task['task_id'] == row['task_id']
            path = run/'scores'/f"{task['task_id']}.npz"
            assert sha(path) == row['score_sha256']
            assert sha(task['cached']['output']) == task['cached']['output_sha256']
            with np.load(run/'features'/f"{task['task_id']}.npz") as z:
                visual = z['V'].copy()
            with np.load(task['cached']['output']) as z:
                frozen, native = z['frozen_F'].copy(), z['native_logits'].copy()
            scores = independent_scores(visual, frozen, native)
            good_native = scores['native'].argmax(1) == truth
            with np.load(path) as actual:
                for name, score in scores.items():
                    error = float(np.max(abs(score-actual[name]))/max(1., np.max(abs(score))))
                    maximum = max(maximum, error)
                    assert error <= 1e-8
                    prediction = score.argmax(1)
                    assert prediction.tolist() == row['predictions'][name]
                    correct = prediction == truth
                    assert int(correct.sum()) == row['correct_counts'][name]
                    assert row['transitions_vs_native'][name] == dict(corrected=int(sum(correct & ~good_native)),
                        broken=int(sum(~correct & good_native)), disagreements=int(sum(prediction != scores['native'].argmax(1))))
            predictions = {name: np.empty(25, dtype=int) for name in row['support_predictions']}
            for fold in range(5):
                held = np.array([5*c+fold for c in range(5)])
                train = np.array([i for i in range(25) if i not in held])
                assert np.bincount(support_truth[train], minlength=5).tolist() == [4]*5
                for bank, values in [('V', visual), ('F0', frozen)]:
                    for kind, score in independent_readouts(values[:25], train, support_truth[train]).items():
                        predictions[f'{bank}_{kind}'][held] = score[held].argmax(1)
            assert {k: v.tolist() for k, v in predictions.items()} == row['support_predictions']
        selected = [r for r in summary['episodes'] if r['episode_id'] in cfg['replication_episode_ids']]
        assert len(selected) == 72
        draws = np.random.default_rng(cfg['statistics']['seed']).integers(0, 18, (4000, 4, 18))
        def check(obj, left, right=None):
            counts = np.array([[r['correct_counts'][left]-(r['correct_counts'][right] if right else 0)
                for r in selected if r['dataset'] == d] for d in cfg['datasets']], dtype=int)
            samples = np.stack([counts[i][draws[:, i]].mean(1) for i in range(4)], 1).mean(1)*100/75
            assert abs(obj['mean_pp']-counts.mean()*100/75) <= 1e-12
            np.testing.assert_allclose(obj['CI95_pp'], np.quantile(samples, [.025, .975]), atol=1e-12, rtol=0)
            np.testing.assert_allclose(obj['family_CI975_pp'], np.quantile(samples, [.0125, .9875]), atol=1e-12, rtol=0)
            assert obj['by_dataset_pp'] == {d: float(counts[i].mean()*100/75) for i, d in enumerate(cfg['datasets'])}
        for name, obj in summary['accuracy'].items():
            check(obj, name)
        for name, result in summary['co_primary'].items():
            ref = name.replace('J_V_', 'J_F0_')
            for reference, obj in result['deltas'].items():
                check(obj, name, reference)
            native_delta, matched_delta = result['deltas']['native'], result['deltas'][ref]
            by = list(native_delta['by_dataset_pp'].values())
            gates = dict(native_gain=native_delta['mean_pp'] >= 1, matched_control_gain=matched_delta['mean_pp'] >= .5,
                native_family_CI=native_delta['family_CI975_pp'][0] > 0, matched_family_CI=matched_delta['family_CI975_pp'][0] > 0,
                positive_domains=sum(v > 0 for v in by) >= 3, worst_domain=min(by) >= -1)
            assert gates == result['gates'] and all(gates.values()) == result['passed']
        assert any(v['passed'] for v in summary['co_primary'].values()) == summary['continue_gate_met']
        for name, values in summary['support_balanced5fold_by_dataset_pp'].items():
            assert values == {d: sum(int(np.sum(np.asarray(r['support_predictions'][name]) == support_truth))
                                    for r in selected if r['dataset'] == d)*100/450 for d in cfg['datasets']}
        result = dict(status='passed', CPU_seconds=time.monotonic()-start, command=[sys.executable, *sys.argv],
                      auditor_sha256=sha(__file__), independent_SVD_max_relative_error=maximum,
                      native_processor_batches_rebuilt=len(batches), all80_predictions_and_balanced_folds_replayed=True,
                      paired_intervals_and_gates_replayed=True, baseline_preserved=True,
                      GPU_seconds=gpu['elapsed_seconds'], new_neural_fits=0)
        write(run/'audit.json', result)
        m.update(status='completed_audited', audit=result)
        write(run/'metadata.json', m)
        summary.update(status='completed_audited', audit=result, source_hashes=m['source_hashes'],
                       git_commit=m['git_commit'], source_provenance=m['source_provenance'],
                       model_manifest_sha256=m['model_manifest_sha256'])
        write(run/'summary.json', summary)
        curated = copy.deepcopy(summary)
        for row in curated['episodes']:
            row.pop('predictions')
            row.pop('support_predictions')
        curated['full_prediction_record'] = str(run/'summary.json')
        write(ROOT/'experiments/results/frozen_visual_replication_20261019.json', curated)
        print(json.dumps(result), flush=True)
    except BaseException as error:
        write(run/'audit_failure.json', dict(type=type(error).__name__, message=str(error), CPU_seconds=time.monotonic()-start))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    audit(parser.parse_args().run.resolve())
