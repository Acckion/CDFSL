"""Independent virtual-feature reconstruction and QR audit of transport swap."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal
import sys
import time
import numpy as np


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def normalize(x):
    x = np.array(x, dtype=float)
    return x / np.sqrt(np.einsum('nd,nd->n', x, x))[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, type=Path)
    run = ap.parse_args().run.resolve()
    started = time.monotonic()
    cfg, lock, result, timing, per = [read(run / f) for f in ['support_transport.json', 'lock.json', 'summary.json', 'timing.json', 'per_episode.json']]
    remaining = min(cfg['budget']['audit_seconds'], cfg['budget']['CPU_total_wall_seconds'] - sum(v['wall_seconds'] for v in timing.values()))
    assert remaining > 0 and not (run / 'audit.json').exists()
    def timeout(*_):
        raise TimeoutError('Independent transport CPU audit budget')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    shutil.copy2(__file__, run / Path(__file__).name)
    assert lock['locked_at'] < result['evaluated_at']
    for p, h in {**lock['source_hashes'], **lock['parent_hashes'], **result['source_native_hashes']}.items():
        assert sha(p) == h, p
    for f, h in [('locked_heads.npz', lock['heads_sha256']), ('lock.json', result['lock_sha256']),
                 ('query_scores.npz', result['query_scores_sha256']), ('per_episode.json', result['per_episode_sha256'])]:
        assert sha(run / f) == h, f
    root = Path(__file__).resolve().parents[1]
    source = root / cfg['source_run']
    assert read(source / 'audit.json')['status'] == 'passed'
    tasks = read(source / 'tasks.json')
    assert [t['task_id'] for t in tasks] == lock['task_ids'] == [r['task_id'] for r in per]
    rr = {x['task_id']: x for x in map(json.loads, (source / 'full_tasks.jsonl').read_text().splitlines())}
    maxima, totals, group_counts, coverage = {}, {}, {}, {}
    def check(name, x, tolerance=1e-9):
        error = float(np.max(abs(x)))
        maxima[name] = max(maxima.get(name, 0.), error)
        assert error < tolerance, (name, error)
    def add(total, vals):
        for k, v in vals.items():
            total[k] = total.get(k, 0) + v
    with np.load(run / 'locked_heads.npz') as h, np.load(run / 'query_scores.npz') as scores, np.load(root / cfg['orientation_run'] / 'reachability_arrays.npz') as old:
        for task, record in zip(tasks, per):
            tid = task['task_id']
            assert all(len(a) == 5 for a in task['assignments']['support'])
            assert all(len(a) == 15 for a in task['assignments']['query'])
            si = {i for a in task['assignments']['support'] for i in a}
            qi = {i for a in task['assignments']['query'] for i in a}
            assert len(si) == 25 and len(qi) == 75 and not (si & qi)
            with np.load(rr[tid]['raw_features']) as z:
                f0, ft = normalize(z['F0']), normalize(z['Ft'])
            s0, st, text = h[tid + '__S0'], h[tid + '__St'], h[tid + '__Tt']
            check('frozen_support_inputs', f0[:25] - s0)
            check('trained_support_inputs', ft[:25] - st)
            f0, ft = f0[25:], ft[25:]
            zs = 4 * np.einsum('nd,cd->nc', st, text)
            # Dual solves vs the primary SVD coefficient construction.
            k0, kt = s0 @ s0.T, st @ st.T
            w0, wt = s0.T @ np.linalg.solve(k0, zs), st.T @ np.linalg.solve(kt, zs)
            check('dual_vs_SVD_W0', w0 - h[tid + '__W0'])
            check('dual_vs_SVD_Wt', wt - h[tid + '__Wt'])
            v, _ = np.linalg.qr(st.T, mode='reduced')
            h0 = np.linalg.solve(k0, s0 @ f0.T).T
            virtual = h0 @ st + ft - ft @ v @ v.T
            inverse_virtual = 2 * ft - virtual
            support_virtual = np.linalg.solve(k0, k0.T).T @ st + st - st @ v @ v.T
            check('all_support_visual_features', support_virtual - st)
            check('all_support_visual_Gram', support_virtual @ support_virtual.T - st @ st.T)
            check('all_support_class_scores', 4 * support_virtual @ text.T - zs)
            check('off_support_visual_component_unchanged', virtual - virtual @ v @ v.T - ft + ft @ v @ v.T)
            check('raw_feature_displacement_matched', np.linalg.norm(virtual - ft, axis=1) - np.linalg.norm(inverse_virtual - ft, axis=1))
            actual = {'smooth_native': 4 * np.einsum('nd,cd->nc', ft, text),
                      'transport_swap': 4 * np.einsum('nd,cd->nc', virtual, text),
                      'inverse_swap': 4 * np.einsum('nd,cd->nc', inverse_virtual, text),
                      'native_supported': np.einsum('nd,dc->nc', ft, wt),
                      'frozen_supported': np.einsum('nd,dc->nc', f0, w0)}
            with np.load(task['cached']['output']) as z:
                actual['original_native'] = z['native_logits'][25:].astype(float)
            normed = 4 * normalize(virtual) @ text.T
            np.testing.assert_array_equal(normed.argmax(1), actual['transport_swap'].argmax(1))
            truth = np.arange(75) // 15
            np.testing.assert_array_equal(truth, scores[tid + '__truth'])
            correct = {n: z.argmax(1) == truth for n, z in actual.items()}
            for n, z in actual.items():
                check(n + '_query_scores', z - scores[tid + '__' + n])
                check(n + '_accuracy_pct', 100 * correct[n].mean() - record['accuracy_pct'][n])
            native = actual['smooth_native']
            top = np.argsort(-native, axis=1, kind='stable')[:, :2]
            np.testing.assert_array_equal(top, scores[tid + '__top_two'])
            ii = np.arange(75)
            margins = {name: z[ii, top[:, 0]] - z[ii, top[:, 1]] for name, z in [('native', native), ('supported', actual['native_supported']), ('frozen', actual['frozen_supported'])]}
            for n, m in margins.items():
                check(n + '_top_two_margin', m - scores[tid + '__' + n + '_margin'])
            a, b = margins['supported'], margins['frozen']
            masks = [(a > 1e-10) & (b < -1e-10), (a < -1e-10) & (b > 1e-10), ((a > 1e-10) & (b > 1e-10)) | ((a < -1e-10) & (b < -1e-10))]
            masks.append(~np.logical_or.reduce(masks))
            np.testing.assert_array_equal(np.select(masks, [0, 1, 2, 3]), scores[tid + '__group'])
            impossible = old[tid + '__full_null_truth_impossible']
            np.testing.assert_array_equal(impossible, scores[tid + '__previously_orientation_unrepairable'])
            def count(mask):
                out = dict(total=int(mask.sum()), native_wrong=int(np.sum(mask & ~correct['smooth_native'])))
                for n in ['transport_swap', 'inverse_swap']:
                    out[n + '_rescued'] = int(np.sum(mask & ~correct['smooth_native'] & correct[n]))
                    out[n + '_broken'] = int(np.sum(mask & correct['smooth_native'] & ~correct[n]))
                    out[n + '_prediction_changed'] = int(np.sum(mask & (actual[n].argmax(1) != native.argmax(1))))
                return out
            total, covered = count(np.ones(75, dtype=bool)), count(impossible)
            assert total == record['overall_counts'] and covered == record['previously_orientation_unrepairable']
            add(totals, total)
            add(coverage, covered)
            for i, g in enumerate(['trained_positive_frozen_negative', 'trained_negative_frozen_positive', 'agree', 'numerical_tie']):
                c = count(masks[i])
                assert c == record['groups'][g]
                add(group_counts.setdefault(g, {}), c)
    assert totals == result['overall_counts'] and coverage == result['previously_orientation_unrepairable']
    assert group_counts == result['conditional_groups']
    for name in cfg['conditions']:
        a = np.array([r['accuracy_pct'][name] for r in per])
        check(name + '_macro_accuracy', a.mean() - result['accuracy'][name]['macro_pct'])
    for comparison, stored in result['primary_contrasts'].items():
        other = comparison.removeprefix('transport_swap-')
        rng = np.random.default_rng(cfg['statistics']['bootstrap_seed'])
        bb, means = [], []
        for d in cfg['datasets']:
            dd = np.array([r['accuracy_pct']['transport_swap'] - r['accuracy_pct'][other] for r in per if r['dataset'] == d])
            draws = rng.integers(20, size=(cfg['statistics']['bootstrap_resamples'], 20))
            bb.append(dd[draws].sum(1) / 20)
            means.append(dd.mean())
        al = (1 - cfg['statistics']['paired_CI_level_each']) / 2
        ci = np.percentile(np.array(bb).sum(0) / 4, [al * 100, (1 - al) * 100])
        check('bootstrap_CI', ci - stored['nominal_CI'])
        check('contrast_mean', np.mean(means) - stored['mean_pp'])
    timing['audit'] = dict(wall_seconds=time.monotonic() - started, command=[sys.executable, *sys.argv])
    total_seconds = sum(v['wall_seconds'] for v in timing.values())
    assert total_seconds < cfg['budget']['CPU_total_wall_seconds']
    audit = dict(status='passed', tasks=80, query_rows=6000, maximum_errors=maxima, raw_virtual_and_normalized_predictions_identical=True,
                 all_support_vectors_scores_and_Gram_unchanged=True, text_vectors_unchanged=True,
                 prior_orientation_unrepairable_count=coverage['total'], source_hashes_verified=True,
                 script_sha256=sha(__file__), CPU_total_wall_seconds=total_seconds, GPU_seconds=0, new_fits=0,
                 scope='Finite functional supported-score propagation counterfactual; not a new trained encoder, an actual optimizer attribution or independent confirmation.')
    for f, x in [('audit.json', audit), ('timing.json', timing)]:
        (run / f).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
    result['status'] = 'completed_audited_development_diagnostic'
    result['audit_sha256'] = sha(run / 'audit.json')
    (run / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
