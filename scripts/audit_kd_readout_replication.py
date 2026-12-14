"""Independent SVD, query-isolation and statistics replay; no neural rerun."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def independent_scores(raw, single=False):
    raw = np.array(raw[:26] if single else raw, dtype=np.float64)
    x = raw / np.sqrt(np.einsum('ij,ij->i', raw, raw))[:, None]
    mu = np.sum(x[:25], axis=0) / 25
    a = x[:25] - mu
    rms = np.linalg.norm(a) / 5
    a /= rms
    u, sv, vh = np.linalg.svd(a, full_matrices=False)
    beta = vh.T @ ((sv / (sv * sv + 1))[:, None] * (u.T @ (np.eye(5)[np.repeat(np.arange(5), 5)] - .2)))
    return ((x[25:] - mu) / rms) @ beta + .2


def audit(run):
    start = time.monotonic()
    m = read(run / 'metadata.json')
    cfg = m['config']
    assert m['status'] == 'completed_pending_audit'
    def timeout(*_):
        raise TimeoutError('Fixed independent audit cap')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_seconds'])
    for p, h in m['source_hashes'].items():
        assert sha(ROOT / p) == sha(run / 'source' / p) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifact_hashes'].items():
        assert sha(run / p) == h
    assert sha(run/'records.json') == m['records_sha256']
    summary = read(run / 'summary.json')
    tasks = read(run / 'tasks.json')
    assert [t['task_id'] for t in tasks] == [e['task_id'] for e in summary['episodes']]
    assert len(tasks) == 72 and all(sum(t['dataset'] == d for t in tasks) == 18 for d in cfg['datasets'])
    entries = {(r['task_id'], r['condition']): r for r in read(run / 'inputs.json')}
    records = {r['task_id']: r for r in read(run / 'records.json')}
    truth = np.repeat(np.arange(5), 15)
    counts, maximum, n = {}, 0., 0
    for t, e in zip(tasks, summary['episodes']):
        tid = t['task_id']
        record = records[tid]
        assert sha(run / record['path']) == record['sha256']
        results, correct = {}, {}
        with np.load(run / record['path']) as z:
            for c in cfg['conditions']:
                r = entries[tid, c]
                assert sha(r['path']) == r['sha256']
                with np.load(r['path']) as parent:
                    got = independent_scores(parent[r['feature_key']])
                    single = independent_scores(parent[r['feature_key']], single=True)
                    err = float(np.max(np.abs(got-z[c+'_ridge'])))
                    maximum = max(maximum, err)
                    assert err < 1e-10
                    np.testing.assert_allclose(single[0], got[0], atol=1e-10, rtol=0)
                    np.testing.assert_array_equal(parent[r['logit_key']][25:], z[c+'_native'])
                for key in [c+'_ridge', c+'_native']:
                    pred = z[key].argmax(1)
                    assert pred.tolist() == e['predictions'][key]
                    correct[key] = pred == truth
                    results[key] = int(np.count_nonzero(correct[key]))
                assert e['ridge_native_transitions'][c] == dict(corrected=int(np.count_nonzero(correct[c+'_ridge'] & ~correct[c+'_native'])), broken=int(np.count_nonzero(~correct[c+'_ridge'] & correct[c+'_native'])))
                n += 1
        assert results == e['counts']
        counts[tid] = results
    values = {k: np.array([[counts[t['task_id']][k] for t in tasks if t['dataset'] == d] for d in cfg['datasets']]) for k in summary['accuracy']}
    visual = values['Qwen_ridge']-values['joint_ridge']
    primary = dict(visual_Qwen_minus_joint=visual, readout_interaction=visual-(values['Qwen_native']-values['joint_native']))
    secondary = {c: values['Qwen_ridge']-values[c+'_ridge'] for c in cfg['conditions'][2:]}
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(8000, 4, 18))
    for group, vv in [('accuracy', values), ('primary', primary), ('secondary_Qwen_ridge_controls', secondary)]:
        for name, v in vv.items():
            expected = summary[group][name]
            boot = np.array([np.take(v[d], draws[:, d]).mean(1) for d in range(4)]).mean(0) * 100 / 75
            np.testing.assert_allclose(expected['mean_pp'], np.sum(v)*100/5400, atol=1e-12, rtol=0)
            np.testing.assert_allclose(expected['CI97_5_pp'], np.percentile(boot, [1.25, 98.75]), atol=1e-12, rtol=0)
            np.testing.assert_allclose(expected['descriptive_CI95_pp'], np.percentile(boot, [2.5, 97.5]), atol=1e-12, rtol=0)
            for d, dataset in enumerate(cfg['datasets']):
                np.testing.assert_allclose(expected['by_dataset_pp'][dataset], v[d].mean()*100/75, atol=1e-12, rtol=0)
    elapsed = time.monotonic()-start
    total = m['CPU_prepare_seconds']+m['CPU_analysis_seconds']+elapsed
    assert n == 360 and total <= cfg['budget']['CPU_total_seconds']
    report = dict(status='passed', independent_SVD_readouts=n, max_score_error=maximum, real_query_batch_isolation_all360=True, counts_predictions_and_primary_intervals_replayed=True, GPU_seconds=0, new_neural_fits=0, CPU_audit_seconds=elapsed, CPU_total_seconds=total, auditor_sha256=sha(__file__), command=[sys.executable, *sys.argv], scope='Functional common-readout diagnosis on previously inspected development tasks; not evidence of parameter causality or missing information under every decoder.')
    (run/'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    m.update(status='completed_audited', audit_sha256=sha(run/'audit.json'))
    (run/'metadata.json').write_text(json.dumps(m, ensure_ascii=False, indent=2)+'\n')
    summary['status']='completed_audited'
    (run/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    audit(parser.parse_args().run.resolve())
