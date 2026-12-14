"""Independent primal-SVD and scalar audit of the finite operator accounting."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def compare(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, float):
        assert abs(a-b) < 1e-9, (a, b)
    else:
        assert a == b, (a, b)


def prepared(raw):
    z = np.array(raw, dtype=np.float64)
    lengths = np.sqrt(np.einsum('ij,ij->i', z, z))
    z = z/lengths[:, None]
    mean = np.sum(z[:25], axis=0)/25
    z = z-mean
    rms = math.sqrt(float(np.einsum('ij,ij->', z[:25], z[:25]))/25)
    return z/rms


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True)
    args = p.parse_args(); run = Path(args.run).resolve(); started = time.monotonic()
    def timeout(*_):
        raise TimeoutError('Registered60-second CPU audit limit')
    signal.signal(signal.SIGALRM, timeout); signal.setitimer(signal.ITIMER_REAL, 60)
    config = read(run/'config.json'); report = read(run/'full.json'); meta = read(run/'metadata_full.json')
    for path, h in meta['source_hashes'].items():
        assert sha(ROOT/path) == h
    source = ROOT/config['readout_run']
    tasks = read(source/'tasks.json')
    records = [json.loads(s) for s in (run/'per_query.jsonl').read_text().splitlines()]
    assert len(records) == 6000 and len(tasks) == 80
    old_source = ROOT/config['support_seed_run']
    old_rows = [json.loads(s) for s in (old_source/'full_conditions.jsonl').read_text().splitlines()]
    cohort = {(r['dataset'], r['episode_id'], r['query_position']): r for r in map(
        json.loads, (ROOT/config['cohort_run']/'per_query.jsonl').read_text().splitlines())}
    max_error = 0.; identity_checks = 0
    methods = ['native', 'T00', 'T01', 'T10', 'T11']
    pattern_names = ['adapted_ridge_rescues_native', 'links_alone_suffice', 'coefficients_alone_suffice',
                     'either_substitution_suffices', 'combined_substitutions_required']
    y = np.eye(5)[np.arange(25)//5]-.2
    for task, detail in zip(tasks, report['tasks']):
        assert task['task_id'] == detail['task_id']
        assert sha(detail['feature_cache']) == detail['feature_cache_sha256']
        assert sha(detail['readout_cache']) == detail['readout_cache_sha256']
        assert sha(run/detail['operator_cache']) == detail['operator_cache_sha256']
        with np.load(detail['feature_cache'], allow_pickle=False) as f:
            zz = [prepared(f[name]) for name in ['frozen_F', 'adapted_F']]
            native = f['native_logits'].astype(float).copy()
        gram = [z@z[:25].T for z in zz]
        alpha, weights = [], []
        for z in zz:
            u, sv, vt = np.linalg.svd(z[:25], full_matrices=False)
            alpha.append(u@((1/(1+sv**2))[:, None]*(u.T@y)))
            weights.append(vt.T@((sv/(1+sv**2))[:, None]*(u.T@y)))
        independent = {f'T{i}{j}': gram[i]@alpha[j]+.2 for i in range(2) for j in range(2)}
        for i in range(2):
            np.testing.assert_allclose(independent[f'T{i}{i}'], zz[i]@weights[i]+.2, atol=1e-10, rtol=0)
        if task['episode_id'] < 2:
            old_id = task['disk']+'_ep'+str(task['episode_id'])
            r, = [r for r in old_rows if r['task_id'] == old_id and r['support_group'] == 'A' and r['training_seed'] == 0]
            assert r['initial_adapters_sha256'] == task['cached']['initial_adapters_sha256']
            assert r['trained_adapters_sha256'] == task['cached']['trained_adapters_sha256']
            assert detail['old8_identity']['old8_reference_exact_parameter_identity']
            identity_checks += 1
            with np.load(old_source/r['logits'], allow_pickle=False) as f:
                native[25:] = f['adapted'][75:]
        independent['native'] = native
        with np.load(run/detail['operator_cache'], allow_pickle=False) as f:
            for k, val in independent.items():
                error = float(np.max(np.abs(val-f[k])))
                max_error = max(max_error, error)
                np.testing.assert_allclose(val, f[k], atol=1e-10, rtol=0)
            for i in range(2):
                np.testing.assert_allclose(gram[i], f['k'+str(i)], atol=1e-10, rtol=0)
                np.testing.assert_allclose(alpha[i], f['alpha'+str(i)], atol=1e-10, rtol=0)
        rows = [r for r in records if r['task_id'] == task['task_id']]
        assert len(rows) == 75
        for i, r in enumerate(rows):
            label, pos = i//15, i+25
            assert label == r['label'] and i == r['query_position']
            assert r['image_key'] == task['image_keys'][pos]
            pred = {k: int(np.argmax(independent[k][pos])) for k in methods}
            correct = {k: pred[k] == label for k in methods}
            compare(r['predictions'], pred); compare(r['correct'], correct)
            native_correct, f0_correct = correct['native'], correct['T00']
            if native_correct:
                group = 'both_correct' if f0_correct else 'native_correct_F0_wrong'
            else:
                group = 'native_wrong_F0_correct' if f0_correct else 'both_wrong'
            assert r['group'] == group
            expected_main = False
            if task['episode_id'] < 2:
                previous = cohort[task['dataset'], task['episode_id'], i]
                expected_main = (task['dataset'] in ['ISIC 2018 Task 3', 'ChestX'] and
                                 previous['cohort'] == 'corrected_by_neither' and previous['witness_correct']['F0_ridge'])
            assert r['main_witness'] == bool(expected_main)
            pattern = None
            if group == 'native_wrong_F0_correct':
                if correct['T11']:
                    pattern = pattern_names[0]
                elif correct['T01'] and not correct['T10']:
                    pattern = pattern_names[1]
                elif correct['T10'] and not correct['T01']:
                    pattern = pattern_names[2]
                elif not correct['T10'] and not correct['T01']:
                    pattern = pattern_names[3]
                else:
                    pattern = pattern_names[4]
            assert r['pattern'] == pattern
            rival = pred['native'] if not native_correct else max(
                [c for c in range(5) if c != label], key=lambda c: native[pos, c])
            assert r['competitor'] == rival
            margins = {k: float(z[pos, label]-z[pos, rival]) for k, z in independent.items()}
            compare(r['margins'], margins)
            # Mean marginal effects over both orders of the two substitutions.
            link = math.fsum([margins['T10'], -margins['T00'], margins['T11'], -margins['T01']])/2
            coef = math.fsum([margins['T01'], -margins['T00'], margins['T11'], -margins['T10']])/2
            compare(r['margin_contributions'], {'links': link, 'coefficients': coef,
                                               'total': margins['T11']-margins['T00']})
    def summary(rr):
        counts = {k: sum(r['correct'][k] for r in rr) for k in methods}
        return {'n': len(rr), 'correct_counts': counts,
                'transitions': {k: {'rescued_native': sum(r['correct'][k] and not r['correct']['native'] for r in rr),
                                    'broken_native': sum(not r['correct'][k] and r['correct']['native'] for r in rr)} for k in methods[1:]},
                'pattern_counts': {k: sum(r['pattern'] == k for r in rr) for k in pattern_names},
                'mean_margin_contributions': {k: math.fsum(r['margin_contributions'][k] for r in rr)/len(rr) if rr else None
                                             for k in ['links', 'coefficients', 'total']}}
    def groups(rr):
        g = {'all': rr, 'fixed14_medical_witnesses': [r for r in rr if r['main_witness']]}
        for name in ['native_wrong_F0_correct', 'native_correct_F0_wrong', 'both_correct', 'both_wrong']:
            g[name] = [r for r in rr if r['group'] == name]
        return {name: summary(rows) for name, rows in g.items()}
    compare(report['groups'], groups(records))
    for d, v in report['by_dataset'].items():
        compare(v, groups([r for r in records if r['dataset'] == d]))
    for detail in report['tasks']:
        compare(detail['groups'], groups([r for r in records if r['task_id'] == detail['task_id']]))
    assert report['unique_query_image_keys'] == len({r['image_key'] for r in records})
    assert sum(r['main_witness'] for r in records) == 14 and identity_checks == 8
    audit = {'status': 'passed', 'command': sys.argv, 'auditor_sha256': sha(Path(__file__)),
             'full_report_sha256': sha(run/'full.json'), 'per_query_sha256': sha(run/'per_query.jsonl'),
             'tasks_reconstructed': 80, 'query_assignments_reconstructed': 6000,
             'matched_parameter_states_verified': identity_checks,
             'primal_SVD_endpoints_and_hybrids_max_score_error': max_error,
             'scalar_patterns_margins_and_both_order_contributions_verified': True,
             'group_counts_and_means_verified': True, 'GPU_seconds': 0, 'new_neural_fits': 0,
             'CPU_wall_seconds': time.monotonic()-started}
    (run/'independent_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
