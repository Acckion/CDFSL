"""Fixed support-composition class-pair check; all inputs are audited score caches."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/composition_checked_evidence.json'
POLICIES = ['native', 'full_fusion', 'composition_checked_fusion',
            'coverage_matched_pair_margin_batch', 'coverage_matched_random_expectation_batch']


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for b in iter(lambda: stream.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()


def cap(seconds):
    def stop(*_):
        raise TimeoutError('Declared CPU stage limit')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def normalize(z):
    v = z-z.mean(1, keepdims=True)
    length = np.linalg.norm(v, axis=1, keepdims=True)
    assert np.isfinite(z).all() and np.min(length) > 1e-12
    return v/length


def anchored(m5, m4):
    return m5[None, :]+m4-m4.mean(0, keepdims=True)


def smoke():
    m5 = np.array([.2, .02])
    m4 = np.array([[-.4, -.1], [-.42, .15], [-.38, .1], [-.4, .1], [-.4, .1]])
    a = anchored(m5, m4)
    np.testing.assert_allclose(a, anchored(m5, m4+np.array([.7, -.3])), atol=1e-15, rtol=0)
    np.testing.assert_allclose(anchored(m5, np.tile([-.4, .1], (5, 1))), np.tile(m5, (5, 1)), atol=1e-15, rtol=0)
    assert a[:, 0].min() > 0 and a[:, 1].min() < 0
    return dict(common_shift_invariant=True, zero_variation_preserves_full_margin=True,
                positive_and_negative_examples_checked=True)


def vector_decisions(native, full, folds):
    g5 = (normalize(native)+normalize(full))/2
    g4 = np.array([(normalize(native)+normalize(v))/2 for v in folds])
    b, c = native.argmax(1), g5.argmax(1)
    i = np.arange(len(b))
    m5 = g5[i, c]-g5[i, b]
    m4 = g4[:, i, c]-g4[:, i, b]
    bounds = anchored(m5, m4)
    changed = b != c
    reject = changed & (bounds.min(0) <= 0)
    k = int(reject.sum())
    order = sorted(np.flatnonzero(changed), key=lambda j: (float(m5[j]), int(j)))
    margin_reject = np.zeros(len(b), bool)
    margin_reject[order[:k]] = True
    return dict(native=b, full_fusion=c, composition_checked_fusion=np.where(reject, b, c),
        coverage_matched_pair_margin_batch=np.where(margin_reject, b, c),
        changed=changed, rejected=reject, margin_rejected=margin_reject, pair_margin=m5,
        family_pair_margins=m4, anchored_pair_margins=bounds, full_scores=g5)


def scalar_decisions(native, full, folds):
    def nr(row):
        v = [float(z)-sum(map(float, row))/5 for z in row]
        length = sum(z*z for z in v)**.5
        assert length > 1e-12
        return [z/length for z in v]
    def combine(a, t):
        return [(x+y)/2 for x, y in zip(nr(a), nr(t))]
    choose = lambda v: max(range(5), key=lambda k: v[k])
    bs, cs, m5s, m4s, ats, rejs, changes, scores = [], [], [], [], [], [], [], []
    for j, row in enumerate(native):
        g5 = combine(row, full[j])
        b, c = choose(row), choose(g5)
        m5 = g5[c]-g5[b]
        ms = []
        for fold in folds:
            g = combine(row, fold[j])
            ms.append(g[c]-g[b])
        average = sum(ms)/5
        aa = [m5+m-average for m in ms]
        bs.append(b); cs.append(c); m5s.append(m5); m4s.append(ms); ats.append(aa)
        changes.append(b != c); rejs.append(b != c and min(aa) <= 0); scores.append(g5)
    order = sorted([i for i, v in enumerate(changes) if v], key=lambda j: (m5s[j], j))
    budget = sum(rejs)
    rejected_margin = [i in set(order[:budget]) for i in range(len(bs))]
    return dict(native=np.array(bs), full_fusion=np.array(cs),
        composition_checked_fusion=np.array([b if v else c for b, c, v in zip(bs, cs, rejs)]),
        coverage_matched_pair_margin_batch=np.array([b if v else c for b, c, v in zip(bs, cs, rejected_margin)]),
        changed=np.array(changes), rejected=np.array(rejs), margin_rejected=np.array(rejected_margin),
        pair_margin=np.array(m5s), family_pair_margins=np.array(m4s).T,
        anchored_pair_margins=np.array(ats).T, full_scores=np.array(scores))


def outcome(v):
    truth = np.repeat(np.arange(5), 15)
    good_b, good_c = v['native'] == truth, v['full_fusion'] == truth
    changed, reject = v['changed'], v['rejected']
    n, k = int(changed.sum()), int(reject.sum())
    assert int(v['margin_rejected'].sum()) == k
    assert not np.any(reject & ~changed) and not np.any(v['margin_rejected'] & ~changed)
    counts = {name: int(np.sum(v[name] == truth)) for name in POLICIES[:-1]}
    p = k/n if n else 0.
    counts[POLICIES[-1]] = float(np.sum(good_c.astype(float)+p*changed*(good_b.astype(float)-good_c.astype(float))))
    groups = dict(changed=n, rejected=k, fusion_rescues=int(np.sum(~good_b & good_c)),
                  fusion_breaks=int(np.sum(good_b & ~good_c)),
                  fusion_both_wrong_changes=int(np.sum(changed & ~good_b & ~good_c)))
    for name, flag in [('composition', reject), ('margin', v['margin_rejected'])]:
        groups[name+'_avoided_breaks'] = int(np.sum(flag & good_b & ~good_c))
        groups[name+'_lost_rescues'] = int(np.sum(flag & ~good_b & good_c))
        groups[name+'_both_wrong_rejections'] = int(np.sum(flag & ~good_b & ~good_c))
    assert counts[POLICIES[2]] == counts['full_fusion']+groups['composition_avoided_breaks']-groups['composition_lost_rescues']
    return counts, groups


def stats(episodes, cfg, independent=False):
    arrays = {c: np.array([[r['correct'][c] for r in episodes if r['dataset'] == d] for d in cfg['datasets']], float) for c in POLICIES}
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(8000, 4, 18))
    def stat(v, level):
        if independent:
            boot = sum(v[j][draws[:, j]].sum(1) for j in range(4))*100/(72*75)
        else:
            boot = np.stack([v[j][draws[:, j]].mean(1) for j in range(4)]).mean(0)*100/75
        alpha = (1-level)/2
        return dict(mean_pp=float(v.mean()*100/75), interval_level=level,
            CI_pp=np.quantile(boot, [alpha, 1-alpha]).tolist(),
            by_dataset_pp={d: float(v[j].mean()*100/75) for j, d in enumerate(cfg['datasets'])})
    primary = {k: stat(arrays[a]-arrays[b], .975) for k, (a, b) in cfg['statistics']['primary'].items()}
    eq = stat(arrays[POLICIES[2]]-arrays[POLICIES[3]], .95)
    eq['within_prespecified_margin'] = -.3 < eq['CI_pp'][0] and eq['CI_pp'][1] < .3
    conditions = {k: dict(interval_rules_out_practical_reference=v['CI_pp'][1] < cfg['statistics']['practical_references_pp'][k]) for k, v in primary.items()}
    supported = all(v['CI_pp'][0] > 0 and v['mean_pp'] >= cfg['statistics']['practical_references_pp'][k] for k, v in primary.items())
    return dict(accuracy={k: stat(v, .95) for k, v in arrays.items()}, primary=primary,
        versus_native={k: stat(v-arrays['native'], .95) for k, v in arrays.items() if k != 'native'},
        matched_margin_equivalence=eq, primary_conditions=conditions, fixed_rule_support_condition=supported,
        counts={d: {k: sum(r['groups'][k] for r in episodes if r['dataset'] == d) for k in episodes[0]['groups']} for d in cfg['datasets']})


def verify(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifacts'].items():
        assert sha(run/p) == h


def prepare():
    started = time.monotonic(); cfg = read(CONFIG); cap(cfg['budget']['prepare_wall_seconds'])
    source = ROOT/cfg['source_run']; sm = read(source/'metadata.json')
    assert sm['status'] == 'completed_audited' and read(source/'audit.json')['status'] == 'passed'
    assert sha(source/'audit.json') == sm['audit_sha256'] and sha(source/'summary.json') == sm['summary_sha256']
    tasks = read(source/'tasks.json'); old = {r['task_id']: r for r in read(source/'inputs.json')}
    assert len(tasks) == 72 and cfg['policies'] == POLICIES
    parents = [source/p for p in ['metadata.json', 'audit.json', 'summary.json', 'tasks.json', 'inputs.json']]
    inputs = []
    for d in cfg['datasets']:
        assert sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == list(range(2, 20))
    for t in tasks:
        tid = t['task_id']; p = source/'scores'/(tid+'.npz'); orig = Path(old[tid]['original_scores'])
        assert sha(p) == sm['artifacts'][str(p.relative_to(source))] and sha(orig) == sm['parent_hashes'][str(orig)]
        assert len(set(t['image_keys'])) == 100
        inputs.append(dict(task_id=tid, teacher_scores=str(p), original_scores=str(orig)))
        parents.extend([p, orig])
    check = smoke()
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_composition_checked_evidence'); run.mkdir()
    sources = ['scripts/composition_checked_evidence.py', str(CONFIG.relative_to(ROOT)),
               'docs/literature/composition_checked_evidence_20261020.json', 'docs/EXPERIMENT_RULES.md']
    for p in sources:
        dest = run/'source'/p; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/p, dest)
    write(run/'tasks.json', tasks); write(run/'inputs.json', inputs)
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff'])]:
        (run/name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    m = dict(status='registered', config=cfg, source_hashes={p: sha(ROOT/p) for p in sources}, parent_hashes={str(p): sha(p) for p in parents},
        artifacts={p: sha(run/p) for p in ['tasks.json', 'inputs.json']}, smoke=check,
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        weights_sha256=sm['weights_sha256'], teacher_revision=sm['teacher_revision'], source_provenance=sm['source_provenance'],
        python=sys.version, numpy=np.__version__, environment={k: os.environ[k] for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        prepare_command=[sys.executable, *sys.argv], CPU_prepare_seconds=time.monotonic()-started, GPU_seconds=0, failures=[])
    write(run/'metadata.json', m); print(dict(run=str(run.relative_to(ROOT)), status=m['status'], CPU_prepare_seconds=m['CPU_prepare_seconds']), flush=True)


def execute(run, audit=False):
    started = time.monotonic(); m = read(run/'metadata.json'); cfg = m['config']; stage = 'audit' if audit else 'analysis'
    cap(cfg['budget'][stage+'_wall_seconds']); verify(run, m)
    assert m['status'] == ('analysis_completed' if audit else 'registered')
    if not audit: (run/'queries').mkdir()
    stored = {r['task_id']: r for r in read(run/'episodes.json')} if audit else {}
    inputs = {r['task_id']: r for r in read(run/'inputs.json')}; episodes = []; maximum = 0.
    for t in read(run/'tasks.json'):
        tid = t['task_id']; record = inputs[tid]
        with np.load(record['original_scores']) as z: native = z['native'].astype(float); original_fusion = z['J_V_ridge'].copy()
        with np.load(record['teacher_scores']) as z: full = z['full5'][25:].astype(float); folds = z['folds4'][:, 25:].astype(float)
        assert native.shape == full.shape == (75, 5) and folds.shape == (5, 75, 5)
        v = (scalar_decisions if audit else vector_decisions)(native, full, folds)
        np.testing.assert_allclose(v['full_scores'], original_fusion, atol=3e-12, rtol=0)
        np.testing.assert_array_equal(v['full_fusion'], original_fusion.argmax(1))
        counts, groups = outcome(v)
        row = dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'], correct=counts, groups=groups)
        path = run/'queries'/(tid+'.npz')
        if audit:
            old = stored[tid]
            assert old['groups'] == groups and old['task_id'] == tid
            for c in counts: assert abs(counts[c]-old['correct'][c]) < 1e-12
            assert sha(path) == m['artifacts'][str(path.relative_to(run))]
            with np.load(path) as z:
                assert set(z.files) == set(v)
                for k in v:
                    if v[k].dtype.kind in 'biu': np.testing.assert_array_equal(z[k], v[k])
                    else:
                        maximum = max(maximum, float(np.max(abs(z[k]-v[k]))))
                        np.testing.assert_allclose(z[k], v[k], atol=3e-12, rtol=0)
        else:
            np.savez_compressed(path, **v); m['artifacts'][str(path.relative_to(run))] = sha(path)
        episodes.append(row)
    result = stats(episodes, cfg, audit)
    assert abs(result['accuracy']['native']['mean_pp']-65.87037037037038) < 1e-10
    assert abs(result['accuracy']['full_fusion']['mean_pp']-68.01851851851852) < 1e-10
    if not audit:
        write(run/'episodes.json', episodes); m['artifacts']['episodes.json'] = sha(run/'episodes.json')
        result.update(status='analysis_completed', config=cfg, run=str(run.relative_to(ROOT))); write(run/'summary.json', result)
        m.update(status='analysis_completed', CPU_analysis_seconds=time.monotonic()-started, analysis_command=[sys.executable, *sys.argv]); write(run/'metadata.json', m)
        print(dict(status=m['status'], CPU_analysis_seconds=m['CPU_analysis_seconds']), flush=True)
    else:
        old = read(run/'summary.json')
        def compare(a, b):
            if isinstance(a, dict):
                assert set(a) == set(b)
                for k in a: compare(a[k], b[k])
            elif isinstance(a, list): np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
            elif isinstance(a, float): assert abs(a-b) < 1e-12
            else: assert a == b
        for k in result: compare(result[k], old[k])
        seconds = time.monotonic()-started; total = seconds+m['CPU_prepare_seconds']+m['CPU_analysis_seconds']; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
        assert total <= cfg['budget']['CPU_total_wall_seconds'] and rss < cfg['budget']['memory_GiB']
        verification = dict(status='passed', tasks=72, queries=5400, independent_scalar_decisions=True, coverage_budgets_exact=True,
            prediction_error_count_identity=True, bootstrap_replayed=True, max_scalar_score_error=maximum,
            CPU_audit_seconds=seconds, CPU_total_seconds=total, peak_CPU_RSS_GiB=rss, GPU_seconds=0,
            command=[sys.executable, *sys.argv], script_sha256=sha(__file__), scope='Cached functional decision test;not a new neural reproduction or calibrated risk bound.')
        write(run/'audit.json', verification); old.update(status='completed_audited', audit=verification); write(run/'summary.json', old)
        m.update(status='completed_audited', audit_sha256=sha(run/'audit.json'), summary_sha256=sha(run/'summary.json')); write(run/'metadata.json', m)
        print(verification, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--prepare', action='store_true'); p.add_argument('--run', type=Path); p.add_argument('--stage', choices=['analysis', 'audit']); args = p.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k] == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    if args.prepare: prepare()
    else:
        try: execute(args.run.resolve(), args.stage == 'audit')
        except BaseException as error:
            m = read(args.run/'metadata.json'); m['status'] = 'technical_failure'; m['failures'].append(dict(stage=args.stage, type=type(error).__name__, message=str(error))); write(args.run/'metadata.json', m); raise
