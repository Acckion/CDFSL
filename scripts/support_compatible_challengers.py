"""One source-defined ridge-family diagnostic; no teacher/student update."""
import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import unit, unit_logit, probability, hwm

CONFIG = ROOT / 'experiments/configs/support_compatible_challengers.json'
POLICIES = ['native', 'fusion', 'point_reject', 'challenger_reject', 'ellipse_reject',
            'margin_matched', 'normalized_margin_matched', 'head_min_margin_matched']
STATES = ['unchanged', 'invalid_anchor', 'point_witness', 'new_valid_witness',
          'ellipse_order_certified', 'unresolved_constraints']
EPS = 1e-8
ACTIVE_RUN = None


def anchor(x):
    """Coordinates exclude every centered-support null direction."""
    support = x[:25]; mu = support.mean(0); centered = support - mu
    scale = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
    _, sv, vh = np.linalg.svd(centered / scale, full_matrices=False)
    rank = int((sv > max(centered.shape) * np.finfo(float).eps * sv[0]).sum())
    basis = vh[:rank].T
    f = np.column_stack([(x - mu) @ basis / scale, np.ones(len(x))])
    h = np.r_[sv[:rank] ** 2 + .8, 25.]
    y = np.eye(5)[np.repeat(np.arange(5), 5)] - .2
    theta = (f[:25].T @ y) / h[:, None]
    raw = 4 * (f @ theta) + .8
    c = dict(mu=mu, scale=np.array(scale), basis=basis, h=h, theta=theta, fa=f[:25])
    # Independent dual full-support ridge replay.
    coef = centered.T @ np.linalg.solve(centered @ centered.T + .8 * scale ** 2 * np.eye(25), y)
    np.testing.assert_allclose(raw, 4 * ((x - mu) @ coef) + .8, atol=2e-10, rtol=0)
    return c, f, raw


def reference_profile(c, reference):
    mu = reference.mean(0); centered = reference - mu
    scale2 = np.mean(np.sum(centered ** 2, axis=1))
    y = np.eye(5)[np.repeat(np.arange(5), 5)] - .2
    beta = centered.T @ np.linalg.solve(centered @ centered.T + .8 * scale2 * np.eye(25), y)
    projected = np.vstack([float(c['scale']) * c['basis'].T @ beta, (c['mu'] - mu) @ beta])
    d = projected - c['theta']; cost = float(np.sum(c['h'][:, None] * d * d))
    pred = (c['fa'] @ projected).argmax(1)
    support_correct = int((pred == np.repeat(np.arange(5), 5)).sum())
    return dict(excess=cost, projected_reference_A_correct=support_correct,
                projected_reference_A_all_correct=support_correct == 25)


def diagnose(c, f, native, heads, budget):
    tp = probability(heads).mean(0)
    a = native.argmax(1); b = (unit_logit(native) + unit_logit(np.log(tp))).argmax(1)
    n = len(a); idx = np.arange(n); changed = a != b
    full = f @ c['theta']; m = full[idx, b] - full[idx, a]
    lev = np.sum(f * f / c['h'], axis=1)
    cost = np.maximum(m, 0) ** 2 / (2 * lev)
    witness_cost = (np.maximum(m, 0) + EPS) ** 2 / (2 * lev)
    state = np.zeros(n, dtype=np.int64); alpha = np.zeros(n); min_support = np.full(n, np.nan)
    y = np.repeat(np.arange(5), 5); support = c['fa'] @ c['theta']
    gt = support[np.arange(25), y]
    other = support.copy(); other[np.arange(25), y] = -np.inf
    anchor_correct = bool(np.all(gt - other.max(1) > 1e-10))
    point = changed & (m <= -EPS)
    ellipse = changed & ((m <= -EPS) | (cost <= budget))
    for j in np.flatnonzero(changed):
        if not anchor_correct:
            state[j] = 1; continue
        if m[j] <= -EPS:
            state[j] = 2; continue
        if cost[j] > budget:
            state[j] = 4; continue
        if witness_cost[j] > budget:
            state[j] = 5; continue
        alpha[j] = (m[j] + EPS) / (2 * lev[j])
        direction = f[j] / c['h']
        ds = alpha[j] * (c['fa'] @ direction)
        witness = support.copy(); witness[:, b[j]] -= ds; witness[:, a[j]] += ds
        wgt = witness[np.arange(25), y]
        witness[np.arange(25), y] = -np.inf
        min_support[j] = float(np.min(wgt - witness.max(1)))
        state[j] = 3 if min_support[j] > 1e-10 else 5
    reject = (state == 2) | (state == 3)
    preds = [a, b, np.where(point, a, b), np.where(reject, a, b), np.where(ellipse, a, b)]
    headmargin = np.min(heads[:, idx, b] - heads[:, idx, a], axis=0)
    normalized = m / np.sqrt(2 * lev)
    for score in [m, normalized, headmargin]:
        chosen = np.zeros(n, dtype=bool); ids = np.flatnonzero(changed)
        order = ids[np.argsort(score[ids], kind='stable')]
        chosen[order[:int(reject.sum())]] = True
        preds.append(np.where(chosen, a, b))
    return dict(predictions=np.stack(preds, axis=1), state=state, margin=m, leverage=lev,
                flip_cost=cost, witness_cost=witness_cost, alpha=alpha, minimum_support_margin=min_support,
                unanimous=changed & (headmargin > 1e-10), anchor_all_correct=np.array(anchor_correct),
                full_A_logits=4 * full + .8, native_logits=native, heads=heads)


def prepare():
    global ACTIVE_RUN
    begin = time.monotonic(); cfg = read(CONFIG); timer(cfg['budget']['CPU_prepare_seconds'])
    sf = ROOT / cfg['source_feature_run']; st = ROOT / cfg['source_task_run']
    ss = ROOT / cfg['source_score_run']; tf = ROOT / cfg['target_feature_run']; ts = ROOT / cfg['target_score_run']
    er = ROOT / cfg['extra_reference_run']; ea = ROOT / cfg['extra_assignment_run']
    for r in [sf, st, ss, tf, ts, er]:
        assert read(r / 'audit.json')['status'] == 'passed', r
    assert read(ea / 'final_integrity_audit.json')['status'] == 'passed'
    source_tasks = read(st / 'tasks.json'); target_tasks = read(tf / 'tasks.json')
    assert len(source_tasks) == 224 and len(target_tasks) == 80
    assert sum(t['split'] == 'train' for t in source_tasks) == 128
    source_images = ROOT / 'experiments/runs/20261019T172632_492944Z_source_teacher_mapping/source_images.json'
    spec = read(source_images)
    assert not set(spec['train']['class_names']) & set(spec['validation']['class_names'])
    assert not set(spec['train']['image_sha256']) & set(spec['validation']['image_sha256'])
    anchors = read(st / 'cohorts.json')
    for t in source_tasks:
        d = t['uniform']; assert d['rows'] == sum(d['support'], []) + sum(d['query'], [])
        assert len(set(d['rows'])) == 50
        assert not set(d['rows']) & set(sum(anchors[t['split']]['anchors'], []))
    source_paths = [Path(__file__), CONFIG, ROOT / cfg['literature'], ROOT / 'scripts/audit_support_compatible_challengers.py',
        ROOT / 'scripts/teacher_reference_span.py', ROOT / 'scripts/run_kd_readout_replication.py', ROOT / 'docs/EXPERIMENT_RULES.md']
    inputs = [sf / 'source_qwen_features.npz', sf / 'metadata.json', sf / 'audit.json', st / 'tasks.json', st / 'cohorts.json', st / 'audit.json',
        source_images, ss / 'scores.npz', ss / 'audit.json', tf / 'tasks.json', tf / 'metadata.json', tf / 'audit.json',
        ts / 'scores.npz', ts / 'tasks.json', ts / 'registration.json', ts / 'audit.json', er / 'complete_features.npz', er / 'inventory.json',
        er / 'audit.json', ea / 'tasks.json', ea / 'final_integrity_audit.json']
    inputs += [tf / 'features' / (t['task_id'] + '.npz') for t in target_tasks]
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_support_compatible_challengers')
    run.mkdir(); (run / 'source').mkdir()
    ACTIVE_RUN = run
    for p in source_paths: shutil.copy2(p, run / 'source' / p.name)
    write(run / 'registration.json', dict(UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
        source_hashes={str(p): sha(p) for p in source_paths}, input_hashes={str(p): sha(p) for p in inputs},
        command=[sys.executable, *sys.argv], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        python=sys.version, numpy=np.__version__, threads={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        previous_goal_turn='progress: soft-audit and fixed-action bounds finalized andPage274readback verified',
        old_development=True, target_unlabeled_pool_adaptation=False, target_query_label_fitting=False))
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    # Toy witness algebra and objective identity before real tasks.
    rng = np.random.default_rng(20261023); toy = unit(rng.normal(size=(30, 12)))
    c, f, _ = anchor(toy); direction = f[-1] / c['h']; ell = f[-1] @ direction
    delta = np.zeros_like(c['theta']); delta[:, 0] = direction / (2 * ell); delta[:, 1] = -direction / (2 * ell)
    assert abs(f[-1] @ (delta[:, 0] - delta[:, 1]) - 1) < 1e-12
    objective = lambda w: np.sum((c['fa'] @ w - (np.eye(5)[np.repeat(np.arange(5), 5)] - .2)) ** 2) + .8 * np.sum(w[:-1] ** 2)
    np.testing.assert_allclose(objective(c['theta'] + delta) - objective(c['theta']), np.sum(c['h'][:, None] * delta ** 2), atol=1e-10, rtol=0)
    write(run / 'smoke.json', dict(status='passed', dual_primal_replay=True, minimum_flip_and_objective_identity=True, GPU_seconds=0))
    with np.load(sf / 'source_qwen_features.npz') as z: features = {k: unit(z[k]) for k in z.files}
    contexts = {}; refs = []; bank = {}; records = []; cached = {}
    for t in source_tasks:
        if t['split'] != 'train': continue
        x = features[t['split'] + '_V'][t['uniform']['rows']]
        c, f, raw = anchor(x); assert len(c['h']) == 25
        ref = reference_profile(c, x[25:]); ref.update(task_id=t['task_id'], split=t['split'])
        refs.append(ref); cached[t['task_id']] = (c, f, raw)
    train = sorted(r['excess'] for r in refs if r['split'] == 'train')
    k = math.ceil(.95 * (len(train) + 1)); budget = train[k - 1]
    write(run / 'source_budget_frozen.json', dict(UTC=datetime.now(timezone.utc).isoformat(), budget=budget,
        quantile=.95, finite_sample_order=k, source_training_tasks=len(train), source_excesses=refs,
        no_validation_or_target_outcome_selection=True, not_a_target_coverage_guarantee=True))
    with np.load(ss / 'scores.npz') as z:
        for t in source_tasks:
            if t['split'] != 'validation': continue
            x = features[t['split'] + '_V'][t['uniform']['rows']]
            c, f, raw = anchor(x); assert len(c['h']) == 25
            ref = reference_profile(c, x[25:]); ref.update(task_id=t['task_id'], split=t['split'])
            refs.append(ref); key = 'source__' + t['task_id']
            oldkey = t['task_id'] + '__uniform'
            arrays = diagnose(c, f[25:], z[oldkey + '__full'][25:], z[oldkey + '__teacher'][:, 25:], budget)
            for name, value in arrays.items(): bank[key + '__' + name] = value
            records.append(dict(key=key, task_id=t['task_id'], dataset='miniImageNet validation', source=True, n=25))
    write(run / 'source_reference_profiles.json', refs)
    del cached
    lookup = {t['task_id']: t for t in read(ts / 'tasks.json') if not t['source']}
    with np.load(ts / 'scores.npz') as z:
        for t in target_tasks:
            tid = t['task_id']; key = lookup[tid]['key']
            with np.load(tf / 'features' / (tid + '.npz')) as xz: x = unit(xz['V'])
            c, f, raw = anchor(x); assert len(c['h']) == 25
            arrays = diagnose(c, f[25:], z[key + '__joint'], z[key + '__heads'], budget)
            for name, value in arrays.items(): bank[key + '__' + name] = value
            for name, value in c.items(): contexts[tid + '__' + name] = value
            records.append(dict(key=key, task_id=tid, dataset=t['dataset'], source=False, n=75))
    np.savez_compressed(run / 'predictions.npz', **bank); np.savez_compressed(run / 'target_contexts.npz', **contexts)
    write(run / 'tasks.json', records)
    write(run / 'predictions_frozen_before_outcomes.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
        predictions_sha256=sha(run / 'predictions.npz'), contexts_sha256=sha(run / 'target_contexts.npz'),
        tasks_sha256=sha(run / 'tasks.json'), budget_sha256=sha(run / 'source_budget_frozen.json'),
        source_profiles_sha256=sha(run / 'source_reference_profiles.json'),
        source_full_readout_fits=448, target_full_readout_fits=80, GPU_seconds=0, new_neural_fits=0, new_visual_forwards=0,
        CPU_seconds=time.monotonic() - begin, peak_host_RSS_bytes=hwm()))
    assert hwm() < cfg['budget']['host_memory_MiB'] * 1024 ** 2
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(dict(run=str(run.relative_to(ROOT)), source_budget=budget, full_readout_fits=528, CPU_seconds=time.monotonic()-begin))


def sum_rows(rows):
    out = dict(n=sum(r['n'] for r in rows), policies={}, states={}, unanimous={})
    for name in POLICIES + ['random_expected']:
        out['policies'][name] = {k: sum(r['policies'][name][k] for r in rows) for k in rows[0]['policies'][name]}
    for state in STATES:
        out['states'][state] = {k: sum(r['states'][state][k] for r in rows) for k in ['n', 'helpful', 'harmful', 'both_wrong']}
    out['unanimous'] = {k: sum(r['unanimous'][k] for r in rows) for k in rows[0]['unanimous']}
    out['anchor_all_correct_tasks'] = sum(r['anchor_all_correct'] for r in rows)
    return out


def analyze(run):
    begin = time.monotonic(); reg = read(run / 'registration.json'); cfg = reg['config']; timer(cfg['budget']['CPU_analysis_seconds'])
    marker = read(run / 'predictions_frozen_before_outcomes.json')
    for n, field in [('predictions.npz', 'predictions_sha256'), ('tasks.json', 'tasks_sha256'), ('target_contexts.npz', 'contexts_sha256'), ('source_budget_frozen.json', 'budget_sha256'), ('source_reference_profiles.json','source_profiles_sha256')]:
        assert sha(run / n) == marker[field]
    rows = []
    with np.load(run / 'predictions.npz') as z:
        for t in read(run / 'tasks.json'):
            key = t['key']; p = z[key + '__predictions']; y = np.repeat(np.arange(5), t['n'] // 5)
            base = p[:, 0] == y; fused = p[:, 1] == y; changed = p[:, 0] != p[:, 1]
            helpful = ~base & fused; harmful = base & ~fused; both = changed & ~base & ~fused
            unanimous = z[key + '__unanimous']; state = z[key + '__state']
            rr = dict(**t, policies={}, states={}, unanimous={}, anchor_all_correct=bool(z[key + '__anchor_all_correct']))
            for j, name in enumerate(POLICIES):
                correct = p[:, j] == y; rejected = changed & (p[:, j] == p[:, 0])
                rr['policies'][name] = dict(correct=int(correct.sum()), rejected=int(rejected.sum()),
                    rescues=int((~base & correct).sum()), breaks=int((base & ~correct).sum()),
                    avoided_harmful=int((harmful & rejected).sum()), lost_helpful=int((helpful & rejected).sum()))
            count = rr['policies']['challenger_reject']['rejected']; denom = int(changed.sum()); ratio = count / denom if denom else 0
            rr['policies']['random_expected'] = dict(correct=float(fused.sum() + ratio * (harmful.sum() - helpful.sum())),
                rejected=count, rescues=float(helpful.sum() * (1-ratio)), breaks=float(harmful.sum() * (1-ratio)),
                avoided_harmful=float(harmful.sum() * ratio), lost_helpful=float(helpful.sum() * ratio))
            for j, name in enumerate(STATES):
                mask = state == j
                rr['states'][name] = dict(n=int(mask.sum()), helpful=int((mask & helpful).sum()), harmful=int((mask & harmful).sum()), both_wrong=int((mask & both).sum()))
            rr['unanimous'] = dict(changes=int(unanimous.sum()), helpful=int((unanimous & helpful).sum()), harmful=int((unanimous & harmful).sum()), both_wrong=int((unanimous & both).sum()),
                challenged=int((unanimous & np.isin(state, [2, 3])).sum()),
                new_witness_helpful=int((unanimous & helpful & (state == 3)).sum()), new_witness_harmful=int((unanimous & harmful & (state == 3)).sum()),
                certified_harmful=int((unanimous & harmful & (state == 4)).sum()))
            rows.append(rr)
    aggregate = {}
    for d in ['miniImageNet validation'] + cfg['datasets'] + ['target_all']:
        selected = [r for r in rows if (not r['source'] if d == 'target_all' else r['dataset'] == d)]
        aggregate[d] = sum_rows(selected)
    assert aggregate['target_all']['policies']['native']['correct'] == 3964
    assert aggregate['target_all']['policies']['fusion']['correct'] == 4090
    # Extra target B labels diagnose family inclusion only, after all predictions froze.
    extras = []; er = ROOT / cfg['extra_reference_run']; et = ROOT / cfg['extra_assignment_run']
    with np.load(er / 'complete_features.npz') as zz: ev = unit(zz['V'])
    lookup = dict(zip(read(er / 'inventory.json')['wanted_keys'], ev))
    with np.load(run / 'target_contexts.npz') as z:
        for t in read(et / 'tasks.json'):
            tid = t['task_id']; c = {n: z[tid + '__' + n] for n in ['mu', 'scale', 'basis', 'h', 'theta', 'fa']}
            ref = np.stack([lookup[k] for k in t['image_keys'][25:50]])
            row = reference_profile(c, ref); row.update(task_id=tid, dataset=t['dataset']); extras.append(row)
    budget = read(run / 'source_budget_frozen.json')['budget']
    profiles = read(run / 'source_reference_profiles.json')
    coverage = {}
    for name, selected in [('source_train', [r for r in profiles if r['split']=='train']), ('source_validation', [r for r in profiles if r['split']=='validation']), ('target_extra_B', extras)]:
        coverage[name] = dict(n=len(selected), ellipsoid_included=sum(r['excess'] <= budget for r in selected),
            support_labels_all_fit=sum(r['projected_reference_A_all_correct'] for r in selected),
            intersection=sum(r['excess'] <= budget and r['projected_reference_A_all_correct'] for r in selected),
            excess_quantiles=np.quantile([r['excess'] for r in selected], [0,.25,.5,.75,1]).tolist())
    statistics = {}
    for d in cfg['datasets'] + ['target_all']:
        rr = sorted([r for r in rows if not r['source'] and (d=='target_all' or r['dataset']==d)], key=lambda r:(cfg['datasets'].index(r['dataset']),r['task_id']))
        rng = np.random.default_rng(cfg['statistics']['seed']); B = cfg['statistics']['bootstrap_draws']
        draws = np.concatenate([rng.integers(g*20,(g+1)*20,(B,20)) for g in range(4)],axis=1) if d=='target_all' else rng.integers(0,20,(B,20))
        val = np.array([[r['policies']['challenger_reject']['correct'] - r['policies'][name]['correct'] for name in ['fusion','margin_matched','normalized_margin_matched']] for r in rr])
        tail = cfg['statistics']['family_alpha'] / 6
        statistics[d] = {name: dict(mean_pp=float(val[:,j].mean()*100/75),family_adjusted_descriptive_CI_pp=np.quantile(val[draws].mean(1)[:,j]*100/75,[tail,1-tail]).tolist())
            for j,name in enumerate(['challenger_minus_fusion','challenger_minus_margin_matched','challenger_minus_normalized_margin_matched'])}
    write(run / 'extra_reference_profiles.json', dict(profiles=extras, no_predictions_changed=True, extra_labels_diagnostic_only=True))
    write(run / 'summary.json', dict(status='completed_pending_audit', aggregate=aggregate, episodes=rows,
        source_budget=budget, reference_coverage=coverage, statistics=statistics,
        resources=dict(CPU_analysis_seconds=time.monotonic()-begin, GPU_seconds=0, total_formal_full_readout_fits=536, new_neural_fits=0, new_visual_forwards=0),
        old_development=True, teacher_at_query=True, single_student_gain=False, target_query_label_fitting=False,
        command=[sys.executable,*sys.argv], goal_complete=False, new_method_claim=False))
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(target=aggregate['target_all'], reference_coverage=coverage, statistics=statistics['target_all']))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','analyze']);p.add_argument('--run');a=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    try:
        if a.stage=='prepare':prepare()
        else:
            ACTIVE_RUN=ROOT/a.run
            analyze(ACTIVE_RUN)
    except BaseException as e:
        if ACTIVE_RUN is not None:write(ACTIVE_RUN/'technical_failure.json',dict(type=type(e).__name__,message=str(e),stage=a.stage,GPU_seconds=0))
        raise
