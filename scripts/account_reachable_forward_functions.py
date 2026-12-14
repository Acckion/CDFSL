"""CPU-only accounting of already recorded, same-state support forward passes.

This describes two functions; it does not identify a causal training mechanism.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'experiments/runs/20261021T202644_972027Z_reachable_response_control'
DEST = PARENT / 'forward_function_accounting'
WINDOWS = {'initial10': [0, 10], 'middle10': [40, 50],
           'late20': [70, 80], 'final10': [90, 100]}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n')


def logp(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def register():
    assert not DEST.exists(), 'Never overwrite a previous registration.'
    selected = []
    for line in (PARENT / 'full_conditions.jsonl').read_text().splitlines():
        r = json.loads(line)
        selected.append(dict(task_id=r['task_id'], dataset=r['dataset'],
                             condition='RAW_self_reference', path=str(PARENT / r['trajectory']),
                             sha256=r['trajectory_sha256']))
    for line in (PARENT / 'replay_conditions.jsonl').read_text().splitlines():
        r = json.loads(line)
        selected.append(dict(task_id=r['task_id'], dataset=r['dataset'],
                             condition='point_only_replay', path=str(PARENT / r['trajectory']),
                             sha256=r['trajectory_sha256']))
    assert len(selected) == 6
    for r in selected:
        assert digest(r['path']) == r['sha256']
    sources = [Path(__file__), ROOT / 'scripts/response_native_anchor.py',
               ROOT / 'scripts/evidence_response_intervention.py',
               ROOT / 'clip_baseline/loralib/layers.py',
               ROOT / 'clip_baseline/coop_lora_trainer.py',
               ROOT / 'experiments/results/train_eval_gradient_20261019.json',
               ROOT / 'AGENTS.md', ROOT / 'docs/EXPERIMENT_RULES.md']
    d = dict(status='registered_before_matched_accounting',
             registered_UTC=datetime.now(timezone.utc).isoformat(),
             parent_run=str(PARENT.relative_to(ROOT)), inputs=selected,
             targets=dict(path=str(PARENT / 'targets.npz'), sha256=digest(PARENT / 'targets.npz')),
             sources={str(p.relative_to(ROOT)): digest(p) for p in sources},
             windows=WINDOWS,
             question='How different are stochastic point-training and functional auxiliary original-image predictions on exactly the same S images and pre-update parameter state?',
             pairing='First10 auxiliary S rows matched to inverse support_permutation at the same step;point.backward occurs before auxiliary forwards,but optimizer.step occurs only afterward.',
             metrics=['Mixture point-target KL for training and functional passes,plus paired excess.',
                      'Probability total variation,class-centered logit RMS and top1 disagreement.',
                      'All100steps plus four fixed windows;task-level descriptive means only.'],
             target='Unchanged .5 onehot support label +.5 point_q;only25 support labels.',
             exclusions='No E predictions,query truth,new images,new forward pass,backward pass,fit or GPU.',
             interpretation='A measurable gap describes simultaneous optimization of different functions;it does not identify dropout,attention,rounding orbatchsize as a unique cause. A gap does not demonstrate causal jointfit failure. Small gaps weaken a large output-level discrepancy explanation only on observed support passes. Prior20261019 gradient gate cannot broadly refute this explanation or justify removing regularization.',
             controls='Two already completed point-only exact path replays,reported separately;no invented missing domains.',
             resources=dict(CPU_seconds_cap=120, CPU_threads=2, host_memory_GiB_cap=2,
                            GPU_seconds=0, new_fits=0),
             environment=dict(python=platform.python_version(), numpy=np.__version__,
                              CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES')),
             new_method_claim=False, goal_complete=False)
    DEST.mkdir()
    write(DEST / 'registration.json', d)
    print(json.dumps(dict(status=d['status'], path=str(DEST / 'registration.json'))))


def analyze():
    begin = time.monotonic()
    reg = read(DEST / 'registration.json')
    assert not (DEST / 'summary.json').exists(), 'Never overwrite observations.'
    assert reg['windows'] == WINDOWS
    for p, h in reg['sources'].items():
        assert digest(ROOT / p) == h
    assert digest(reg['targets']['path']) == reg['targets']['sha256']
    targets = np.load(reg['targets']['path'])
    results = []
    paired_rows = 0
    max_kl_identity_error = 0.
    for item in reg['inputs']:
        assert digest(item['path']) == item['sha256']
        trace = read(item['path'])['trajectory']
        assert len(trace) == 100
        q = .5 * np.eye(5)[np.arange(25) // 5] + .5 * targets[item['task_id'] + '__point_q']
        assert q.shape == (25, 5) and (q > 0).all()
        rows = []
        for step, r in enumerate(trace):
            assert r['step'] == step and r['auxiliary_RNG_unchanged']
            order = np.asarray(r['support_permutation'])
            assert np.array_equal(np.sort(order), np.arange(25))
            ids = np.asarray(r['auxiliary_indices'][:10])
            assert ((ids >= 0) & (ids < 25)).all()
            train = np.asarray(r['training_logits'], dtype=np.float64)[np.argsort(order)][ids]
            auxiliary = np.asarray(r['auxiliary_logits'], dtype=np.float64)[:10, 0]
            assert train.shape == auxiliary.shape == (10, 5)
            assert np.isfinite(train).all() and np.isfinite(auxiliary).all()
            lt, la = logp(train), logp(auxiliary)
            qt = q[ids]
            kt = (qt * (np.log(qt) - lt)).sum(1)
            ka = (qt * (np.log(qt) - la)).sum(1)
            # Independent entropy-free paired identity, checked before summaries.
            direct = (qt * (lt - la)).sum(1)
            err = float(np.abs((ka - kt) - direct).max())
            assert err < 1e-12
            max_kl_identity_error = max(max_kl_identity_error, err)
            gap = auxiliary - train
            centered = gap - gap.mean(1, keepdims=True)
            rows.append(dict(step=step, train_point_KL=float(kt.mean()),
                             functional_point_KL=float(ka.mean()),
                             functional_minus_train_KL=float((ka - kt).mean()),
                             probability_TV=float((.5 * np.abs(np.exp(la)-np.exp(lt)).sum(1)).mean()),
                             centered_logit_RMS=float(np.sqrt(np.mean(centered**2))),
                             top1_disagreement=float(np.mean(train.argmax(1) != auxiliary.argmax(1)))))
            paired_rows += len(ids)
        metrics = list(rows[0]); metrics.remove('step')
        means = lambda subset: {k: float(np.mean([r[k] for r in subset])) for k in metrics}
        windows = {k: means(rows[a:b]) for k, (a, b) in WINDOWS.items()}
        results.append(dict(task_id=item['task_id'], dataset=item['dataset'],
                            condition=item['condition'], all100=means(rows), windows=windows))
        write(DEST / (item['task_id'] + '_' + item['condition'] + '_steps.json'), rows)
    seconds = time.monotonic() - begin
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert seconds < 120 and rss < 2 * 1024**3
    d = dict(status='completed_audited_pending_interpretation',
             registration_sha256=digest(DEST / 'registration.json'), results=results,
             audit=dict(trajectories=6, steps=600, same_image_state_pairs=paired_rows,
                        permutation_alignment_checked=True,
                        max_paired_KL_identity_error=max_kl_identity_error,
                        input_hashes_verified=True),
             resources=dict(CPU_seconds=seconds, peak_host_RSS_bytes=rss, GPU_seconds=0,
                            new_fits=0, new_forwards=0),
             scope=reg['interpretation'], no_E_classification=True,
             new_method_claim=False, goal_complete=False)
    write(DEST / 'summary.json', d)
    print(json.dumps(d, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['register', 'analyze'])
    args = p.parse_args()
    (register if args.stage == 'register' else analyze)()
