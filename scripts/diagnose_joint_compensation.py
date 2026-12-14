"""Predeclared CPU-only analysis of existing joint CoOp/LoRA corner logits."""
import argparse
import hashlib
import itertools
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def ce(logits, labels):
    z = logits - logits.max(axis=1, keepdims=True)
    return float(np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(z)), labels]))


def interval(v):
    v = np.asarray(v, float)
    return {'mean': float(v.mean()), 'ci95_half_width': float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, 'n_episodes': len(v)}


def design(rows, domains, scales=None):
    fields = ['cancellation', 'support_initial_ce', 'support_ce_improvement', 'support_displacement']
    if scales is None:
        scales = {}
        for d in domains:
            r = [x for x in rows if x['dataset'] == d]
            scales[d] = {}
            for k in fields + ['query_margin_gain']:
                a = np.array([x[k] for x in r])
                scales[d][k] = [float(a.mean()), float(a.std())]
    x, y = [], []
    for r in rows:
        s = scales[r['dataset']]
        x.append([float(r['dataset'] == d) for d in domains] + [(r[k] - s[k][0]) / max(s[k][1], 1e-8) for k in fields])
        y.append((r['query_margin_gain'] - s['query_margin_gain'][0]) / max(s['query_margin_gain'][1], 1e-8))
    return np.array(x), np.array(y), scales


def regress(rows, domains, boots, seed):
    x, y, scales = design(rows, domains)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    groups = {d: {e: [i for i, r in enumerate(rows) if r['dataset'] == d and r['episode'] == e]
                  for e in sorted({r['episode'] for r in rows if r['dataset'] == d})} for d in domains}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(boots):
        ids = []
        for d in domains:
            keys = list(groups[d])
            for e in rng.choice(keys, len(keys), replace=True):
                ids.extend(groups[d][int(e)])
        b = np.linalg.lstsq(x[ids], y[ids], rcond=None)[0]
        samples.append(float(b[len(domains)]))
    lo, hi = np.quantile(samples, [.025, .975])
    loo = []
    for d in domains:
        for e in groups[d]:
            ids = [i for i, r in enumerate(rows) if not (r['dataset'] == d and r['episode'] == e)]
            if ids:
                b = np.linalg.lstsq(x[ids], y[ids], rcond=None)[0]
                loo.append(float(b[len(domains)]))
    return {'cancellation_coefficient': float(beta[len(domains)]), 'bootstrap_ci95': [float(lo), float(hi)],
            'leave_one_episode_out_negative_fraction': float(np.mean(np.array(loo) < 0)),
            'rank': int(rank), 'columns': x.shape[1], 'standardization': scales,
            'controls_coefficients': dict(zip(['initial_ce', 'ce_improvement', 'displacement'], map(float, beta[len(domains)+1:]))) }


def summarize(rows, episodes, cfg, smoke):
    domains = list(cfg['datasets'])
    boots = 50 if smoke else 2000
    pooled = regress(rows, domains, boots, cfg['bootstrap_seed'])
    by_domain = {}
    for d in domains:
        rr = [r for r in rows if r['dataset'] == d]
        ee = [e for e in episodes if e['dataset'] == d]
        fit = regress(rr, [d], boots, cfg['bootstrap_seed'])
        fit['support_gain_query_harm_pair_fraction'] = float(np.mean([r['support_margin_gain'] > 0 and r['query_margin_gain'] < 0 for r in rr]))
        fit['cancellation_mean'] = float(np.mean([r['cancellation'] for r in rr]))
        fit['zero_cancellation_pairs'] = sum(r['cancellation'] < 1e-8 for r in rr)
        fit['pair_count'] = len(rr)
        fit['accuracy'] = {k: interval([e[k] for e in ee]) for k in ['joint_accuracy', 'initial_accuracy', 'additive_accuracy', 'joint_minus_additive_pp']}
        fit['joint_query_ce'] = interval([e['joint_ce'] for e in ee])
        # Within-episode ranks depend only on support cancellation, not query labels.
        contrasts = []
        for e in ee:
            er = sorted([r for r in rr if r['episode'] == e['episode']], key=lambda r: (r['cancellation'], r['pair']))
            contrasts.append(np.mean([r['query_margin_gain'] for r in er[-3:]]) - np.mean([r['query_margin_gain'] for r in er[:3]]))
        fit['top3_minus_bottom3_query_margin_gain'] = interval(contrasts)
        by_domain[d] = fit
    stable = [d for d, f in by_domain.items() if f['cancellation_coefficient'] < 0 and f['leave_one_episode_out_negative_fraction'] >= .8 and f['rank'] == f['columns']]
    harmed = [d for d, f in by_domain.items() if f['support_gain_query_harm_pair_fraction'] >= .1]
    passed = (not smoke and pooled['bootstrap_ci95'][1] < 0 and len(stable) >= 2 and len(harmed) >= 2 and pooled['rank'] == pooled['columns'])
    return {'smoke_only': smoke, 'episode_count': len(episodes), 'pair_count': len(rows), 'query_decisions': len(episodes)*75,
            'pooled': pooled, 'datasets': by_domain,
            'gate': {'passed': passed, 'stable_negative_domains': stable, 'domains_with_support_gain_query_harm': harmed,
                     'pooled_ci_excludes_zero_negative': pooled['bootstrap_ci95'][1] < 0,
                     'decision': 'intervention_permitted_by_predeclared_gate' if passed else 'do_not_launch_intervention',
                     'interpretation': 'Conditional association in reused development episodes; failed gate does not prove all joint adaptation harmless.'}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    start = time.monotonic()
    cfgpath = ROOT/'experiments/configs/joint_compensation_diagnostic.json'
    cfg = json.loads(cfgpath.read_text())
    out = ROOT/'experiments/runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ_joint_compensation')
    out.mkdir(parents=True)
    shutil.copy2(cfgpath, out/'config.json')
    shutil.copy2(__file__, out/'implementation.py')
    rows, episodes, lineage = [], [], []
    ids = cfg['smoke_episode_ids'] if args.smoke else cfg['episode_ids']
    try:
        for canonical, alias in cfg['datasets'].items():
            base = ROOT/cfg['reference_study']/f'{alias}_5shot_seed0'
            runs = [p for p in base.iterdir() if p.is_dir() and (p/'summary.json').exists()]
            assert len(runs) == 1, (canonical, runs)
            run = runs[0]
            meta = json.loads((run/'metadata.json').read_text())
            assert meta['shot'] == 5 and meta['seed'] == 0 and meta['query_labels_passed_to_model'] is False
            assert sha(Path(meta['manifest'])) == meta['manifest_sha256']
            records = {r['episode_id']: r for r in map(json.loads, (run/'episodes.jsonl').read_text().splitlines())}
            for e in ids:
                path = run/f'episode_{e:04d}_joint_logits.pt'
                raw = torch.load(path, map_location='cpu', weights_only=True)
                s = {k: v.double().numpy() for k, v in raw['corners'].items()}
                sy, qy = [raw[k].numpy().astype(int) for k in ['support_labels', 'query_labels']]
                assert all(z.shape == (100,5) and np.isfinite(z).all() for z in s.values())
                assert np.array_equal(np.bincount(sy, minlength=5), [5]*5)
                assert np.array_equal(np.bincount(qy, minlength=5), [15]*5)
                additive = s['L0'] + s['0C'] - s['00']
                inter = s['LC'] - additive
                np.testing.assert_allclose(additive, raw['additive'].numpy(), atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(inter, raw['interaction'].numpy(), atol=1e-5, rtol=1e-5)
                acc = lambda z: float(np.mean(z[25:].argmax(1) == qy)*100)
                ep = {'dataset':canonical, 'episode':e, 'joint_accuracy':acc(s['LC']), 'initial_accuracy':acc(s['00']),
                      'additive_accuracy':acc(additive), 'joint_minus_additive_pp':acc(s['LC'])-acc(additive), 'joint_ce':ce(s['LC'][25:],qy)}
                np.testing.assert_allclose(ep['joint_accuracy'], records[e]['scores']['joint']['query']['accuracy_pct'], atol=1e-5)
                episodes.append(ep)
                lineage.append({'dataset':canonical, 'episode':e, 'logits_file':str(path.relative_to(ROOT)), 'logits_sha256':sha(path),
                                'metadata_sha256':sha(run/'metadata.json'), 'manifest_sha256':meta['manifest_sha256'], 'index_sha256':meta['index_sha256'],
                                'weights_sha256':meta['weights_sha256'], 'assignments':records[e]['assignments']})
                for a,b in itertools.combinations(range(5),2):
                    sm = (sy==a)|(sy==b); qm = (qy==a)|(qy==b)
                    sign_s = np.where(sy[sm]==a,1.,-1.); sign_q = np.where(qy[qm]==a,1.,-1.)
                    ms = {k:(z[:25][sm,a]-z[:25][sm,b])*sign_s for k,z in s.items()}
                    mq = {k:(z[25:][qm,a]-z[25:][qm,b])*sign_q for k,z in s.items()}
                    da,db = ms['L0']-ms['00'], ms['0C']-ms['00']
                    den = np.mean(np.abs(da))+np.mean(np.abs(db))
                    cancel = float(1-np.mean(np.abs(da+db))/den) if den > 1e-8 else 0.
                    disp = s['LC'][:25][sm]-s['00'][:25][sm]
                    disp -= disp.mean(axis=1,keepdims=True)
                    loss = lambda m: float(np.logaddexp(0,-m).mean())
                    rows.append({'dataset':canonical, 'episode':e, 'pair':[a,b], 'cancellation':float(np.clip(cancel,0,1)),
                                 'near_zero_component_changes':bool(den<=1e-8), 'support_initial_ce':loss(ms['00']),
                                 'support_ce_improvement':loss(ms['00'])-loss(ms['LC']), 'support_displacement':float(np.sqrt(np.mean(disp**2))),
                                 'support_margin_gain':float(np.mean(ms['LC']-ms['00'])), 'query_margin_gain':float(np.mean(mq['LC']-mq['00'])),
                                 'support_interaction_margin':float(np.mean(ms['LC']-ms['L0']-ms['0C']+ms['00'])),
                                 'query_interaction_margin':float(np.mean(mq['LC']-mq['L0']-mq['0C']+mq['00']))})
        dump(out/'pairs.json',rows); dump(out/'episodes.json',episodes); dump(out/'lineage.json',lineage)
        summary = summarize(rows,episodes,cfg,args.smoke)
        summary['runtime_seconds'] = time.monotonic()-start
        dump(out/'summary.json',summary)
        dump(out/'metadata.json', {'command':sys.argv, 'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                                 'git_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
                                 'python':sys.version, 'torch':torch.__version__, 'numpy':np.__version__,
                                 'config_sha256':sha(cfgpath), 'runner_sha256':sha(__file__), 'input_count':len(lineage),
                                 'query_label_usage':'post-hoc outcomes and explanatory regression only; no deployed predictor, method tuning or checkpoint selection', 'gpu_used':False})
        (out/'git.diff').write_text(subprocess.check_output(['git','diff'],cwd=ROOT,text=True))
        (out/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
        print(json.dumps({'run_dir':str(out),'gate':summary['gate'],'pooled':{k:v for k,v in summary['pooled'].items() if k!='standardization'}}, ensure_ascii=False))
    except Exception as ex:
        dump(out/'failure.json',{'error':repr(ex),'runtime_seconds':time.monotonic()-start})
        raise


if __name__ == '__main__':
    main()
