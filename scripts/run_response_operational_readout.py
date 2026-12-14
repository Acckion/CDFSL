"""Audit the exact selected-pair comparison without another model fit."""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

from run_response_order_compatibility import read, write, sha, prob, timer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/response_operational_readout.json'


def smoke():
    teacher = np.array([[.4, .1, .2, .2, .1], [.5, .1, .1, .2, .1]])
    student = np.array([[.08, .02, .3, .3, .3], [.1, .02, .3, .3, .28]])
    pairgap = lambda p: p[1, 0] / p[1, :2].sum() - p[0, 0] / p[0, :2].sum()
    assert abs(pairgap(teacher) - pairgap(student)) < 1e-15
    full_error = float(np.mean(((teacher[1] - teacher[0]) - (student[1] - student[0])) ** 2))
    assert full_error > 0
    constant_error = float(np.mean((.05 - np.array([.1, .01, -.02])) ** 2))
    assert constant_error > 0
    return dict(status='passed',equal_operational_contrast_despite_full_response_error=full_error,
                always_positive_sign_agreement=2 / 3,constant_predictor_MSE=constant_error)


def prepare():
    begin = time.monotonic(); cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''; timer(cfg['budget']['CPU_seconds'])
    parent = ROOT / cfg['input_audit']; old = read(parent / 'registration.json'); summary = read(parent / 'summary.json')
    assert summary['status'] == 'completed_arithmetic_audited' and summary['audit']['status'] == 'passed'
    assert sha(parent / 'episodes.json') == summary['episodes_sha256']
    assert sha(parent / 'registration.json') == summary['registration_sha256']
    pins = dict(old['parent_hashes'])
    for p, h in pins.items(): assert sha(p) == h
    for p in [parent / n for n in ['registration.json', 'summary.json', 'episodes.json', 'inputs.json']]: pins[str(p)] = sha(p)
    for p in [CONFIG, Path(__file__), ROOT / 'scripts/run_response_order_compatibility.py', ROOT / cfg['literature']]: pins[str(p)] = sha(p)
    inputs = read(parent / 'inputs.json'); assert len(inputs) == 64
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_response_operational_readout')
    run.mkdir(); shutil.copyfile(__file__, run / 'source.py'); shutil.copyfile(CONFIG, run / 'config.json')
    write(run / 'inputs.json', inputs); write(run / 'CPU_smoke.json', smoke())
    reg = dict(status='registered_before_analysis',config=cfg,parent_hashes=pins,source_sha256=sha(__file__),
        inputs_sha256=sha(run / 'inputs.json'),CPU_prepare_seconds=time.monotonic() - begin,
        registered_UTC=datetime.now(timezone.utc).isoformat(),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,command=[sys.executable,*sys.argv],
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    write(run / 'registration.json', reg); signal.setitimer(signal.ITIMER_REAL, 0)
    print(str(run.relative_to(ROOT)), flush=True)


def analyze(run):
    begin = time.monotonic(); reg = read(run / 'registration.json'); cfg = reg['config']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''; timer(cfg['budget']['CPU_seconds'] - reg['CPU_prepare_seconds'])
    assert sha(__file__) == sha(run / 'source.py') == reg['source_sha256']
    assert sha(CONFIG) == sha(run / 'config.json') == reg['parent_hashes'][str(CONFIG)]
    assert sha(run / 'inputs.json') == reg['inputs_sha256']
    for p, h in reg['parent_hashes'].items(): assert sha(p) == h
    prior = {e['task_id']: e for e in read(ROOT / cfg['input_audit'] / 'episodes.json')}
    episodes = []; scalar_checks = 0; max_decomposition_error = 0.; unseen = 0
    for item in read(run / 'inputs.json'):
        with np.load(item['teacher']) as t:
            tz = t['changed']; qv = prob(tz); original = t['original']; pair = t['pair']; direction = t['direction']
        pref = np.where(direction > 0, pair[:, 0], pair[:, 1]); opp = np.where(direction > 0, pair[:, 1], pair[:, 0])
        idx = np.arange(100)
        a = np.take_along_axis(qv, pref[None, :, None, None], axis=-1)[..., 0]
        b = np.take_along_axis(qv, opp[None, :, None, None], axis=-1)[..., 0]
        tc = (a / (a + b))[:, :, 1] - (a / (a + b))[:, :, 0]
        own = tc[np.arange(25) % 5, np.arange(25)]; tq = tc[:, 25:]; tmean = tq.mean(0); tvar = tq.var(0)
        np.testing.assert_allclose(own, prior[item['task_id']]['teacher_contrast'], atol=1e-15, rtol=0)
        for f in range(5):
            for i in range(100):
                v = [1 / (1 + math.exp(-float(tz[f,i,j,pref[i]] - tz[f,i,j,opp[i]]))) for j in range(2)]
                assert abs(v[1] - v[0] - tc[f,i]) < 1e-14; scalar_checks += 1
        key = list(zip(pref.tolist(), opp.tolist())); means = {}
        for k in set(key[:25]): means[k] = float(np.mean([own[i] for i in range(25) if key[i] == k]))
        references = {'zero':np.zeros(75), 'episode_mean':np.full(75, own.mean()),
                      'pair_mean':np.array([means.get(k, float(own.mean())) for k in key[25:]])}
        n_unseen = sum(k not in means for k in key[25:]); unseen += n_unseen
        with np.load(item['outputs']['native']) as z: native = z['original'].argmax(1)
        truth = np.r_[np.arange(25) // 5, np.arange(75) // 15]
        correct = (native[25:] == truth[25:]) & (original[:,25:].argmax(2) == truth[None,25:]).all(0)
        masks = {'all_query':np.ones(75, bool), 'correct_query':correct}
        strong = abs(tmean) >= .005
        predictions = dict(references); support = {}
        for c, path in item['outputs'].items():
            with np.load(path) as z: logits = z['changed'].astype(float)
            p = prob(logits); aa = p[idx,:,pref]; bb = p[idx,:,opp]
            sc = (aa / (aa + bb))[:,1] - (aa / (aa + bb))[:,0]
            for i in range(100):
                vv = [1 / (1 + math.exp(-float(logits[i,j,pref[i]] - logits[i,j,opp[i]]))) for j in range(2)]
                assert abs(vv[1] - vv[0] - sc[i]) < 1e-14; scalar_checks += 1
            predictions[c] = sc[25:]
            support[c] = dict(n=25,MSE=float(np.mean((sc[:25] - own) ** 2)),zero_MSE=float(np.mean(own ** 2)))
        values = {}
        for c, pred in predictions.items():
            error = ((pred[None] - tq) ** 2).mean(0); mean_error = (pred - tmean) ** 2
            de = float(abs(error - mean_error - tvar).max()); max_decomposition_error = max(max_decomposition_error, de); assert de < 1e-14
            agreement = ((pred[None] * tq > 0) & (abs(pred[None]) > 1e-12) & (abs(tq) > 1e-12)).mean(0)
            values[c] = {g:dict(error_sum=float(error[m].sum()),mean_error_sum=float(mean_error[m].sum()),
                contrast_sum=float(pred[m].sum()),strong_agreement_sum=float(agreement[m & strong].sum())) for g, m in masks.items()}
        positive = (tq > 1e-12).mean(0)
        episodes.append(dict(**{k:item[k] for k in ['task_id','dataset','episode_id','in_finite16']},
            unseen_query_pairs=n_unseen,teacher_support_mean=float(own.mean()),support_training_fit=support,
            groups={g:dict(n=int(m.sum()),strong_n=int((m & strong).sum()),variance_sum=float(tvar[m].sum()),
                teacher_contrast_sum=float(tmean[m].sum()),always_positive_agreement_sum=float(positive[m & strong].sum())) for g,m in masks.items()},metrics=values))
    assert unseen == 839 and sum(e['groups']['correct_query']['n'] for e in episodes) == 2242
    cohorts = {}
    for cohort, n, conditions in [('replication64',16,['native','RAW_full','response']),('finite16',4,['native','RAW_full','response','common_reference','probability_normmatched'])]:
        ep = [e for e in episodes if cohort == 'replication64' or e['in_finite16']]; assert len(ep) == 4*n
        draws = np.random.default_rng(84398).integers(n,size=(8000,4,n))
        def matrix(get): return np.array([[get(e) for e in ep if e['dataset'] == d] for d in cfg['datasets']])
        def stats(a, b):
            totals = b.sum(1); points = [float(a[i].sum()/totals[i]) if totals[i]>0 else None for i in range(4)]
            den = np.stack([b[i,draws[:,i]].sum(1) for i in range(4)]); invalid = int((den<=0).any(0).sum()); ci = None
            if invalid == 0:
                boot = np.stack([a[i,draws[:,i]].sum(1)/den[i] for i in range(4)]).mean(0)
                scalar = sum(sum(a[i,draws[:,i,j]] for j in range(n))/den[i] for i in range(4))/4
                np.testing.assert_allclose(boot,scalar,atol=1e-12,rtol=0); ci = np.quantile(boot,[.025,.975]).tolist()
            return dict(mean=float(np.mean(points)) if all(v is not None for v in points) else None,CI95=ci,
                        by_dataset=dict(zip(cfg['datasets'],points)),invalid_bootstrap_draws=invalid)
        out = {}
        for g in ['all_query','correct_query']:
            count = matrix(lambda e:e['groups'][g]['n']); strong_count = matrix(lambda e:e['groups'][g]['strong_n'])
            arrays = {c:{k:matrix(lambda e:e['metrics'][c][g][k]) for k in ['error_sum','mean_error_sum','contrast_sum','strong_agreement_sum']} for c in ['zero','episode_mean','pair_mean',*conditions]}
            metrics = {}
            for c, a in arrays.items():
                metrics[c] = dict(MSE=stats(a['error_sum'],count),mean_target_MSE=stats(a['mean_error_sum'],count),
                    mean_contrast=stats(a['contrast_sum'],count),strong_order_agreement=stats(a['strong_agreement_sum'],strong_count),
                    gain_over_zero=stats(arrays['zero']['error_sum']-a['error_sum'],count),
                    gain_over_episode_mean=stats(arrays['episode_mean']['error_sum']-a['error_sum'],count),
                    gain_over_pair_mean=stats(arrays['pair_mean']['error_sum']-a['error_sum'],count))
            out[g] = dict(n=int(count.sum()),strong_n=int(strong_count.sum()),by_dataset_n=dict(zip(cfg['datasets'],count.sum(1).astype(int).tolist())),
                teacher_fold_variance=stats(matrix(lambda e:e['groups'][g]['variance_sum']),count),
                teacher_mean_contrast=stats(matrix(lambda e:e['groups'][g]['teacher_contrast_sum']),count),
                always_positive_order_agreement=stats(matrix(lambda e:e['groups'][g]['always_positive_agreement_sum']),strong_count),metrics=metrics)
        cohorts[cohort] = out
    for p, h in reg['parent_hashes'].items(): assert sha(p) == h
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; assert peak < cfg['budget']['host_GiB']*1024**3
    write(run / 'episodes.json', episodes)
    out = dict(status='completed_arithmetic_audited',config=cfg,cohorts=cohorts,registration_sha256=sha(run/'registration.json'),episodes_sha256=sha(run/'episodes.json'),
        audit=dict(status='passed',scalar_pair_probability_checks=scalar_checks,teacher_support_contrasts_reproduced=1600,
            variance_decomposition_maximum_error=max_decomposition_error,unseen_canonical_query_pair_count=unseen,
            primary_means_use_support_only=True,scalar_bootstraps_verified=True,scope='Cached operational teacher comparison,not semantic truth,neural repair or classifier accuracy.'),
        resources=dict(CPU_prepare_seconds=reg['CPU_prepare_seconds'],CPU_analysis_seconds=time.monotonic()-begin,peak_host_RSS_bytes=peak,GPU_seconds=0,new_neural_fits=0),command=[sys.executable,*sys.argv])
    write(run/'summary.json',out); signal.setitimer(signal.ITIMER_REAL,0)
    main = cohorts['replication64']['all_query']
    print_json = dict(status=out['status'],primary=main['metrics']['response']['gain_over_episode_mean'],
        model_MSE={k:main['metrics'][k]['MSE']['mean'] for k in main['metrics']},
        strong_order_agreement={k:main['metrics'][k]['strong_order_agreement']['mean'] for k in main['metrics']},
        always_positive_agreement=main['always_positive_order_agreement'],audit=out['audit'],resources=out['resources'])
    import json
    print(json.dumps(print_json),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:analyze(a.run.resolve())
