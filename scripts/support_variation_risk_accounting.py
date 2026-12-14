"""Cache-only mean-risk/variation accounting; no teacher or neural forward pass."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/support_variation_risk_accounting.json'
METRICS = ['single_NLL', 'mean_NLL', 'nll_variation_penalty',
           'single_Brier', 'mean_Brier', 'brier_variation_penalty',
           'single_accuracy_percent', 'mean_accuracy_percent',
           'classification_variation_cost_pp', 'prediction_disagreement_percent']


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(p, value):
    with p.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def alarm(seconds):
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU accounting cap')))
    signal.setitimer(signal.ITIMER_REAL, seconds)


def pins(cfg):
    parent, ev = ROOT / cfg['parent_run'], ROOT / cfg['evaluation_run']
    return [CONFIG, Path(__file__).resolve(), ROOT / cfg['literature'],
            parent / 'registration.json', parent / 'completed_research_unit_receipt.json',
            parent / 'response.json', parent / 'independent_response_arrays.npz',
            ev / 'image_bootstrap_draws.npz']


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    cfg = read(CONFIG)
    pa = np.array([[[[.9,.025,.025,.025,.025]]]])
    pc = np.array([[[[.5,.125,.125,.125,.125]]]])
    numerical = metrics(np.log(pa), np.log(pc), np.array([[0]]))
    assert abs(numerical[...,0].item() + np.log(.45)/2) < 1e-12
    assert abs(numerical[...,1].item() + np.log(.7)) < 1e-12
    aa = np.array([[[[.4,.35,.1,.1,.05]]]])
    ac = np.array([[[[.01,.9,.03,.03,.03]]]])
    negative_cost = metrics(np.log(aa),np.log(ac),np.array([[0]]))[...,8].item()
    assert negative_cost == -50
    now = datetime.now(timezone.utc)
    run = ROOT / 'experiments/runs' / (now.strftime('%Y%m%dT%H%M%S_%fZ') + '_support_variation_risk_accounting')
    run.mkdir()
    parent = ROOT / cfg['parent_run']
    assert read(parent / 'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    response = read(parent / 'response.json')
    assert response['arrays_sha256'] == sha(parent / 'independent_response_arrays.npz')
    commands = [[sys.executable, str(Path(__file__).resolve()), phase, '--run', str(run)]
                for phase in ['compute', 'audit']]
    d = dict(status='registered_before_new_accounting', UTC=now.isoformat(), config=cfg,
             input_and_code_sha256={str(p.relative_to(ROOT)): sha(p) for p in pins(cfg)},
             commands=commands, config_sha256=sha(CONFIG),
             numerical_smoke=dict(status='passed', NLL_identity=True, Brier_identity=True, negative_zero_one_variation_cost_example_pp=negative_cost),
             environment=dict(python=sys.version, numpy=np.__version__, platform=platform.platform(),
                              CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                              CPU_threads={k: os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']}),
             git_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
             new_fits=0, GPU_seconds=0, independent_confirmation=False, goal_complete=False)
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'], cwd=ROOT))
    d['tracked_dirty_diff_sha256'] = sha(run / 'tracked_dirty.diff')
    save(run / 'registration.json', d)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=d['status'])), flush=True)


def check(run):
    d = read(run / 'registration.json')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    for p, h in d['input_and_code_sha256'].items():
        assert sha(ROOT / p) == h, p
    return d


def logsoftmax(s):
    c = s - s.max(-1, keepdims=True)
    return c - np.log(np.exp(c).sum(-1, keepdims=True))


def blocks(z, split, gain):
    # First five entries are student banks, last one the existing teacher.
    la = logsoftmax(gain * z[split + '_sA'])
    lc = logsoftmax(gain * z[split + '_sC'])
    la = np.concatenate([la, np.log(z[split + '_qA'])[None]])
    lc = np.concatenate([lc, np.log(z[split + '_qC'])[None]])
    assert np.isfinite(la).all() and np.isfinite(lc).all()
    np.testing.assert_allclose(np.exp(la).sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.exp(lc).sum(-1), 1, atol=1e-12, rtol=0)
    return la, lc


def metrics(la, lc, y):
    index = np.broadcast_to(y, la.shape[:-1])[..., None]
    ya = np.take_along_axis(la, index, -1)[..., 0]
    yc = np.take_along_axis(lc, index, -1)[..., 0]
    lm = np.logaddexp(la, lc) - np.log(2.)
    ym = np.take_along_axis(lm, index, -1)[..., 0]
    pa, pc = np.exp(la), np.exp(lc)
    pm = (pa + pc) / 2
    truth = np.eye(5)[y]
    single_nll, mean_nll = -(ya + yc) / 2, -ym
    single_br = (((pa - truth)**2).sum(-1) + ((pc - truth)**2).sum(-1)) / 2
    mean_br = ((pm - truth)**2).sum(-1)
    variance_br = ((pa - pc)**2).sum(-1) / 4
    ca, cc = la.argmax(-1) == y, lc.argmax(-1) == y
    single_acc = (ca.astype(float) + cc.astype(float)) * 50
    mean_acc = (lm.argmax(-1) == y).astype(float) * 100
    out = np.stack([single_nll, mean_nll, single_nll - mean_nll,
                    single_br, mean_br, variance_br, single_acc, mean_acc,
                    mean_acc - single_acc, (la.argmax(-1) != lc.argmax(-1)) * 100.], -1)
    assert out[..., 2].min() > -1e-12 and out[..., 5].min() >= 0
    np.testing.assert_allclose(out[..., 0], out[..., 1] + out[..., 2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(out[..., 3], out[..., 4] + out[..., 5], atol=1e-12, rtol=0)
    np.testing.assert_allclose(out[..., 6], out[..., 7] - out[..., 8], atol=1e-12, rtol=0)
    return out


def compute(run):
    begin = time.monotonic()
    reg = check(run); cfg = reg['config']; alarm(cfg['budget']['CPU_compute_seconds'])
    parent, ev = ROOT / cfg['parent_run'], ROOT / cfg['evaluation_run']
    response = read(parent / 'response.json'); names = response['names'] + ['Qwen_teacher']
    summary, packed = {}, {}
    with np.load(parent / 'independent_response_arrays.npz') as z:
        for split in ['source','validation']:
            la, lc = blocks(z, split, cfg['gain'])
            y = np.broadcast_to(np.arange(5).repeat(5), (512,25)) if split == 'source' else np.broadcast_to(z['validation_focal_local'][:,None], (192,224))
            values = metrics(la, lc, y)
            summary[split] = {n: dict(zip(METRICS, values[j].mean((0,1)).tolist())) for j,n in enumerate(names)}
            # Save every existing query-context contribution, not only means.
            packed[split + '_metrics'] = values
            if split == 'validation':
                cl = z['validation_focal_class']
                per_image = np.zeros((16,224,len(names),len(METRICS)))
                np.add.at(per_image, cl, values.transpose(1,2,0,3))
                assert np.bincount(cl,minlength=16).tolist() == [12]*16
                packed['per_image_sum'] = per_image
                packed['focal_class'] = cl
    np.savez_compressed(run / 'contributions.npz', **packed)
    with np.load(ev / 'image_bootstrap_draws.npz') as z:
        draws = z['draws']
    comparisons = {}
    for key,(left,right) in cfg['contrasts'].items():
        delta = per_image[:,:,names.index(left)] - per_image[:,:,names.index(right)]
        boot = np.zeros((4000,len(METRICS)))
        for cl in range(16):
            boot += delta[cl][draws[cl]].sum(1) / 43008
        means = delta.sum((0,1)) / 43008
        intervals = np.quantile(boot,[.025,.975],axis=0)
        comparisons[key] = {m: dict(mean=float(means[j]), conditional_image_CI95=intervals[:,j].tolist()) for j,m in enumerate(METRICS)}
    table = ['split\tcondition\t'+'\t'.join(METRICS)]
    for split,rows in summary.items():
        for name,row in rows.items():
            table.append('\t'.join(map(str,[split,name,*[row[m] for m in METRICS]])))
    (run / 'summary.tsv').write_text('\n'.join(table)+'\n')
    resources = dict(CPU_seconds=time.monotonic()-begin, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, GPU_seconds=0, new_fits=0)
    assert resources['peak_RSS_bytes'] <= cfg['budget']['host_RSS_GiB']*1024**3
    save(run / 'analysis.json', dict(status='completed_cache_only_risk_accounting', UTC=datetime.now(timezone.utc).isoformat(),
        names=names, metrics=METRICS, summary=summary, comparisons=comparisons, primary=cfg['primary'],
        contributions_sha256=sha(run/'contributions.npz'), summary_table_sha256=sha(run/'summary.tsv'),
        resources=resources, independent_confirmation=False, causal_mediation=False, goal_complete=False))
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status='completed_cache_only_risk_accounting', comparisons=comparisons,resources=resources)),flush=True)


def audit(run):
    begin=time.monotonic();reg=check(run);cfg=reg['config'];alarm(cfg['budget']['CPU_audit_seconds'])
    a=read(run/'analysis.json');parent=ROOT/cfg['parent_run'];ev=ROOT/cfg['evaluation_run']
    assert sha(run/'contributions.npz')==a['contributions_sha256']
    assert sha(run/'summary.tsv')==a['summary_table_sha256']
    errors=[]; rows_checked=0
    with np.load(parent/'independent_response_arrays.npz') as z, np.load(run/'contributions.npz') as c:
        for split in ['source','validation']:
            y=np.broadcast_to(np.arange(5).repeat(5),(512,25)) if split=='source' else np.broadcast_to(z['validation_focal_local'][:,None],(192,224))
            saved=c[split+'_metrics']
            for j,n in enumerate(a['names']):
                if n=='Qwen_teacher':
                    pa,pc=z[split+'_qA'],z[split+'_qC']
                else:
                    qa,qc=[cfg['gain']*z[split+'_'+k][j] for k in ['sA','sC']]
                    ea,ec=np.exp(qa-qa.max(-1,keepdims=True)),np.exp(qc-qc.max(-1,keepdims=True))
                    pa,pc=ea/ea.sum(-1,keepdims=True),ec/ec.sum(-1,keepdims=True)
                assert pa.min()>1e-150 and pc.min()>1e-150
                pya=np.take_along_axis(pa,y[...,None],-1)[...,0];pyc=np.take_along_axis(pc,y[...,None],-1)[...,0]
                pm=(pa+pc)*.5
                oracle=np.eye(5)[y]
                single_nll=-np.log(pya*pyc)*.5
                mean_nll=-np.log((pya+pyc)*.5)
                gap=np.log((pya+pyc)/(2*np.sqrt(pya*pyc)))
                # Independent class-wise Brier calculation and residual variance.
                ba=sum(((pa[...,k]-oracle[...,k])**2+(pc[...,k]-oracle[...,k])**2)*.5 for k in range(5))
                bm=sum((pm[...,k]-oracle[...,k])**2 for k in range(5))
                bv=ba-bm
                ca,cc=pa.argmax(-1)==y,pc.argmax(-1)==y
                cm=pm.argmax(-1)==y
                single_acc=(ca.astype(float)+cc.astype(float))*50
                expected=np.stack([single_nll,mean_nll,gap,ba,bm,bv,single_acc,cm*100.,cm*100.-single_acc,(pa.argmax(-1)!=pc.argmax(-1))*100.],-1)
                np.testing.assert_allclose(expected,saved[j],atol=2e-12,rtol=0)
                rows_checked+=int(np.prod(y.shape))
                errors.append(float(abs(expected-saved[j]).max()))
                for k,m in enumerate(METRICS):assert abs(expected[...,k].mean()-a['summary'][split][n][m])<2e-12
        pi=c['per_image_sum'].copy();vals=c['validation_metrics'];classes=c['focal_class']
        replay=np.zeros_like(pi)
        for t,cl in enumerate(classes): replay[cl]+=vals[:,t].transpose(1,0,2)
        np.testing.assert_array_equal(replay,pi)
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws']
    frequencies=np.zeros((16,4000,224),dtype=np.int16)
    for cl in range(16):np.add.at(frequencies[cl],(np.arange(4000)[:,None],draws[cl]),1)
    interval_count=0
    for key,(left,right) in cfg['contrasts'].items():
        delta=pi[:,:,a['names'].index(left)]-pi[:,:,a['names'].index(right)]
        boot=sum(frequencies[cl]@delta[cl] for cl in range(16))/43008
        for k,m in enumerate(METRICS):
            entry=a['comparisons'][key][m]
            assert abs(delta[:,:,k].sum()/43008-entry['mean'])<2e-12
            np.testing.assert_allclose(np.quantile(boot[:,k],[.025,.975]),entry['conditional_image_CI95'],atol=2e-12,rtol=0);interval_count+=1
    assert interval_count==30 and rows_checked==334848
    d=dict(status='independently_audited',UTC=datetime.now(timezone.utc).isoformat(),analysis_sha256=sha(run/'analysis.json'),
           row_metric_vectors_checked=rows_checked,intervals_replayed=interval_count,max_metric_error=max(errors),
           CPU_seconds=time.monotonic()-begin,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=0,goal_complete=False)
    assert d['peak_RSS_bytes']<=cfg['budget']['host_RSS_GiB']*1024**3
    save(run/'audit.json',d);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(d),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','compute','audit']);p.add_argument('--run');args=p.parse_args()
    if args.phase=='prepare':prepare()
    else:
        assert args.run
        {'compute':compute,'audit':audit}[args.phase]((ROOT/args.run).resolve())
