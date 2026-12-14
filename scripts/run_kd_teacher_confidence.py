"""Support-only calibration; no query-label computation or student training."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer

CONFIG = ROOT / 'experiments/configs/kd_teacher_confidence.json'


def raw_scores(features):
    x = np.array(features, dtype=np.float64)
    assert x.shape[0] == 25 and np.isfinite(x).all()
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    assert (norms > 1e-12).all()
    x /= norms
    scores = np.empty((25, 5))
    for fold in range(5):
        held = np.arange(5) * 5 + fold
        train = np.setdiff1d(np.arange(25), held)
        assert np.bincount(train // 5, minlength=5).tolist() == [4] * 5
        mu = x[train].mean(0)
        rms = np.sqrt(np.mean(np.sum((x[train] - mu) ** 2, axis=1)))
        assert rms > 1e-12
        a, b = (x[train] - mu) / rms, (x[held] - mu) / rms
        target = np.eye(5)[train // 5] - .2
        scores[held] = b @ a.T @ np.linalg.solve(a @ a.T + .8 * np.eye(20), target) + .2
    return scores


def transforms(scores):
    r = np.asarray(scores, np.float64) - np.mean(scores, axis=1, keepdims=True)
    strength = np.linalg.norm(r, axis=1)
    assert (strength > 1e-12).all()
    result = {}
    for name, z in [('NORM4', 4 * r / strength[:, None]), ('RAW4', 4 * r)]:
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        result[name] = dict(prob=np.exp(lp), logprob=lp)
    np.testing.assert_array_equal(result['NORM4']['prob'].argmax(1), result['RAW4']['prob'].argmax(1))
    return result, strength


def metrics(prob, logprob, idx):
    p, lp = prob[idx], logprob[idx]
    y = np.arange(25)[idx] // 5
    correct = p.argmax(1) == y
    confidence = p.max(1)
    wrong = ~correct
    return dict(n=len(idx), accuracy=float(correct.mean()), NLL=float(-lp[np.arange(len(idx)), y].mean()), Brier=float(np.sum((p - np.eye(5)[y])**2, axis=1).mean()), mean_confidence=float(confidence.mean()), confidence_minus_accuracy=float(confidence.mean()-correct.mean()), mean_true_probability=float(p[np.arange(len(idx)), y].mean()), wrong_count=int(wrong.sum()), wrong_confidence_sum=float(confidence[wrong].sum()), wrong_high_confidence_count=int(np.sum(wrong & (confidence >= .8))))


def smoke():
    scores = raw_scores(np.random.default_rng(83990).normal(size=(25, 11)))
    first, norms = transforms(scores)
    second, _ = transforms(3 * scores)
    for key in ['prob', 'logprob']:
        np.testing.assert_allclose(first['NORM4'][key], second['NORM4'][key], atol=1e-12, rtol=0)
    assert not np.allclose(first['RAW4']['prob'], second['RAW4']['prob'])
    for tr in first.values():
        np.testing.assert_allclose(tr['prob'].sum(1), 1, atol=1e-14)
        m = metrics(tr['prob'], tr['logprob'], np.arange(25))
        assert m['NLL'] >= 0 and 0 <= m['Brier'] <= 2
    return dict(status='passed', positive_scale_rank_invariant=True, NORM4_discards_magnitude=True, valid_probabilities=True)


def check(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifact_hashes'].items():
        assert sha(run/p) == h


def prepare():
    start=time.monotonic(); cfg=read(CONFIG); timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    sm=smoke(); source=ROOT/cfg['source_run']; pm=read(source/'metadata.json')
    assert pm['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    assert sha(source/'audit.json')==pm['audit_sha256']
    assert sha(source/'teacher_targets.npz')==pm['artifact_hashes']['teacher_targets.npz']
    tasks=read(source/'tasks.json'); inputs=[]
    parents=[source/p for p in ['metadata.json','audit.json','tasks.json','images.json','teacher_targets.npz','teacher_records.json']]
    for t in tasks:
        assert t['episode_id'] in range(2,20)
        paths={'Qwen':ROOT/pm['config']['qwen_feature_run']/'features'/(t['task_id']+'.npz'), 'CLIP':Path(t['cached']['output'])}
        for bank,path in paths.items():
            assert sha(path)==pm['parent_hashes'][str(path)]
            parents.append(path)
            inputs.append(dict(task_id=t['task_id'],bank=bank,path=str(path),sha256=sha(path),key='V' if bank=='Qwen' else 'frozen_F',rows=list(range(25))))
    assert len(tasks)==72 and len(inputs)==144
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_kd_teacher_confidence'); run.mkdir()
    sources=['scripts/run_kd_teacher_confidence.py','scripts/audit_kd_teacher_confidence.py','scripts/run_kd_readout_replication.py',str(CONFIG.relative_to(ROOT)),'docs/literature/kd_teacher_confidence_20261020.json','docs/EXPERIMENT_RULES.md']
    for p in sources:
        dest=run/'source'/p; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(ROOT/p,dest)
    for p,v in [('tasks.json',tasks),('inputs.json',inputs),('smoke.json',sm)]: write(run/p,v)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes={str(p):sha(p) for p in parents},artifact_hashes={p:sha(run/p) for p in ['tasks.json','inputs.json','smoke.json']},source_provenance=pm['source_provenance'],teacher_revision=pm['teacher_model_revision'],teacher_model_manifest_sha256=pm['teacher_model_manifest_sha256'],weights_sha256=pm['weights_sha256'],source_image_manifest_sha256=sha(source/'images.json'),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,query_labels_used=0,failures=[])
    write(run/'metadata.json',m); signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(run=str(run.relative_to(ROOT)),status='registered',CPU_prepare_seconds=m['CPU_prepare_seconds']),flush=True)


def summary(rows,cfg):
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(18,size=(8000,4,18))
    def paired(bank,metric):
        v=np.array([[r['metrics'][bank]['NORM4']['all'][metric]-r['metrics'][bank]['RAW4']['all'][metric] for r in rows if r['dataset']==d] for d in cfg['datasets']])
        boot=np.stack([v[i][draws[:,i]].mean(1) for i in range(4)]).mean(0)
        return dict(mean=float(v.mean()),CI97_5=np.quantile(boot,[.0125,.9875]).tolist(),descriptive_CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(v[i].mean()) for i,d in enumerate(cfg['datasets'])})
    aggregates={}
    for bank in cfg['banks']:
        aggregates[bank]={}
        for tr in ['NORM4','RAW4']:
            aggregates[bank][tr]={}
            for group in ['all','lowest6','highest6']:
                aggregates[bank][tr][group]={}
                for ds in ['macro']+cfg['datasets']:
                    ms=[r['metrics'][bank][tr][group] for r in rows if ds=='macro' or r['dataset']==ds]
                    keys=['accuracy','NLL','Brier','mean_confidence','confidence_minus_accuracy','mean_true_probability']
                    result={k:float(np.mean([x[k] for x in ms])) for k in keys}
                    for k in ['n','wrong_count','wrong_high_confidence_count']: result[k]=sum(x[k] for x in ms)
                    result['mean_confidence_on_wrong']=sum(x['wrong_confidence_sum'] for x in ms)/result['wrong_count'] if result['wrong_count'] else None
                    aggregates[bank][tr][group][ds]=result
    return dict(primary={k:paired('Qwen',k) for k in ['NLL','Brier']},CLIP_secondary={k:paired('CLIP',k) for k in ['NLL','Brier']},aggregates=aggregates)


def execute(run):
    start=time.monotonic(); m=read(run/'metadata.json'); cfg=m['config']; assert m['status']=='registered'; timer(cfg['budget']['CPU_analysis_seconds'])
    m['status']='analysis_running'; write(run/'metadata.json',m)
    try:
        check(run,m); tasks=read(run/'tasks.json'); inputs={(r['task_id'],r['bank']):r for r in read(run/'inputs.json')}
        source=ROOT/cfg['source_run']; rows=[]; records=[]; maximum=0.; (run/'outputs').mkdir()
        with np.load(source/'teacher_targets.npz') as targets:
            for t in tasks:
                tid=t['task_id']; arrays={}; results={}
                for bank in cfg['banks']:
                    entry=inputs[tid,bank]
                    with np.load(entry['path']) as z: x=z[entry['key']][:25].copy()
                    raw=raw_scores(x); trans,strength=transforms(raw)
                    err=float(np.max(abs(trans['NORM4']['prob']-targets[tid+'__'+bank]))); maximum=max(maximum,err); assert err<1e-12
                    order=np.argsort(strength,kind='stable'); groups={'all':np.arange(25),'lowest6':order[:6],'highest6':order[-6:]}
                    results[bank]={name:{g:metrics(tr['prob'],tr['logprob'],idx) for g,idx in groups.items()} for name,tr in trans.items()}
                    arrays[bank+'__raw']=raw; arrays[bank+'__strength']=strength
                    for name,tr in trans.items():
                        arrays[bank+'__'+name]=tr['prob']; arrays[bank+'__'+name+'__logprob']=tr['logprob']
                path=run/'outputs'/(tid+'.npz'); np.savez_compressed(path,**arrays); records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
                rows.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],metrics=results))
        result=dict(status='completed_pending_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=rows,**summary(rows,cfg),max_archived_target_error=maximum,teacher_top1_unchanged=True,query_labels_used=0,no_method_promotion=True)
        write(run/'records.json',records); write(run/'summary.json',result)
        m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-start,analysis_command=[sys.executable,*sys.argv],records_sha256=sha(run/'records.json')); write(run/'metadata.json',m)
        print({'status':result['status'],'primary':result['primary'],'CLIP_secondary':result['CLIP_secondary'],'aggregates':{b:{tr:result['aggregates'][b][tr]['all']['macro'] for tr in ['NORM4','RAW4']} for b in cfg['banks']}},flush=True)
    except BaseException as error:
        m['status']='technical_failure'; m['failures'].append(dict(type=type(error).__name__,message=str(error))); write(run/'metadata.json',m); raise
    finally: signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--run',type=Path); args=parser.parse_args()
    prepare() if args.run is None else execute(args.run.resolve())
