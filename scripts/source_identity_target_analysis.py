"""Prespecified endpoint accounting; no settings are chosen using these outcomes."""
import argparse
from datetime import datetime,timezone
import signal
import time
import numpy as np
from source_identity_target_transfer import ROOT,read,write,sha,timer,check

MODELS=['native','X','P','N']
READOUTS=['initial_text','frozen_ridge','joint_text','joint_ridge']


def ridge(x):
    x=np.asarray(x,dtype=np.float64)
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    x=x-x[:25].mean(0)
    x=x/np.sqrt(np.square(x[:25]).sum(1).mean())
    y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    return x@x[:25].T@np.linalg.solve(x[:25]@x[:25].T+np.eye(25),y)+.2


def analyze(run):
    begin=time.monotonic();reg=check(run,full=True);cfg=reg['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'state.json')['status']=='gpu_complete'
    assert read(run/'process.json')['status']=='completed'
    tasks=read(run/'tasks.json');records=read(run/'target_records.json');index={(r['task_id'],r['condition']):r for r in records}
    assert len(records)==len(index)==240
    pred=np.empty((80,4,4,100),dtype=np.int64)
    for i,t in enumerate(tasks):
        for j,m in enumerate(MODELS):
            if m=='native':
                path=t['cached']['output'];assert sha(path)==t['cached']['output_sha256']
                with np.load(path) as z:arrays=[z['initial_logits'],ridge(z['frozen_F']),z['native_logits'],ridge(z['adapted_F'])]
            else:
                r=index[t['task_id'],m];assert sha(run/r['output'])==r['output_sha256']
                with np.load(run/r['output']) as z:arrays=[z['initial_logits'],ridge(z['frozen_features']),z['joint_logits'],ridge(z['joint_features'])]
            for k,a in enumerate(arrays):assert a.shape==(100,5) and np.isfinite(a).all();pred[i,j,k]=a.argmax(1)
    truth=np.repeat(np.arange(5),15);correct=pred[:,:,:,25:]==truth
    accuracy=100*correct.mean(-1)
    ds=np.array([t['dataset'] for t in tasks]);rng=np.random.default_rng(cfg['target']['bootstrap']['seed'])
    draw={d:rng.integers(0,20,size=(cfg['target']['bootstrap']['draws'],20)) for d in cfg['datasets']}
    pairs=[('X','P'),('X','N'),('X','native'),('P','N'),('N','native')]
    comparisons={}
    for k,rd in enumerate(READOUTS):
        for a,b in pairs:
            delta=accuracy[:,MODELS.index(a),k]-accuracy[:,MODELS.index(b),k]
            boot=[];by={}
            for d in cfg['datasets']:
                ix=np.flatnonzero(ds==d);assert len(ix)==20
                vals=delta[ix];samples=vals[draw[d]].mean(1);boot.append(samples)
                ca=correct[ix,MODELS.index(a),k];cb=correct[ix,MODELS.index(b),k]
                by[d]=dict(mean_pp=float(vals.mean()),CI95_pp=np.quantile(samples,[.025,.975]).tolist(),
                    corrected=int((ca&~cb).sum()),harmed=int((~ca&cb).sum()),episodes=20)
            primary=rd=='joint_text' and [a,b] in cfg['target']['primary']
            level=cfg['target']['bootstrap']['primary_CI'] if primary else .95;tail=(1-level)/2
            ci=np.quantile(np.array(boot).mean(0),[tail,1-tail]).tolist()
            ca=correct[:,MODELS.index(a),k];cb=correct[:,MODELS.index(b),k]
            comparisons[f'{rd}:{a}-{b}']=dict(mean_pp=float(delta.mean()),CI_pp=ci,CI_level=level,
                primary=primary,corrected=int((ca&~cb).sum()),harmed=int((~ca&cb).sum()),by_dataset=by,
                interval_inside_practical_band=bool(ci[0]>-cfg['target']['practical_band_pp'] and ci[1]<cfg['target']['practical_band_pp']))
    metrics={m:{rd:dict(mean_pct=float(accuracy[:,j,k].mean()),by_dataset={d:float(accuracy[ds==d,j,k].mean()) for d in cfg['datasets']})
        for k,rd in enumerate(READOUTS)} for j,m in enumerate(MODELS)}
    np.savez_compressed(run/'predictions.npz',predictions=pred,query_accuracy_pct=accuracy)
    result=dict(status='analysis_complete_pending_independent_curation',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        models=MODELS,readouts=READOUTS,task_ids=[t['task_id'] for t in tasks],metrics=metrics,comparisons=comparisons,
        bootstrap=cfg['target']['bootstrap'],predictions_sha256=sha(run/'predictions.npz'),CPU_analysis_seconds=time.monotonic()-begin,
        target_fits=240,baseline_replays=4,old_tasks_development=True,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'analysis.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    print({k:v for k,v in comparisons.items() if v['primary']},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();analyze(ROOT/a.run)
