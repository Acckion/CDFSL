"""Independently replay SVD heads, correctness counts and bootstrap contrasts."""
import argparse
import csv
from datetime import datetime,timezone
import signal
import time
import numpy as np
from source_identity_target_transfer import ROOT,read,write,sha,timer,check


def svd_scores(data):
    a=np.array(data,dtype=np.float64,copy=True)
    a/=np.sqrt(np.sum(a*a,axis=1))[:,None]
    a-=np.sum(a[:25],axis=0)/25
    a/=np.sqrt(np.sum(a[:25]*a[:25])/25)
    u,s,vt=np.linalg.svd(a[:25],full_matrices=False)
    labels=np.tile(np.eye(5)[:,None,:],(1,5,1)).reshape(25,5)-.2
    w=((vt.T*(s/(1+s*s)))@u.T)@labels
    return a@w+.2


def curate(run):
    begin=time.monotonic();reg=check(run,full=True);cfg=reg['config'];timer(cfg['budget']['CPU_audit_seconds'])
    process=read(run/'process.json');state=read(run/'state.json');analysis=read(run/'analysis.json')
    assert process['status']=='completed' and process['exit_code']==0 and state['status']=='gpu_complete'
    assert process['wall_seconds']<=cfg['budget']['GPU_total_seconds']
    assert process['peak_child_RSS_bytes']<=cfg['budget']['host_RSS_GiB']*1024**3
    assert process['peak_observed_GPU_MiB']<=cfg['budget']['user_GPU_upper_bound_GiB']*1024
    assert read(run/'gpu_smoke.json')['all_four_baseline_arrays_bitexact']
    tasks=read(run/'tasks.json');rows=read(run/'target_records.json');models=['native','X','P','N'];heads=['initial_text','frozen_ridge','joint_text','joint_ridge']
    assert [(r['task_id'],r['condition']) for r in rows]==[(t['task_id'],m) for t in tasks for m in models[1:]]
    records={(r['task_id'],r['condition']):r for r in rows}
    assert len(records)==240 and state['target_fits_completed']==240
    for r in rows+read(run/'baseline_records.json'):
        assert r['steps']==100 and r['frozen_parameters_exact'] and r['target_adaptive_initialization_matched']
        assert r['options']['use_sdr'] is False and not r['query_labels_passed'] and not r['teacher_at_query']
        assert r['initial_adapters_sha256']==next(t for t in tasks if t['task_id']==r['task_id'])['cached']['initial_adapters_sha256']
        assert sha(run/r['output'])==r['output_sha256'] and sha(run/r['adapters'])==r['adapters_sha256']
        assert r['peak_reserved_bytes']<=cfg['budget']['GPU_memory_GiB']*1024**3
    assert sha(run/'predictions.npz')==analysis['predictions_sha256']
    with np.load(run/'predictions.npz') as z:pred=z['predictions'].copy();oldacc=z['query_accuracy_pct'].copy()
    replay=np.empty_like(pred);targets=np.array([c for c in range(5) for _ in range(15)])
    for i,t in enumerate(tasks):
        for j,m in enumerate(models):
            if m=='native':
                path=t['cached']['output'];keys=['initial_logits','frozen_F','native_logits','adapted_F']
            else:path=run/records[t['task_id'],m]['output'];keys=['initial_logits','frozen_features','joint_logits','joint_features']
            with np.load(path) as z:
                arrays=[z[keys[0]],svd_scores(z[keys[1]]),z[keys[2]],svd_scores(z[keys[3]])]
            for k,a in enumerate(arrays):replay[i,j,k]=np.argmax(a,axis=1)
    np.testing.assert_array_equal(replay,pred)
    ok=np.equal(replay[:,:,:,25:],targets);accuracy=np.sum(ok,axis=3)*(100/75)
    np.testing.assert_allclose(accuracy,oldacc,atol=1e-12,rtol=0)
    for j,m in enumerate(models):
        for k,h in enumerate(heads):
            np.testing.assert_allclose(analysis['metrics'][m][h]['mean_pct'],np.mean(accuracy[:,j,k]),atol=1e-12,rtol=0)
            for d in cfg['datasets']:
                ix=[i for i,t in enumerate(tasks) if t['dataset']==d]
                np.testing.assert_allclose(analysis['metrics'][m][h]['by_dataset'][d],np.mean(accuracy[ix,j,k]),atol=1e-12,rtol=0)
    rng=np.random.default_rng(cfg['target']['bootstrap']['seed']);frequency={}
    for d in cfg['datasets']:
        sample=rng.integers(0,20,size=(4000,20))
        frequency[d]=np.array([np.bincount(s,minlength=20) for s in sample],dtype=np.float64)/20
    for key,value in analysis['comparisons'].items():
        head,pair=key.split(':');a,b=pair.split('-');k=heads.index(head);ja=models.index(a);jb=models.index(b)
        delta=accuracy[:,ja,k]-accuracy[:,jb,k];np.testing.assert_allclose(value['mean_pp'],np.mean(delta),atol=1e-12,rtol=0)
        assert value['corrected']==int(np.sum(ok[:,ja,k]&~ok[:,jb,k]))
        assert value['harmed']==int(np.sum(~ok[:,ja,k]&ok[:,jb,k]))
        distributions=[]
        for d in cfg['datasets']:
            ix=[i for i,t in enumerate(tasks) if t['dataset']==d];samples=frequency[d]@delta[ix];distributions.append(samples)
            np.testing.assert_allclose(value['by_dataset'][d]['CI95_pp'],np.quantile(samples,[.025,.975]),atol=1e-10,rtol=0)
            assert value['by_dataset'][d]['corrected']==int(np.sum(ok[ix,ja,k]&~ok[ix,jb,k]))
            assert value['by_dataset'][d]['harmed']==int(np.sum(~ok[ix,ja,k]&ok[ix,jb,k]))
        is_primary=(head=='joint_text' and [a,b] in cfg['target']['primary'])
        level=cfg['target']['bootstrap']['primary_CI'] if is_primary else .95;tail=(1-level)/2
        ci=np.quantile(sum(distributions)/4,[tail,1-tail])
        assert value['primary']==is_primary and value['CI_level']==level
        np.testing.assert_allclose(value['CI_pp'],ci,atol=1e-10,rtol=0)
        assert value['interval_inside_practical_band']==bool(ci[0]>-.5 and ci[1]<.5)
    table=ROOT/'experiments/results/source_identity_target_accuracy_20261025.tsv';assert not table.exists()
    with table.open('x',newline='') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['task_id','dataset','episode_id','condition','readout','query_correct','query_n','accuracy_pct'])
        for i,t in enumerate(tasks):
            for j,m in enumerate(models):
                for k,h in enumerate(heads):w.writerow([t['task_id'],t['dataset'],t['episode_id'],m,h,int(ok[i,j,k].sum()),75,float(accuracy[i,j,k])])
    report=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        target_fits=240,baseline_replays=4,independent_SVD_heads=640,scalar_predictions_replayed=128000,
        query_predictions_replayed=96000,bootstrap_contrasts=20,per_episode_rows=1280,
        analysis_sha256=sha(run/'analysis.json'),table=str(table.relative_to(ROOT)),table_sha256=sha(table),
        CPU_audit_seconds=time.monotonic()-begin,old_tasks_development=True,independent_confirmation=False,goal_complete=False)
    write(run/'curation.json',report)
    curated=dict(analysis);curated['status']='completed_and_independently_curated';curated['curation']=report
    curated['resource_receipt']=process
    destination=ROOT/'experiments/results/source_identity_target_transfer_20261025.json';assert not destination.exists();write(destination,curated)
    signal.setitimer(signal.ITIMER_REAL,0);print(report,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();curate(ROOT/a.run)
