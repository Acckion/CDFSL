"""Frozen source-only readouts and independent numerical curation for U."""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
from source_mean_non_target_control import ROOT,X,P,N,U,read,sha,create,put,check,timer
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal

NAMES=[X,P,N,U]
MODES=['uniform','similar']
CONTRASTS={'U_minus_P':{U:1,P:-1},'X_minus_U':{X:1,U:-1},'U_minus_N':{U:1,N:-1}}


def legacy_analysis_smoke(run):
    """Replay old P through the exact new readout path without a new model."""
    begin=time.monotonic();reg=check(run);cfg=reg['config'];pr=ROOT/cfg['permuted_run'];ev=ROOT/cfg['evaluation_run']
    bank=read(pr/'features_frozen_before_correctness.json')['banks'][0]
    assert bank['condition']==P and sha(pr/bank['path'])==bank['sha256']
    feature=np.load(pr/bank['path'],mmap_mode='r');tasks=read(ev/'tasks.json');maximum=0.
    with np.load(pr/'scores.npz') as old:
        for t in tasks:
            v=task_numpy(feature[t['rows']]);ref=old[t['task_id']+'__'+t['mode']+'__'+P]
            np.testing.assert_array_equal(v,ref);maximum=max(maximum,float(np.abs(v-primal(feature[t['rows']])).max()))
    assert maximum<1e-9
    with np.load(pr/f'source_{P}_features.npz') as z:train=z['train'].copy()
    with np.load(run/'source_original_schedule.npz') as z:indices=z['indices'].copy()
    old=np.load(pr/'source_A_scores.npy',mmap_mode='r')
    for i,ids in enumerate(indices):np.testing.assert_array_equal(task_numpy(train[ids]),old[i])
    receipt=dict(status='passed',existing_P_validation_readouts_bitexact=384,
        existing_P_source_readouts_bitexact=512,independent_SVD_validation_max_error=maximum,
        new_neural_model_outputs=0,new_target_data=False,CPU_seconds=time.monotonic()-begin)
    create(run/'legacy_analysis_CPU_smoke.json',receipt)
    return receipt


def legacy_bootstrap_smoke(run):
    """Replay already curated intervals with the new four-bank code."""
    begin=time.monotonic();reg=check(run);cfg=reg['config']
    pr=ROOT/cfg['permuted_run'];ev=ROOT/cfg['evaluation_run'];old=read(pr/'analysis.json')
    names=list(old['summary']['uniform']['focal']['correct'])
    ids=[names.index(n) for n in [X,P,N,P]]
    with np.load(pr/'per_unique_query_image_counts.npz') as z:counts=z['correct'][...,ids].copy()
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    direct=bootstrap(counts,draws);replay=bootstrap(counts,draws,frequency=True)
    np.testing.assert_allclose(direct,replay,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(direct[:,:,1],direct[:,:,3])
    for mi,mode in enumerate(MODES):
        expected=old['summary'][mode]['comparisons']['real_independent_crossed_minus_permuted_non_target']['conditional_image_CI95']
        np.testing.assert_allclose(np.quantile(direct[mi,:,0]-direct[mi,:,1],[.025,.975]),expected,atol=1e-10,rtol=0)
    receipt=dict(status='passed',old_X_minus_P_intervals_replayed=2,
        duplicate_P_minus_P_exact_zero=True,index_and_frequency_forms_agree=True,
        no_new_U_model_outcome_created=True,CPU_seconds=time.monotonic()-begin)
    create(run/'legacy_bootstrap_CPU_smoke.json',receipt)
    return receipt


def inputs(run):
    reg=check(run,full=True);cfg=reg['config']
    assert read(run/'state.json')['status']=='features_complete'
    assert read(run/'process.json')['status']=='completed'
    record=read(run/f'source_{U}_record.json')
    assert record['successful_optimizer_steps_range']==[1024,1024]
    assert record['teacher_loss_applied'] and record['true_class_probability_preserved_bitexact']
    assert record['frozen_parameters_exact'] and record['merged_feature_bitexact']
    for n,h in record['output_hashes'].items():assert sha(run/n)==h,n
    bank=read(run/'features_frozen_before_correctness.json')['banks'][0]
    assert bank['condition']==U and sha(run/bank['path'])==bank['sha256']
    return reg,cfg,record,bank


def bootstrap(counts,draws,frequency=False):
    result=np.zeros((2,4000,4),dtype=np.float64)
    for cl in range(16):
        if frequency:
            # Counts are small integers, but scaling an int16 matrix product
            # by100 would overflow before the division. Float64 frequencies
            # represent every integer exactly and keep the statistic unchanged.
            f=np.zeros((4000,224),dtype=np.float64)
            np.add.at(f,(np.arange(4000)[:,None],draws[cl]),1)
        for mi in range(2):
            result[mi]+=(f@counts[mi,cl] if frequency else counts[mi,cl][draws[cl]].sum(1))*100/43008
    return result


def source_acquisition(banks,original_q,mean_q):
    y=np.tile(np.repeat(np.arange(5),5),512);out={}
    for name,score in banks.items():
        raw=8*score.reshape(-1,5);raw-=raw.max(1,keepdims=True);lp=raw-np.log(np.exp(raw).sum(1,keepdims=True))
        out[name]=dict(source_A_correct=int(np.sum(raw.argmax(1)==y)),common_U_KL=float(np.mean(np.sum(mean_q*(np.log(mean_q)-lp),1))),
            common_original_KL=float(np.mean(np.sum(original_q*(np.log(original_q)-lp),1))),
            common_raw8_CE=float(-lp[np.arange(len(y)),y].mean()))
    return out


def analyze(run):
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';timer(180)
    reg,cfg,record,bank=inputs(run);parent=ROOT/cfg['parent_run'];pr=ROOT/cfg['permuted_run'];ev=ROOT/cfg['evaluation_run']
    tasks=read(ev/'tasks.json');assert len(tasks)==384
    feature=np.load(run/bank['path'],mmap_mode='r');new_scores={}
    for t in tasks:new_scores[t['task_id']+'__'+t['mode']+'__'+U]=task_numpy(feature[t['rows']])
    np.savez_compressed(run/'scores.npz',**new_scores)
    with np.load(run/f'source_{U}_features.npz') as z:train=z['train'].copy()
    with np.load(run/'source_original_schedule.npz') as z:indices=z['indices'].copy()
    source_scores=np.array([task_numpy(train[ids]) for ids in indices]);assert source_scores.shape==(512,25,5)
    np.save(run/'source_A_scores.npy',source_scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        scores_sha256=sha(run/'scores.npz'),source_A_scores_sha256=sha(run/'source_A_scores.npy'),
        validation_contexts=384,source_contexts=512,old_validation_outcomes_exposed=True))
    truth=np.repeat(np.arange(5),224);counts=np.zeros((2,16,224,4),dtype=np.int16);rows=[]
    previous={(t['task_id'],t['mode']):t for t in read(pr/'analysis.json')['rows']}
    with np.load(parent/'scores.npz') as old,np.load(pr/'scores.npz') as oldp:
        for t in tasks:
            prefix=t['task_id']+'__'+t['mode']+'__'
            scores={X:old[prefix+X],P:oldp[prefix+P],N:old[prefix+N],U:new_scores[prefix+U]}
            pred=np.stack([scores[n].argmax(1) for n in NAMES]);good=pred==truth
            f=t['focal_local'];sl=slice(224*f,224*(f+1));mi=MODES.index(t['mode'])
            counts[mi,t['focal_class']]+=good[:,sl].T
            for j,n in enumerate(NAMES[:-1]):
                row=previous[t['task_id'],t['mode']]
                assert int(good[j,sl].sum())==row['focal']['correct'][n]
                assert int(good[j].sum())==row['full']['correct'][n]
            rows.append(dict(task_id=t['task_id'],mode=t['mode'],focal_class=t['focal_class'],focal_local=f,
                focal_correct=good[:,sl].sum(1).tolist(),full_correct=good.sum(1).tolist(),
                paired={key:dict(corrected=int(np.sum(good[NAMES.index(next(n for n,w in weights.items() if w==1)),sl]&~good[NAMES.index(next(n for n,w in weights.items() if w==-1)),sl])),
                    harmed=int(np.sum(~good[NAMES.index(next(n for n,w in weights.items() if w==1)),sl]&good[NAMES.index(next(n for n,w in weights.items() if w==-1)),sl]))) for key,weights in CONTRASTS.items()}))
    np.savez_compressed(run/'per_unique_image_counts.npz',correct=counts)
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    boot=bootstrap(counts,draws);summary={}
    for mi,mode in enumerate(MODES):
        rr=[r for r in rows if r['mode']==mode];assert len(rr)==192
        focal=counts[mi].sum((0,1));full=np.sum([r['full_correct'] for r in rr],axis=0)
        contrasts={}
        for key,weights in CONTRASTS.items():
            d=sum(w*boot[mi,:,NAMES.index(n)] for n,w in weights.items());mean=sum(w*focal[NAMES.index(n)]*100/43008 for n,w in weights.items())
            ci=np.quantile(d,[.025,.975]).tolist()
            contrasts[key]=dict(mean_pp=float(mean),conditional_image_CI95=ci,weights=weights,
                primary=key=='U_minus_P' and mode=='uniform',interval_inside_practical_band=bool(ci[0]>-.2 and ci[1]<.2),
                corrected=sum(r['paired'][key]['corrected'] for r in rr),harmed=sum(r['paired'][key]['harmed'] for r in rr))
        summary[mode]=dict(focal={n:dict(correct=int(focal[j]),n=43008,accuracy_pct=float(focal[j]*100/43008)) for j,n in enumerate(NAMES)},
            full={n:dict(correct=int(full[j]),n=215040,accuracy_pct=float(full[j]*100/215040)) for j,n in enumerate(NAMES)},contrasts=contrasts)
    with np.load(parent/'seen_comparison_scores.npz') as z:banks={n:z[n].copy() for n in [X,N]}
    banks[P]=np.load(pr/'source_A_scores.npy');banks[U]=source_scores
    with np.load(run/'teacher_targets_CPU.npz') as z:frames=z['frames'].copy()
    positions=2*np.arange(512)+(frames.reshape(512,2)!=0).argmin(1)
    assert np.all(frames[positions]==0)
    with np.load(run/'teacher_targets_GPU.npz') as z:oq=z['original_probability'][positions].reshape(-1,5).astype(float);uq=z['uniform_probability'][positions].reshape(-1,5).astype(float)
    acquisition=source_acquisition(banks,oq,uq)
    out=dict(status='analysis_complete_pending_numerical_audit',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        conditions=NAMES,summary=summary,rows=rows,source_A_acquisition=acquisition,
        source_probe_scope='Commonraw8scoreinterface for allbanks;not normalized-N actualtrainingobjective. BothKLreferences shared across allbanks. RawUtrainingKLdrops aconstantentropyterm.',
        scores_sha256=sha(run/'scores.npz'),source_A_scores_sha256=sha(run/'source_A_scores.npy'),counts_sha256=sha(run/'per_unique_image_counts.npz'),
        CPU_analysis_seconds=time.monotonic()-start,old_source_validation_exposed=True,source_test_used=False,
        new_target_fits=0,target_images_opened=False,independent_confirmation=False,new_method_claim=False,goal_complete=False)
    create(run/'analysis.json',out);signal.setitimer(signal.ITIMER_REAL,0);print(summary['uniform']['contrasts']['U_minus_P'],flush=True)


def audit(run):
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';timer(180)
    reg,cfg,record,bank=inputs(run);a=read(run/'analysis.json');proc=read(run/'process.json')
    assert proc['exit_code']==0 and proc['wall_seconds']<=reg['config']['budget']['GPU_total_seconds'] and proc['peak_observed_GPU_MiB']<=2816 and proc['peak_child_RSS_bytes']<=6*1024**3
    assert read(run/'gpu_smoke.json')['original_X_two_update_losses_gradients_deltas_bitexact']
    assert read(run/'legacy_analysis_CPU_smoke.json')['existing_P_validation_readouts_bitexact']==384
    frozen=read(run/'scores_frozen_before_correctness_join.json')
    assert sha(run/'scores.npz')==frozen['scores_sha256']==a['scores_sha256']
    assert sha(run/'source_A_scores.npy')==frozen['source_A_scores_sha256']==a['source_A_scores_sha256']
    assert sha(run/'per_unique_image_counts.npz')==a['counts_sha256']
    # Independent construction from the preserved GPU probabilities verifies the
    # source-label coordinate and all uniform coordinates without the fitter.
    with np.load(run/'teacher_targets_GPU.npz') as z:q=z['original_probability'].copy();u=z['uniform_probability'].copy()
    assert sha(run/'teacher_targets_GPU.npz')==read(run/'GPU_target_invariants.json')['target_GPU_arrays_sha256']
    yy=np.repeat(np.arange(5),5)
    np.testing.assert_array_equal(u[:,np.arange(25),yy],q[:,np.arange(25),yy])
    expected=np.repeat(((1-q[:,np.arange(25),yy])/4)[:,:,None],5,axis=2)
    expected[:,np.arange(25),yy]=q[:,np.arange(25),yy];np.testing.assert_array_equal(expected,u)
    ev=ROOT/cfg['evaluation_run'];pr=ROOT/cfg['permuted_run'];parent=ROOT/cfg['parent_run'];tasks=read(ev/'tasks.json')
    feature=np.load(run/bank['path'],mmap_mode='r');counts=np.zeros((2,16,224,4),dtype=np.int16);truth=np.repeat(np.arange(5),224)
    maximum=0.;decisions=0;row_lookup={(r['task_id'],r['mode']):r for r in a['rows']}
    with np.load(run/'scores.npz') as scores,np.load(parent/'scores.npz') as old,np.load(pr/'scores.npz') as oldp:
        for t in tasks:
            prefix=t['task_id']+'__'+t['mode']+'__';v=primal(feature[t['rows']]);reference=scores[prefix+U]
            maximum=max(maximum,float(np.abs(v-reference).max()));np.testing.assert_allclose(v,reference,atol=1e-9,rtol=0)
            pred=np.array([max(range(5),key=lambda c:float(row[c])) for row in v]);np.testing.assert_array_equal(pred,reference.argmax(1))
            scalar=np.array([int(pred[i])==i//224 for i in range(1120)]);decisions+=len(scalar)
            good=np.stack([old[prefix+X].argmax(1)==truth,oldp[prefix+P].argmax(1)==truth,old[prefix+N].argmax(1)==truth,scalar])
            sl=slice(224*t['focal_local'],224*(t['focal_local']+1));r=row_lookup[t['task_id'],t['mode']]
            np.testing.assert_array_equal(good[:,sl].sum(1),r['focal_correct']);np.testing.assert_array_equal(good.sum(1),r['full_correct'])
            for key,w in CONTRASTS.items():
                j=NAMES.index(next(n for n,v in w.items() if v==1));k=NAMES.index(next(n for n,v in w.items() if v==-1))
                assert r['paired'][key]['corrected']==int(np.sum(good[j,sl]&~good[k,sl]))
                assert r['paired'][key]['harmed']==int(np.sum(~good[j,sl]&good[k,sl]))
            counts[MODES.index(t['mode']),t['focal_class']]+=good[:,sl].T
    with np.load(run/'per_unique_image_counts.npz') as z:np.testing.assert_array_equal(counts,z['correct'])
    assert decisions==430080
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    boot=bootstrap(counts,draws,frequency=True)
    for mi,mode in enumerate(MODES):
        for j,n in enumerate(NAMES):assert int(counts[mi,:,:,j].sum())==a['summary'][mode]['focal'][n]['correct']
        for key,w in CONTRASTS.items():
            v=a['summary'][mode]['contrasts'][key];delta=sum(weight*boot[mi,:,NAMES.index(n)] for n,weight in w.items())
            np.testing.assert_allclose(np.quantile(delta,[.025,.975]),v['conditional_image_CI95'],atol=1e-10,rtol=0)
            mean=sum(weight*counts[mi,:,:,NAMES.index(n)].sum()*100/43008 for n,weight in w.items());assert abs(mean-v['mean_pp'])<1e-10
            assert v['primary']==(mode=='uniform' and key=='U_minus_P')
    with np.load(run/f'source_{U}_features.npz') as z:train=z['train'].copy()
    with np.load(run/'source_original_schedule.npz') as z:indices=z['indices'].copy()
    original=np.load(run/'source_A_scores.npy');independent=[]
    for i,ids in enumerate(indices):
        v=primal(train[ids]);maximum=max(maximum,float(np.abs(v-original[i]).max()))
        np.testing.assert_allclose(v,original[i],atol=1e-9,rtol=0);np.testing.assert_array_equal(v.argmax(1),original[i].argmax(1));independent.append(v)
    assert maximum<1e-9
    with np.load(parent/'seen_comparison_scores.npz') as z:banks={n:z[n].copy() for n in [X,N]}
    banks[P]=np.load(pr/'source_A_scores.npy');banks[U]=np.array(independent)
    with np.load(run/'teacher_targets_CPU.npz') as z:frames=z['frames'].copy()
    positions=2*np.arange(512)+(frames.reshape(512,2)!=0).argmin(1)
    acquisition=source_acquisition(banks,q[positions].reshape(-1,5).astype(float),u[positions].reshape(-1,5).astype(float))
    for n in NAMES:
        assert acquisition[n]['source_A_correct']==a['source_A_acquisition'][n]['source_A_correct']
        for key in ['common_U_KL','common_original_KL','common_raw8_CE']:assert abs(acquisition[n][key]-a['source_A_acquisition'][n][key])<1e-9
    table=ROOT/'experiments/results/source_checkpointed_mean_accuracy_20261026.tsv';assert not table.exists()
    with table.open('x',newline='') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['task_id','mode','condition','focal_correct','focal_n','full_correct','full_n'])
        for r in a['rows']:
            for j,n in enumerate(NAMES):w.writerow([r['task_id'],r['mode'],n,r['focal_correct'][j],224,r['full_correct'][j],1120])
    peak=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')).split()[1])*1024
    assert peak<=6*1024**3
    receipt=dict(status='independently_numerically_curated',UTC=datetime.now(timezone.utc).isoformat(),
        SVD_readouts=896,scalar_new_validation_decisions=430080,paired_intervals_replayed=6,
        max_primal_dual_error=maximum,all25600GPU_targets_replayed=True,
        analysis_sha256=sha(run/'analysis.json'),CPU_audit_seconds=time.monotonic()-start,
        peak_host_RSS_bytes=peak,table=str(table.relative_to(ROOT)),table_sha256=sha(table),goal_complete=False)
    create(run/'curation.json',receipt);out=dict(a);out.update(status='completed_and_numerically_curated',curation=receipt,resources=proc)
    create(ROOT/'experiments/results/source_checkpointed_mean_control_20261026.json',out)
    create(run/'completed_research_unit_receipt.json',dict(status='completed_and_curated',result_sha256=sha(ROOT/'experiments/results/source_checkpointed_mean_control_20261026.json'),goal_complete=False))
    signal.setitimer(signal.ITIMER_REAL,0);print(receipt,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['analyze','audit']);p.add_argument('--run',required=True);a=p.parse_args()
    if a.stage=='analyze':analyze(ROOT/a.run)
    else:audit(ROOT/a.run)
