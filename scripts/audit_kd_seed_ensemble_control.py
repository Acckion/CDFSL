"""Independent native-seed records, scalar combinations and paired statistics."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch
from PIL import Image
from run_kd_readout_replication import ROOT,read,write,sha,timer
from audit_support_negative_class_distillation import state_hash


def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]


def scalar_norm(z):
    result=np.empty_like(z,dtype=float)
    for i,row in enumerate(z):
        centered=np.array([float(v)-sum(float(x) for x in row)/5 for v in row]);den=float(np.sqrt(sum(v*v for v in centered)));assert den>1e-12
        result[i]=centered/den
    return result


def hashes(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256']


def audit(run,preflight):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];timer(cfg['budget']['CPU_audit_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='2' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    hashes(run,m);tasks=read(run/'tasks.json');images=read(run/'images.json');ts={t['task_id']:t for t in tasks}
    if preflight:
        assert m['status']=='registered'
        for t in tasks:
            assert len(set(t['image_keys']))==100
            assert set(t['image_keys'][:25]).isdisjoint(t['image_keys'][25:])
        rng=np.random.default_rng(84096);z=rng.normal(size=(75,5))
        np.testing.assert_allclose(scalar_norm(z),scalar_norm(3*z+np.arange(75)[:,None]),atol=1e-14,rtol=0)
        np.testing.assert_allclose((scalar_norm(z)+scalar_norm(z))/2,scalar_norm(z),atol=0,rtol=0)
        for key,row in images.items():
            assert sha(row['path'])==row['sha256']
            with Image.open(row['path']) as image:image.verify()
        result=dict(status='passed',tasks=72,images_verified=len(images),same_manifest_support_query_disjoint=True,duplicate_and_positive_scale_shift_checks=True,
                    CPU_seconds=time.monotonic()-start,GPU_seconds=0,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
        write(run/'preflight_audit.json',result);m.update(preflight_audit_sha256=sha(run/'preflight_audit.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(result,flush=True);return
    assert m['status']=='completed_pending_audit'
    assert sha(run/'preflight_audit.json')==m['preflight_audit_sha256']
    assert [m['stages'][k]['completed_fits'] for k in ['smoke','replay','full']]==[8,2,72]
    assert all(m['stages'][k]['status']=='completed' for k in ['smoke','replay','full'])
    count=lossrows=0;max_hard=peak=0.;full={}
    for stage in ['smoke','replay','full']:
        records=rows(run/(stage+'_conditions.jsonl'));assert len(records)==m['stages'][stage]['completed_fits']
        for record in records:
            t=ts[record['task_id']];condition=record['condition'];new=condition.startswith('new_seed');shift=cfg['seed_shift'] if new else 0
            assert record['initialization_seed']==t['initialization_seed']+shift and record['optimizer_seed']==t['optimizer_seed']+shift
            assert record['options']==t['cached']['options'] and record['training_support_indices']==list(range(25))
            assert record['frozen_parameters_exact'] and not any(record[k] for k in ['query_labels_passed_to_model','query_images_used_for_training','teacher_used'])
            for k in ['output','adapters','trajectory']:assert sha(run/record[k])==record[k+'_sha256']
            checkpoint=torch.load(run/record['adapters'],map_location='cpu',weights_only=True)
            assert len(checkpoint['initial'])==len(checkpoint['trained'])==145
            assert sum(v.numel() for v in checkpoint['trained'].values())==1476608
            assert state_hash(checkpoint['initial'])==record['initial_adapters_sha256'] and state_hash(checkpoint['trained'])==record['trained_adapters_sha256']
            if new:assert record['initial_adapters_sha256']!=t['cached']['initial_adapters_sha256']
            else:assert record['initial_adapters_sha256']==t['cached']['initial_adapters_sha256']
            assert all(torch.isfinite(v).all() for v in checkpoint['trained'].values());count+=1
            trace=read(run/record['trajectory']);steps=4 if stage=='smoke' else 100;assert record['steps']==steps
            if condition!='original_stock':
                assert trace['CoOp_update_steps']==len(trace['trajectory'])==steps
                assert len(trace['actual_lora_optimizer_steps'])==144 and set(trace['actual_lora_optimizer_steps'].values())=={steps}
                assert trace['soft_target_weight']==0;rng=np.random.RandomState(record['optimizer_seed'])
                for j,step in enumerate(trace['trajectory']):
                    order=rng.permutation(25);assert step['step']==j and step['support_permutation']==order.tolist() and step['softCE'] is None
                    z=np.array(step['training_logits'],float);assert z.shape==(25,5) and np.isfinite(z).all()
                    z-=z.max(1,keepdims=True);lp=z-np.log(np.exp(z).sum(1,keepdims=True));hard=float(-lp[np.arange(25),order//5].mean())
                    error=abs(hard-step['hardCE']);assert error<.005;max_hard=max(max_hard,error);assert step['loss']==step['hardCE'];lossrows+=25
            else:assert trace['steps']==4
            with np.load(run/record['output']) as z:
                assert z['logits'].shape==(25 if stage=='smoke' else 100,5) and z['F'].shape==(25 if stage=='smoke' else 100,512)
                assert np.isfinite(z['logits']).all() and np.isfinite(z['F']).all()
                if stage=='full':full[t['task_id']]=z['logits'][25:].astype(float)
                if stage=='replay':
                    assert record['trained_adapters_sha256']==t['cached']['trained_adapters_sha256']
                    with np.load(t['cached']['output']) as old:
                        np.testing.assert_array_equal(z['logits'],old['native_logits']);np.testing.assert_array_equal(z['F'],old['adapted_F'])
            peak=max(peak,record['peak_GPU_reserved_bytes'])
        if stage=='smoke':
            pairs={(r['task_id'],r['condition']):r for r in records}
            for tid in {r['task_id'] for r in records}:
                for a,b in [('original_trace','original_stock'),('new_seed_a','new_seed_b')]:
                    assert pairs[tid,a]['initial_adapters_sha256']==pairs[tid,b]['initial_adapters_sha256'] and pairs[tid,a]['trained_adapters_sha256']==pairs[tid,b]['trained_adapters_sha256']
                    with np.load(run/pairs[tid,a]['output']) as x,np.load(run/pairs[tid,b]['output']) as y:
                        np.testing.assert_array_equal(x['logits'],y['logits']);np.testing.assert_array_equal(x['F'],y['F'])
    score=ROOT/cfg['score_run'];old=read(run/'score_inputs.json');fr={r['task_id']:r for r in read(run/'fusion_records.json')};episodes=read(run/'episodes.json');recomputed=[];max_score_error=0.
    truth=np.repeat(np.arange(5),15)
    for t,episode in zip(tasks,episodes):
        tid=t['task_id'];assert episode['task_id']==tid
        with np.load(score/old[tid]['path']) as z:source={k:z[k].astype(float) for k in ['joint','RAW_full','RAW_flat','NORM_full','NORM_flat','NORM_permuted','CLIP_KD']}
        a=source['joint'];b=full[tid];scores={'native':a,'new_seed':b,'J_plus_new_seed':(scalar_norm(a)+scalar_norm(b))/2}
        for k in source:
            if k!='joint':scores['J_plus_'+k]=(scalar_norm(a)+scalar_norm(source[k]))/2
        assert sha(run/fr[tid]['path'])==fr[tid]['sha256']
        with np.load(run/fr[tid]['path']) as stored:
            for c,z in scores.items():
                max_score_error=max(max_score_error,float(np.max(abs(z-stored[c]))));np.testing.assert_allclose(z,stored[c],atol=1e-14,rtol=0)
                np.testing.assert_array_equal(z.argmax(1),stored[c].argmax(1))
        correct={c:z.argmax(1)==truth for c,z in scores.items()}
        for c,v in correct.items():
            assert int(v.sum())==episode['correct'][c]
            assert int(np.count_nonzero(v&~correct['native']))==episode['rescued'][c]
            assert int(np.count_nonzero(~v&correct['native']))==episode['broken'][c]
        recomputed.append(dict(dataset=t['dataset'],correct={c:int(v.sum()) for c,v in correct.items()}))
    s=read(run/'summary.json');draw=np.random.default_rng(84097).integers(18,size=(8000,4,18))
    arrays={c:np.array([[r['correct'][c] for r in recomputed if r['dataset']==d] for d in cfg['datasets']],float) for c in cfg['conditions']}
    def stat(v,ref):
        boot=np.zeros(8000)
        for j in range(4):boot+=v[j][draw[:,j]].sum(1)/72*100/75
        tail=(1-ref['interval_level'])/2
        np.testing.assert_allclose(ref['mean_pp'],np.mean(v)*100/75,atol=1e-12,rtol=0)
        np.testing.assert_allclose(ref['CI_pp'],np.quantile(boot,[tail,1-tail]),atol=1e-12,rtol=0)
        for j,d in enumerate(cfg['datasets']):np.testing.assert_allclose(ref['by_dataset_pp'][d],np.mean(v[j])*100/75,atol=1e-12,rtol=0)
    for c,v in arrays.items():stat(v,s['accuracy'][c])
    for a,b in cfg['statistics']['primary']:stat(arrays[a]-arrays[b],s['primary'][a+'__minus__'+b])
    stat(arrays['J_plus_RAW_full']-arrays['J_plus_new_seed'],s['equivalence'])
    assert s['equivalence']['within_prespecified_half_pp']==(s['equivalence']['CI_pp'][0]>-.5 and s['equivalence']['CI_pp'][1]<.5)
    stat(arrays['new_seed']-arrays['native'],s['secondary']['new_seed__minus__native'])
    stat(arrays['J_plus_RAW_flat']-arrays['J_plus_new_seed'],s['secondary']['J_plus_RAW_flat__minus__J_plus_new_seed'])
    GPU_seconds=sum(v['elapsed_seconds'] for v in m['stages'].values());assert GPU_seconds<=2700 and peak<=5*1024**3
    seconds=time.monotonic()-start;CPU_total=m['CPU_prepare_seconds']+m['CPU_summary_seconds']+read(run/'preflight_audit.json')['CPU_seconds']+seconds;assert CPU_total<=cfg['budget']['CPU_total_seconds']
    result=dict(status='passed',tasks=72,query_assignments=5400,checkpoints_checked=count,hardCE_rows_checked=lossrows,max_FP16_hardCE_error=max_hard,
                smoke_stock_and_newseed_parity=True,two_original100step_replays_bitexact=True,independent_scalar_fusions=True,max_score_error=max_score_error,
                statistics_and_equivalence_replayed=True,GPU_seconds=GPU_seconds,peak_GPU_reserved_GiB=peak/1024**3,CPU_audit_seconds=seconds,CPU_total_seconds=CPU_total,
                command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__),scope='Artifacts,traces,originalreplays andscores verified;not a fullsecondneuralrunof72newseedmodels. Same developmenttasks;onefixednewseed,not allseedensembles.')
    write(run/'audit.json',result);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);s.update(status='completed_audited',audit=result);write(run/'summary.json',s);signal.setitimer(signal.ITIMER_REAL,0);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--preflight',action='store_true');args=p.parse_args();audit(args.run.resolve(),args.preflight)
