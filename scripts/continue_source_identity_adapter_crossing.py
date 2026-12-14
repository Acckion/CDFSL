"""Exact missing-only continuation, sharing model construction and GPU state.

The original attempt and scientific plan remain immutable. All GPU attempts,
including parity checks and failed attempts, share the original 2100s cap.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from source_identity_adapter_crossing import (
    ROOT, MODELS, CORNERS, read, write, sha, timer, check, authorization, terminate,
)

ORIGINAL = ROOT / 'experiments/runs/20261026T034349_586793Z_source_identity_adapter_crossing'


def prepare():
    start = time.monotonic(); timer(60)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    reg, approval = authorization(ORIGINAL)
    check(ORIGINAL, full=True)
    old = read(ORIGINAL / 'process.json')
    assert old['exit_code'] == -15 and old['status'] == 'failed'
    for pid in [old['child_pid'], old['supervisor_pid']]:
        assert not Path(f'/proc/{pid}').exists(), pid
    rows = read(ORIGINAL / 'records.json')
    assert len(rows) == 49 and len({(v['task_id'], v['corner']) for v in rows}) == 49
    assert len(list((ORIGINAL / 'outputs').glob('*.npz'))) == 49
    smoke = read(ORIGINAL / 'gpu_smoke.json')
    assert len(smoke['rows']) == 16
    for v in rows:
        assert sha(ORIGINAL / v['output']) == v['output_sha256']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_identity_adapter_crossing_continuation')
    run.mkdir(); (run / 'outputs').mkdir(); (run / 'source_code').mkdir()
    for n in ['tasks.json', 'resource_approval.json', 'pip_freeze.txt']:
        shutil.copy2(ORIGINAL / n, run / n)
    for v in rows: shutil.copy2(ORIGINAL / v['output'], run / v['output'])
    write(run / 'records.json', rows)
    amendment = dict(UTC=datetime.now(timezone.utc).isoformat(),
        reason='Repeated model construction and CPU full-state transfers exceeded the estimated pace;technical preservation stop only.',
        prior_run=str(ORIGINAL.relative_to(ROOT)), prior_GPU_seconds=old['wall_seconds'],
        total_GPU_cap_seconds=2100, remaining_GPU_cap_seconds=2100 - old['wall_seconds'],
        prior_completed_crossed_outputs=49, remaining_crossed_outputs=431,
        prior_diagonal_replays=16, optimized_diagonal_replays_required=16,
        total_diagonal_replays=32, maximum_neural_forward_outputs_across_attempts=512,
        replay_cap_amendment='16 extra parity outputs only;no added scientific conditions,training,or extension of the explicitly approved35minute cap.',
        optimization='One native model construction per task;canonical visual Q/K/V substitutions only after exact checkpoint-difference audit;independent GPU pristine-state references and full bitwise restoration verification.',
        unchanged=['models','adapters','pixels','episodes','seeds','dtype','batch_size10','two forward passes','readouts','contrasts','analysis'],
        no_query_accuracy_opened=True, new_training_fits=0)
    write(run / 'technical_amendment.json', amendment)
    reg['source_hashes'][str(Path(__file__).resolve())] = sha(Path(__file__).resolve())
    for p, h in reg['source_hashes'].items():
        assert sha(p) == h
        shutil.copy2(p, run / 'source_code' / f'{len(list((run / "source_code").iterdir())):02d}_{Path(p).name}')
    for n in ['registration.json','process.json','records.json','gpu_smoke.json','resource_approval.json','technical_stop_request.json']:
        p = ORIGINAL / n; reg['input_hashes'][str(p)] = sha(p)
    for v in rows: reg['input_hashes'][str(ORIGINAL / v['output'])] = v['output_sha256']
    reg.update(UTC=datetime.now(timezone.utc).isoformat(),
        continuation_of=str(ORIGINAL.relative_to(ROOT)),
        continuation_amendment_sha256=sha(run / 'technical_amendment.json'),
        prior_GPU_seconds=old['wall_seconds'], remaining_GPU_seconds=2100-old['wall_seconds'],
        continuation_CPU_prepare_seconds=time.monotonic()-start,
        continuation_command=[sys.executable,*sys.argv])
    write(run / 'registration.json', reg)
    (run / 'git_status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    write(run / 'state.json',dict(status='prepared',smoke_completed=0,prior_smoke_completed=16,
        crossed_outputs_completed=49,crossed_outputs_planned=480,new_training_fits=0,
        no_active_GPU_job=True,failures=[],remaining_GPU_seconds=reg['remaining_GPU_seconds']))
    signal_off()
    print(str(run.relative_to(ROOT)),flush=True)


def signal_off():
    import signal
    signal.setitimer(signal.ITIMER_REAL,0)


def gpu(run):
    reg, _ = authorization(run)
    assert sha(run / 'technical_amendment.json') == reg['continuation_amendment_sha256']
    import torch
    import compare_adaptation as base
    from source_visual_relation_kd import new_model, encode, digest_array
    from resume_source_visual_relation_kd import PixelRows, clear_cpu
    from run_support_seed_diagnostic import parameter_hash
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '5'
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=True
    free,total=torch.cuda.mem_get_info(); assert free>=3.5*1024**3
    torch.cuda.set_per_process_memory_fraction(2.75*1024**3/total)
    timer(reg['remaining_GPU_seconds']-6); begin=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    write(run/'environment.json',dict(command=[sys.executable,*sys.argv],Python=sys.version,
        torch=torch.__version__,CUDA=torch.version.cuda,numpy=np.__version__,GPU=torch.cuda.get_device_name(),
        initial_free_bytes=free,matmul_tf32=False,cudnn_tf32=True,
        driver=subprocess.check_output(['nvidia-smi','--id=5','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()))
    weights={}
    for m,p in reg['weights'].items():
        assert sha(p)==reg['input_hashes'][p]
        weights[m]=torch.jit.load(p,map_location='cpu').state_dict() if m=='native' else torch.load(p,map_location='cpu',weights_only=True)
    allowed={f'visual.transformer.resblocks.{i}.attn.in_proj_weight' for i in range(12)}
    metadata={'input_resolution','context_length','vocab_size'}
    changes={}; patches={}
    for m in MODELS:
        assert set(weights[m])-metadata==set(weights['native'])-metadata
        different=[];patches[m]={}
        for k in set(weights['native'])-metadata:
            a,b=weights['native'][k],weights[m][k]
            assert a.shape==b.shape and a.dtype==b.dtype
            if not torch.equal(a,b): different.append(k)
        assert set(different)<=allowed
        if m!='native': assert set(different)==allowed
        for i in range(12):
            parts=weights[m][f'visual.transformer.resblocks.{i}.attn.in_proj_weight'].chunk(3,dim=0)
            for label,value in zip(['q','k','v'],parts):
                patches[m][f'image_encoder.transformer.resblocks.{i}.attn.{label}_proj.weight']=value.cuda().clone()
        changes[m]=sorted(different)
    write(run/'canonical_difference_audit.json',dict(changed_keys=changes,all_other_canonical_tensors_bitexact=True))
    native_weights=weights['native'];del weights;clear_cpu()
    images=read(Path(reg['pixel_run'])/'target_images.json')
    store=PixelRows(Path(reg['pixel_run'])/'target_pixels.npy')
    specs=read(run/'tasks.json');records=read(run/'records.json');smokes=[]
    done={(v['task_id'],v['corner']) for v in records}
    state=read(run/'state.json');state.update(status='smoke_running',no_active_GPU_job=False);write(run/'state.json',state)

    def task_inputs(spec):
        t=spec['task'];pixels=store.rows([images[k]['row'] for k in t['image_keys']])
        for k,row in zip(t['image_keys'],pixels): assert digest_array(row)==images[k]['pixel_sha256']
        bundles={};hashes={}
        for m,p in spec['adapters'].items():
            assert sha(p)==reg['input_hashes'][p]
            v=torch.load(p,map_location='cpu',weights_only=True)
            b=v['trained'] if m=='native' else v
            assert len(b)==145
            hashes[m]=parameter_hash(b,b.keys());bundles[m]={k:x.cuda() for k,x in b.items()}
        assert all(set(b)==set(bundles['native']) for b in bundles.values())
        model,params=new_model(native_weights,t['initialization_seed'],t['class_names'],run/'model_build.log')
        assert model.training
        names=[n for n in model.state_dict() if base.adaptation_group(n) is not None]
        assert set(names)==set(bundles['native'])
        initial_hash=parameter_hash({k:v.detach().cpu() for k,v in model.state_dict().items() if k in names},names)
        assert initial_hash==t['cached']['initial_adapters_sha256']
        initial={k:v.detach().clone() for k,v in model.state_dict().items()}
        # Imported attention replacements construct FP32 linear weights from
        # canonical FP16 Q/K/V. Match that exact load_state_dict conversion.
        for m in MODELS:
            patches[m]={k:v.to(dtype=initial[k].dtype) for k,v in patches[m].items()}
        for k,v in patches['native'].items(): assert initial[k].dtype==v.dtype and torch.equal(initial[k],v)
        return pixels,bundles,hashes,model,params,initial,names

    def forward(spec,source,adapter,model,params,initial,names,bundles,hashes,pixels,smoke):
        full=initial.copy();full.update(patches[source]);full.update(bundles[adapter])
        base.restore(model,full)
        actual=model.state_dict()
        assert set(actual)==set(full)
        for k,v in actual.items():
            assert v.shape==full[k].shape and v.dtype==full[k].dtype and torch.equal(v,full[k]),k
        del actual,full
        logits=base.predict(model,params,torch.from_numpy(pixels).cuda(),10).numpy()
        features=encode(model,params,pixels)
        assert logits.shape==(100,5) and features.shape==(100,512)
        assert np.isfinite(logits).all() and np.isfinite(features).all()
        if smoke:
            ref=spec['diagonals'][source];assert sha(ref['path'])==reg['input_hashes'][ref['path']]
            with np.load(ref['path']) as z:
                np.testing.assert_array_equal(logits,z[ref['logits']]);np.testing.assert_array_equal(features,z[ref['features']])
            smokes.append(dict(task_id=spec['task']['task_id'],model=source,logits_bitexact=True,features_bitexact=True))
            write(run/'smoke_progress.json',smokes);state['smoke_completed']=len(smokes)
        else:
            s='0' if source=='native' else source;a='0' if adapter=='native' else adapter;corner=f'S{s}_A{a}'
            path=run/'outputs'/f'{spec["task"]["task_id"]}__{corner}.npz';assert not path.exists()
            np.savez_compressed(path,joint_logits=logits,joint_features=features)
            records.append(dict(task_id=spec['task']['task_id'],dataset=spec['task']['dataset'],corner=corner,
                source=source,adapter=adapter,output=str(path.relative_to(run)),output_sha256=sha(path),
                adapter_tensors=len(names),loaded_adapter_sha256=hashes[adapter],full_unmerged_state_restored=True,
                query_labels_passed=False,new_training_fits=0))
            write(run/'records.json',records);state['crossed_outputs_completed']=len(records)
        state['GPU_worker_seconds']=time.monotonic()-begin;write(run/'state.json',state)

    for spec in [s for s in specs if s['task']['episode_id']==0]:
        pixels,bundles,hashes,model,params,initial,names=task_inputs(spec)
        for m in MODELS: forward(spec,m,m,model,params,initial,names,bundles,hashes,pixels,True)
        del pixels,bundles,hashes,model,params,initial,names;clear_cpu();torch.cuda.empty_cache()
    assert len(smokes)==16
    write(run/'gpu_smoke.json',dict(status='all16optimized_diagonal_logits_and_features_bitexact',rows=smokes,
        query_accuracy_opened=False,new_training_fits=0,seconds=time.monotonic()-begin,
        historical_diagonal_replays=16,total_diagonal_replays=32))
    state['status']='crossed_forwards_running';write(run/'state.json',state)
    for spec in specs:
        if all((spec['task']['task_id'],c) in done for c in CORNERS[4:]):continue
        pixels,bundles,hashes,model,params,initial,names=task_inputs(spec)
        for source in MODELS:
            for adapter in (MODELS[1:] if source=='native' else ['native']):
                s='0' if source=='native' else source;a='0' if adapter=='native' else adapter
                if (spec['task']['task_id'],f'S{s}_A{a}') in done:continue
                forward(spec,source,adapter,model,params,initial,names,bundles,hashes,pixels,False)
        del pixels,bundles,hashes,model,params,initial,names;clear_cpu();torch.cuda.empty_cache()
    store.close();assert len(records)==480
    write(run/'outputs_frozen_before_truth_join.json',dict(records_sha256=sha(run/'records.json'),
        crossed_outputs=480,diagonal_replays=16,prior_diagonal_replays=16,total_diagonal_replays=32,
        query_accuracy_opened=False,GPU_worker_seconds=time.monotonic()-begin,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),prior_crossed_outputs_reused_byteidentical=49))
    state.update(status='gpu_complete',no_active_GPU_job=True);write(run/'state.json',state);signal_off()


def supervise(run):
    reg,_=authorization(run)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='5'
    assert read(run/'state.json')['status']=='prepared' and not (run/'process.json').exists()
    prior=read(ORIGINAL/'process.json')
    assert prior['wall_seconds']==reg['prior_GPU_seconds']
    assert not Path(f'/proc/{prior["child_pid"]}').exists()
    allowance=reg['remaining_GPU_seconds'];assert allowance>30
    command=[sys.executable,str(Path(__file__).resolve()),'gpu','--run',str(run.relative_to(ROOT))]
    start=time.monotonic()
    with (run/'gpu_stdout.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        rec=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=command,
            started_unix=time.time(),prior_GPU_seconds=reg['prior_GPU_seconds'],
            continuation_GPU_seconds_cap=allowance,peak_child_RSS_bytes=prior['peak_child_RSS_bytes'],
            peak_observed_GPU_MiB=prior['peak_observed_GPU_MiB'],prior_process=prior)
        write(run/'process.json',rec);tick=0
        try:
            while child.poll() is None:
                try:
                    status=Path(f'/proc/{child.pid}/status').read_text().splitlines()
                    rss=next((x for x in status if x.startswith('VmRSS:')),None)
                    if rss:
                        used=int(rss.split()[1])*1024;rec['peak_child_RSS_bytes']=max(rec['peak_child_RSS_bytes'],used)
                        if used>8*1024**3:rec['resource_violation']='host_RSS'
                    if time.monotonic()-start>=allowance-6:rec['resource_violation']='cumulative_wall_time'
                    if tick%5==0:
                        raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=5)
                        for row in raw.splitlines():
                            pid,used=row.split(',')
                            if int(pid)==child.pid:
                                rec['peak_observed_GPU_MiB']=max(rec['peak_observed_GPU_MiB'],int(used))
                                if int(used)>5120:rec['resource_violation']='GPU_memory'
                        write(run/'process.json',rec)
                    if 'resource_violation' in rec:terminate(child)
                except FileNotFoundError:pass
                tick+=1;time.sleep(1)
        except BaseException as exc:
            rec['monitor_error']=dict(type=type(exc).__name__,message=str(exc));terminate(child)
        elapsed=time.monotonic()-start
        rec.update(status='completed' if child.returncode==0 and 'monitor_error' not in rec else 'failed',
            exit_code=child.returncode,continuation_wall_seconds=elapsed,
            wall_seconds=reg['prior_GPU_seconds']+elapsed)
        write(run/'process.json',rec)
    state=read(run/'state.json');state['no_active_GPU_job']=True
    if rec['status']!='completed':state['status']='gpu_failed';state['failures'].append(rec)
    write(run/'state.json',state)
    assert rec['status']=='completed','Preserve incomplete prefix;do not analyze or extend'
    assert rec['wall_seconds']<=2100
    env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']='';env.pop('LD_LIBRARY_PATH',None)
    post=dict(status='running_CPU_stages',stages=[],new_GPU_seconds=0);write(run/'postprocess.json',post)
    for stage in ['analyze','audit']:
        command=[sys.executable,str(ROOT/'scripts/analyze_source_identity_adapter_crossing.py'),stage,'--run',str(run.relative_to(ROOT))]
        start=time.monotonic()
        with (run/f'{stage}_stdout.log').open('x') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT,start_new_session=True)
            post['active_stage']=dict(name=stage,pid=child.pid);write(run/'postprocess.json',post)
            try:code=child.wait(timeout=180)
            except subprocess.TimeoutExpired:terminate(child);raise
        post['stages'].append(dict(name=stage,code=code,wall_seconds=time.monotonic()-start,stdout_sha256=sha(run/f'{stage}_stdout.log')))
        post.pop('active_stage',None);write(run/'postprocess.json',post)
        assert code==0,f'{stage}failed;preserve outputs'
    post['status']='analysis_and_audit_complete';write(run/'postprocess.json',post);print(post,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','supervise','gpu']);parser.add_argument('--run')
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='gpu':gpu(ROOT/args.run)
    else:supervise(ROOT/args.run)
