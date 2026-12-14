"""Numerical recovery: retry FP16-overflow batches at lower scale,never skip updates.

The original program/registration remain immutable. No completed source or target
fit exists in the interrupted attempt. Reuse its exact native baseline replays.
"""
import argparse
import copy
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

import source_task_direction_kd as core
from source_visual_relation_kd import ROOT,read,write,sha,new_model,encode,canonical_merge
from resume_source_visual_relation_kd import PixelRows,clear_cpu,fit_one
from run_observer_readout_match import unit


def inner_fit(run,cfg,original,condition,store,schedule,smoke=False,stress=False):
    import torch
    import compare_adaptation as base
    begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
    model,params=new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log');initial=base.snapshot(model)
    for n,p in model.named_parameters():p.requires_grad_(n.startswith('image_encoder.') and 'lora_' in n)
    named={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(named)==72
    opt=torch.optim.AdamW(list(named.values()),lr=cfg['source']['lr'],weight_decay=cfg['source']['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',init_scale=2**24 if stress else 256,growth_interval=2000)
    labels=unit(np.eye(5)[np.repeat(np.arange(5),5)]).astype(np.float32)
    base.set_seed(cfg['source']['dropout_seed']);losses=[];gradnorm=[];retries=[]
    steps=cfg['budget']['source_smoke_steps_per_arm'] if smoke else cfg['source']['steps']
    for step in range(steps):
        pixels=store.rows(schedule['indices'][step]);target=labels if condition=='labels' else schedule['teacher_directions'][step]
        if condition=='within_class_shuffle':target=target[schedule['permutations'][step]]
        target=torch.from_numpy(np.array(target,copy=True)).cuda();rng_cpu=torch.get_rng_state();rng_cuda=torch.cuda.get_rng_state()
        attempt=0;first_loss=None
        while True:
            opt.zero_grad(set_to_none=True);feature=core.forward_chunks(model,params,pixels)
            pred=core.direction_torch(core.task_torch(feature));loss=(pred-target).square().mean();assert bool(torch.isfinite(loss))
            value=float(loss.detach())
            if first_loss is None:first_loss=value
            else:assert value==first_loss,'Overflow retry changed the forward/dropout program.'
            scaler.scale(1000*loss).backward();scaler.unscale_(opt)
            missing=[n for n,p in named.items() if p.grad is None]
            if missing:raise RuntimeError('Missing gradients:'+repr(missing))
            bad=[n for n,p in named.items() if not bool(torch.isfinite(p.grad).all())]
            if not bad:break
            # GradScaler skips only this numerical attempt;prove no model/optimizer update.
            before={n:p.detach().clone() for n,p in named.items()}
            old_steps={id(p):float(opt.state[p].get('step',0)) for p in opt.state}
            old_scale=float(scaler.get_scale());scaler.step(opt);scaler.update();new_scale=float(scaler.get_scale())
            assert new_scale==old_scale/2
            for n,p in named.items():assert torch.equal(before[n],p.detach())
            assert old_steps=={id(p):float(opt.state[p].get('step',0)) for p in opt.state}
            retries.append(dict(step=step,attempt=attempt,scale_before=old_scale,scale_after=new_scale,
                 nonfinite_names=bad,missing_gradients=False,same_forward_loss=True,parameters_unchanged=True,optimizer_steps_unchanged=True))
            if not smoke:write(run/f'source_{condition}_AMP_retries.json',retries)
            attempt+=1;assert attempt<=(32 if stress else 16),'Exceeded declared numerical retry cap.'
            torch.set_rng_state(rng_cpu);torch.cuda.set_rng_state(rng_cuda)
            del before,feature,pred,loss;params.aux_container={}
        gn=float(torch.stack([p.grad.float().square().sum() for p in named.values()]).sum().sqrt())
        scaler.step(opt);scaler.update();losses.append(value);gradnorm.append(gn)
        del pixels,target,feature,pred,loss;params.aux_container={}
        if not smoke and (step+1)%128==0:
            write(run/f'source_{condition}_progress.json',dict(steps=step+1,planned=steps,loss=losses[-1],AMP_retries=len(retries),seconds=time.monotonic()-begin))
            print(dict(stage='source',condition=condition,steps=step+1,planned=steps,AMP_retries=len(retries)),flush=True)
    optsteps=[int(v['step']) for v in opt.state.values()];assert min(optsteps)==max(optsteps)==steps
    trained=base.snapshot(model)
    for n in initial:
        if n not in named:torch.testing.assert_close(trained[n],initial[n],rtol=0,atol=0)
    assert any(not torch.equal(initial[n],trained[n]) for n in named if n.endswith('lora_B'))
    merged,deltas=canonical_merge(original,model)
    first=store.rows(list(range(10)));oldfeature=encode(model,params,first)
    fresh,fp=new_model(merged,0,['object']*5,run/'model_build.log');np.testing.assert_array_equal(oldfeature,encode(fresh,fp,first))
    del fresh,fp,first;clear_cpu();torch.cuda.empty_cache()
    record=dict(condition=condition,steps=steps,losses=losses,gradient_norms=gradnorm,trainable_names=list(named),frozen_parameters_exact=True,
         merged_feature_bitexact=True,source_query_label_targets_used=condition=='labels',source_support_labels_used=True,
         source_query_class_labels_used_for_task_sampling=True,source_query_class_labels_used_for_control_permutation=condition=='within_class_shuffle',
         target_images_passed=False,checkpointed_chunks=5,delta_records=deltas,AMP_retries=retries,AMP_retry_count=len(retries),
         final_scale=float(scaler.get_scale()),successful_optimizer_steps_range=[min(optsteps),max(optsteps)],
         numerical_recovery=True,runtime_seconds=time.monotonic()-begin,peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    adapter={n:trained[n].clone() for n in named} if smoke else None
    if not smoke:
        torch.save({n:trained[n] for n in named},run/f'source_{condition}_adapter.pt');torch.save(merged,run/f'source_{condition}_canonical.pt')
        features={};parent=ROOT/cfg['parent_run']
        for sp in ['train','validation']:
            pixelstore=PixelRows(parent/f'{sp}_pixels.npy');features[sp]=core.encode_store(model,params,pixelstore);pixelstore.close()
        np.savez_compressed(run/f'source_{condition}_features.npz',**features)
        record['output_hashes']={p.name:sha(p) for p in [run/f'source_{condition}_adapter.pt',run/f'source_{condition}_canonical.pt',run/f'source_{condition}_features.npz']}
        record['runtime_seconds']=time.monotonic()-begin;write(run/f'source_{condition}_record.json',record);del features
    del model,params,initial,trained,named,opt,scaler;clear_cpu();torch.cuda.empty_cache()
    return merged,record,adapter


def stable_fit(run,cfg,original,condition,store,schedule,smoke=False):
    import torch
    merged,record,adapter=inner_fit(run,cfg,original,condition,store,schedule,smoke)
    if smoke and condition=='labels':
        stress_weights,sr,sa=inner_fit(run,cfg,original,condition,store,schedule,smoke=True,stress=True)
        assert sr['AMP_retry_count']>0
        error=0.
        for n,v in adapter.items():
            error=max(error,float((v-sa[n]).abs().max()));torch.testing.assert_close(v,sa[n],rtol=1e-4,atol=1e-5)
        record['overflow_stress']=dict(status='passed',AMP_retry_count=sr['AMP_retry_count'],steps=sr['steps'],
              final_scale=sr['final_scale'],max_adapter_error=error,adapter_atol=1e-5,adapter_rtol=1e-4,
              all_retries_parameter_optimizer_unchanged=all(r['parameters_unchanged'] and r['optimizer_steps_unchanged'] for r in sr['AMP_retries']),
              all_retries_same_forward_loss=all(r['same_forward_loss'] for r in sr['AMP_retries']))
        del stress_weights,sa;clear_cpu()
    return merged,record


def register(run):
    process=read(run/'process.json');state=read(run/'state.json')
    assert process['status']=='failed' and state['source_conditions_completed']==[] and state['target_fits_completed']==0
    assert not Path(f"/proc/{process['child_pid']}").exists()
    assert read(run/'gpu_smoke.json')['status']=='passed'
    assert not (run/'recovery_registration.json').exists()
    for f in ['process.json','state.json','gpu_smoke.json']:shutil.copy2(run/f,run/('attempt01_'+f))
    cfg=core.check(run,full=True)['config'];remaining=cfg['budget']['GPU_total_seconds']-process['wall_seconds'];assert remaining>0
    paths=[run/'registration.json',run/'attempt01_process.json',run/'attempt01_state.json',run/'attempt01_gpu_smoke.json',Path(__file__),ROOT/'scripts/audit_source_task_direction_recovery.py']
    paths += list((run/'outputs').glob('*__baseline_replay.npz'))+list((run/'adapters').glob('*__baseline_replay.pt'))
    assert len(list((run/'outputs').glob('*__baseline_replay.npz')))==4
    write(run/'recovery_registration.json',dict(status='registered_before_recovery_GPU',UTC=datetime.now(timezone.utc).isoformat(),
          input_hashes={str(p):sha(p) for p in paths},prior_process_wall_seconds=process['wall_seconds'],remaining_seconds=remaining,
          interrupted_update_count='Unknown;no fabricated step count. No complete formal fit exists.',
          amendment='Use ordinary dynamic loss scaling with exact same-batch RNG-preserving retries for nonfinite gradients. Never skip a prescribed update or source image;missing gradients still abort.',
          preserved='All512successful updates/arm,source data/targets/sampling,optimizer/lr/loss,normal FP16encoder/FP32solve,checkpoints,targetprogram and seeds unchanged.',
          retry_limits=dict(formal=16,stress=32),baseline_replays='Reuse original four bitexact native100step replays;recheck saved arrays in the unchanged core smoke loop.',
          stress_smoke='Two updates from standard256and2^24initial scales;forceoverflow,verify same-loss/unchanged-parameters/unchanged-optimizer retries and adapter agreement1e-5atol1e-4rtol.',
          source_fits_restart_from_original_initialization=True,new_target_outcomes_read=False,source_outputs_complete=0,target_outputs_complete=0,
          method_or_hyperparameter_tuning=False,goal_complete=False))
    shutil.copy2(__file__,run/'source_code/resume_source_task_direction_kd.py')
    shutil.copy2(ROOT/'scripts/audit_source_task_direction_recovery.py',run/'source_code/audit_source_task_direction_recovery.py')
    state.update(status='registered',no_active_GPU_job=True);state['technical_recovery']='Registered;failed attempt archived;all formal fits restart.';write(run/'state.json',state)
    print({'recovery_registered':True,'remaining_seconds':remaining},flush=True)


def gpu(run):
    recovery=read(run/'recovery_registration.json')
    for p,h in recovery['input_hashes'].items():assert sha(p)==h,p
    original_check=core.check;original_write=core.write
    def checked(path,full=False):
        reg=original_check(path,full);reg=copy.deepcopy(reg);reg['config']['budget']['GPU_total_seconds']=recovery['remaining_seconds'];return reg
    def replay_or_fit(run,task,condition,weights,pixels,cfg):
        if condition!='baseline_replay':return fit_one(run,task,condition,weights,pixels,cfg)
        out=run/'outputs'/f"{task['task_id']}__baseline_replay.npz";assert sha(out)==recovery['input_hashes'][str(out)]
        return dict(output=str(out.relative_to(run)),runtime_seconds=0.,reused_prior_bitexact_baseline=True)
    def annotated_write(path,value):
        if Path(path)==run/'gpu_smoke.json':
            value['baseline_replays_reused_from']='attempt01_gpu_smoke.json';value['new_baseline_training_fits']=0
            value['source_precision_recovery']=True;value['prior_smoke_sha256']=sha(run/'attempt01_gpu_smoke.json')
        return original_write(path,value)
    core.check=checked;core.source_fit=stable_fit;core.fit_one=replay_or_fit;core.write=annotated_write
    core.gpu(run)


def supervise(run):
    recovery=read(run/'recovery_registration.json');cfg=read(run/'registration.json')['config'];begin=time.monotonic()
    with (run/'recovery_stdout.log').open('x') as log:
        command=[sys.executable,str(Path(__file__).resolve()),'gpu','--run',str(run.relative_to(ROOT))]
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=command,started_unix=time.time(),
              prior_process_wall_seconds=recovery['prior_process_wall_seconds'],remaining_seconds=recovery['remaining_seconds'],
              peak_child_RSS_bytes=read(run/'attempt01_process.json')['peak_child_RSS_bytes'],host_RSS_cap_bytes=cfg['budget']['host_RSS_GiB']*1024**3)
        write(run/'process.json',receipt);print({'recovery_worker_started':child.pid,'remaining_seconds':recovery['remaining_seconds']},flush=True)
        while child.poll() is None:
            try:
                s=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in s.splitlines() if x.startswith('VmRSS:')))*1024
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>receipt['host_RSS_cap_bytes']:receipt['resource_violation']='host_RSS'
                if time.monotonic()-begin>recovery['remaining_seconds']:receipt['resource_violation']='total_wall_time'
                if 'resource_violation' in receipt:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            except FileNotFoundError:pass
            time.sleep(2)
        receipt.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,
              recovery_wall_seconds=time.monotonic()-begin,wall_seconds=recovery['prior_process_wall_seconds']+time.monotonic()-begin)
        write(run/'process.json',receipt);write(run/'recovery_process.json',receipt)
        state=read(run/'state.json');state['GPU_seconds']=receipt['wall_seconds']
        if child.returncode:
            state.update(status='gpu_failed',no_active_GPU_job=True);state['failures'].append(dict(type='recovery_terminal',exit_code=child.returncode,resource_violation=receipt.get('resource_violation')))
        write(run/'state.json',state);print(receipt,flush=True);sys.exit(0 if child.returncode==0 else 1)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','gpu','supervise']);p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    if args.stage=='register':register(run);return
    if args.stage=='supervise':supervise(run);return
    try:gpu(run)
    except BaseException as e:
        state=read(run/'state.json');state.update(status='gpu_failed',no_active_GPU_job=True)
        state['failures'].append(dict(type=type(e).__name__,message=str(e),UTC=datetime.now(timezone.utc).isoformat()));write(run/'state.json',state);raise


if __name__=='__main__':main()
