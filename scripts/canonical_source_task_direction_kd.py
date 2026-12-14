"""Numerical amendment: FP32 source gradients and exact canonical mixed deployment.

All four failed numerical attempts and their immutable code/registrations are retained.
All three formal source arms restart;no completed formal fit or target outcome exists.
"""
import argparse
import copy
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

import source_task_direction_kd as core
import resume_source_task_direction_kd as prior
from source_visual_relation_kd import ROOT,read,write,sha,new_model,encode,canonical_merge
from resume_source_visual_relation_kd import PixelRows,clear_cpu
from run_observer_readout_match import unit


def forward(model,params,pixels,chunk=5,checkpointed=True):
    import torch
    from torch.utils.checkpoint import checkpoint
    def fn(x):
        params.aux_container={}
        with torch.amp.autocast('cuda',enabled=False):return model.image_encoder(x.float(),params).float()
    out=[]
    for lo in range(0,len(pixels),chunk):
        x=torch.from_numpy(np.array(pixels[lo:lo+chunk],copy=True)).cuda()
        out.append(checkpoint(fn,x,use_reentrant=False,preserve_rng_state=True) if checkpointed else fn(x))
    return torch.cat(out)


def checkpoint_smoke(run,original,pixels,target):
    import torch
    import compare_adaptation as base
    model,params=new_model(original,20261023,['object']*5,run/'model_build.log');model.image_encoder.float()
    for n,p in model.named_parameters():p.requires_grad_(n.startswith('image_encoder.') and 'lora_' in n)
    saved=None;maximum=0.;good={}
    for enabled in [False,True]:
        model.zero_grad(set_to_none=True);base.set_seed(20261024);f=forward(model,params,pixels[:2],chunk=1,checkpointed=enabled)
        weights=torch.linspace(-.1,.1,f.numel(),device='cuda').reshape_as(f);(f*weights).sum().backward()
        g={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        if not enabled:saved=f.detach().cpu().numpy();good=g
        else:
            np.testing.assert_array_equal(saved,f.detach().cpu().numpy())
            for n,v in g.items():maximum=max(maximum,float((v-good[n]).abs().max()));torch.testing.assert_close(v,good[n],atol=1e-7,rtol=1e-5)
        del f,weights,g
    del model,params,good;clear_cpu();torch.cuda.empty_cache()
    return dict(status='passed',source_precision='FP32',encoder_images=2,plain_checkpoint_features_bitexact=True,
                max_gradient_error=maximum,gradient_atol=1e-7,gradient_rtol=1e-5)


def inner_fit(run,cfg,original,condition,store,schedule,smoke=False,large_scale=False):
    import torch
    import compare_adaptation as base
    begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
    model,params=new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log')
    deployment_dtypes={n:p.dtype for n,p in model.image_encoder.named_parameters()};model.image_encoder.float()
    initial=base.snapshot(model)
    for n,p in model.named_parameters():p.requires_grad_(n.startswith('image_encoder.') and 'lora_' in n)
    named={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(named)==72 and all(p.dtype==torch.float32 for p in named.values())
    opt=torch.optim.AdamW(list(named.values()),lr=cfg['source']['lr'],weight_decay=cfg['source']['weight_decay'])
    labels=unit(np.eye(5)[np.repeat(np.arange(5),5)]).astype(np.float32)
    base.set_seed(cfg['source']['dropout_seed']);losses=[];gradnorm=[];scale=65536. if large_scale else 1.
    steps=cfg['budget']['source_smoke_steps_per_arm'] if smoke else cfg['source']['steps']
    for step in range(steps):
        pixels=store.rows(schedule['indices'][step]);target=labels if condition=='labels' else schedule['teacher_directions'][step]
        if condition=='within_class_shuffle':target=target[schedule['permutations'][step]]
        target=torch.from_numpy(np.array(target,copy=True)).cuda();opt.zero_grad(set_to_none=True)
        feature=forward(model,params,pixels);pred=core.direction_torch(core.task_torch(feature));loss=(pred-target).square().mean()
        assert bool(torch.isfinite(loss));(1000*loss*scale).backward()
        for n,p in named.items():
            assert p.grad is not None,n;p.grad.div_(scale);assert bool(torch.isfinite(p.grad).all()),n
        gn=float(torch.stack([p.grad.square().sum() for p in named.values()]).sum().sqrt());assert np.isfinite(gn)
        opt.step();losses.append(float(loss.detach()));gradnorm.append(gn)
        del pixels,target,feature,pred,loss;params.aux_container={}
        if not smoke and (step+1)%128==0:
            write(run/f'source_{condition}_progress.json',dict(steps=step+1,planned=steps,loss=losses[-1],source_precision='FP32',seconds=time.monotonic()-begin))
            print(dict(stage='source',condition=condition,steps=step+1,planned=steps,precision='FP32'),flush=True)
    optsteps=[int(v['step']) for v in opt.state.values()];assert min(optsteps)==max(optsteps)==steps
    trained=base.snapshot(model)
    for n in initial:
        if n not in named:torch.testing.assert_close(trained[n],initial[n],atol=0,rtol=0)
    assert any(not torch.equal(initial[n],trained[n]) for n in named if n.endswith('lora_B'))
    merged,deltas=canonical_merge(original,model)
    # Original apply_lora creates FP32 q/k/v Linear weights from FP16 canonical tensors.
    # Merge in FP32, then apply the original canonical storage quantization before
    # restoring module dtypes. Merely restoring FP32 module dtypes misses this step.
    model.eval()
    for i,block in enumerate(model.image_encoder.transformer.resblocks):
        key=f'visual.transformer.resblocks.{i}.attn.in_proj_weight'
        for part in ['q','k','v']:
            layer=getattr(block.attn,part+'_proj')
            layer.weight.data=layer.weight.data.to(original[key].dtype)
    for n,p in model.image_encoder.named_parameters():p.data=p.data.to(dtype=deployment_dtypes[n])
    first=store.rows(list(range(10)));deployed=encode(model,params,first)
    fresh,fp=new_model(merged,0,['object']*5,run/'model_build.log');canonical_feature=encode(fresh,fp,first)
    reference=dict(fresh.image_encoder.named_parameters())
    for n,p in model.image_encoder.named_parameters():
        if 'lora_' not in n:
            assert p.dtype==reference[n].dtype,n;torch.testing.assert_close(p,reference[n],atol=0,rtol=0)
    np.testing.assert_array_equal(deployed,canonical_feature)
    del fresh,fp,first,reference;clear_cpu();torch.cuda.empty_cache()
    record=dict(condition=condition,steps=steps,losses=losses,gradient_norms=gradnorm,trainable_names=list(named),frozen_parameters_exact=True,
         merged_feature_bitexact=True,deployment_base_parameters_bitexact=True,source_forward_precision='FP32',source_task_solve_precision='FP32',source_deployment_precision='original_CLIP_mixed_precision',
         deployment_parameter_dtypes={n:str(t) for n,t in deployment_dtypes.items()},
         canonical_storage_quantization=True,canonical_projection_dtype=str(original['visual.transformer.resblocks.0.attn.in_proj_weight'].dtype),source_AMP_enabled=False,source_loss_scale=scale,successful_optimizer_steps_range=[min(optsteps),max(optsteps)],
         source_query_label_targets_used=condition=='labels',source_support_labels_used=True,
         source_query_class_labels_used_for_task_sampling=True,source_query_class_labels_used_for_control_permutation=condition=='within_class_shuffle',
         target_images_passed=False,checkpointed_chunks=5,delta_records=deltas,numerical_recovery=True,
         runtime_seconds=time.monotonic()-begin,peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    adapter={n:trained[n].clone() for n in named} if smoke else None
    if not smoke:
        torch.save({n:trained[n] for n in named},run/f'source_{condition}_adapter.pt');torch.save(merged,run/f'source_{condition}_canonical.pt')
        features={};parent=ROOT/cfg['parent_run']
        for sp in ['train','validation']:
            st=PixelRows(parent/f'{sp}_pixels.npy');features[sp]=core.encode_store(model,params,st);st.close()
        np.savez_compressed(run/f'source_{condition}_features.npz',**features)
        record['output_hashes']={p.name:sha(p) for p in [run/f'source_{condition}_adapter.pt',run/f'source_{condition}_canonical.pt',run/f'source_{condition}_features.npz']}
        record['runtime_seconds']=time.monotonic()-begin;write(run/f'source_{condition}_record.json',record);del features
    del model,params,initial,trained,named,opt;clear_cpu();torch.cuda.empty_cache();return merged,record,adapter


def fit(run,cfg,original,condition,store,schedule,smoke=False):
    import torch
    weights,record,adapter=inner_fit(run,cfg,original,condition,store,schedule,smoke)
    if smoke and condition=='labels':
        ww,rr,aa=inner_fit(run,cfg,original,condition,store,schedule,smoke=True,large_scale=True);error=0.
        for n,v in adapter.items():error=max(error,float((v-aa[n]).abs().max()));torch.testing.assert_close(v,aa[n],atol=1e-7,rtol=1e-5)
        record['FP32_scale_homogeneity']=dict(status='passed',scales=[1,65536],steps=rr['steps'],max_adapter_error=error,adapter_atol=1e-7,adapter_rtol=1e-5)
        del ww,aa;clear_cpu()
    return weights,record


def register(run):
    process=read(run/'process.json');state=read(run/'state.json');assert process['status']=='failed'
    assert state['source_conditions_completed']==[] and state['target_fits_completed']==0 and not Path(f"/proc/{process['child_pid']}").exists()
    assert not (run/'canonical_recovery_registration.json').exists()
    for f in ['process.json','state.json']:shutil.copy2(run/f,run/('attempt04_'+f))
    cfg=core.check(run,full=True)['config'];remaining=cfg['budget']['GPU_total_seconds']-process['wall_seconds'];assert remaining>0
    paths=[run/'registration.json',run/'FP32_recovery_registration.json',run/'FP32_dtype_recovery_registration.json',
           ROOT/'scripts/fp32_source_task_direction_kd.py',ROOT/'scripts/audit_source_task_direction_FP32.py',
           run/'attempt01_process.json',run/'attempt04_process.json',run/'attempt04_state.json',run/'attempt01_gpu_smoke.json',
           Path(__file__),ROOT/'scripts/resume_source_task_direction_kd.py',ROOT/'scripts/audit_source_task_direction_canonical.py']
    paths+=list((run/'outputs').glob('*__baseline_replay.npz'))+list((run/'adapters').glob('*__baseline_replay.pt'))
    write(run/'canonical_recovery_registration.json',dict(status='registered_before_canonical_recovery_GPU',UTC=datetime.now(timezone.utc).isoformat(),
          input_hashes={str(p):sha(p) for p in paths},prior_process_wall_seconds=process['wall_seconds'],remaining_seconds=remaining,
          amendment='All source arms train in FP32 without AMP. Merge FP32 LoRA,quantize qkv base tensors through the original canonical storage dtype,then restore original module dtypes. apply_lora creates FP32 qkv modules from FP16 stored tensors,so module dtype restoration alone is insufficient. Keep exact parameter/feature replay requirements and unchanged task/data/optimizer/loss/steps/RNG/target program.',
          reason='Preserve all four failures:nonfiniteFP16gradients;FP16scale-dependentupdates;indiscriminate halfcasting;then missing canonical storage quantization for FP32 LoRA projection modules. Fourth failure maximum parameter error6.020069e-5. No completed formal source fit or target fit exists. Correct implementation without relaxing tolerances.',
          new_checks='FP32 plain/checkpoint encoder gradient parity on2images;full50image two-update scale1versus65536 adapter equivalence1e-7atol1e-5rtol;canonical FP16 deployment bitexactness.',
          preserved='Same512successful steps/arm,AdamWlr2e-4wd.01,unit-scoreloss1000,schedule/labels/teacher/shuffle,all80target tasks,seeds100steps and originalCLIPmixedtargetprecision.',
          baseline_replays='Reuse and recheck all four original bitexact100step native replays;no target program change.',
          source_fits_restart_from_original_initialization=True,new_target_outcomes_read=False,source_outputs_complete=0,target_outputs_complete=0,
          incomplete_original_update_count='Unknown;not fabricated.',method_tuned_on_performance=False,goal_complete=False))
    for p in [Path(__file__),ROOT/'scripts/audit_source_task_direction_canonical.py']:shutil.copy2(p,run/'source_code'/p.name)
    state.update(status='registered',no_active_GPU_job=True,technical_recovery='FP32source;canonical storage quantization then original module deployment dtypes;four failed attempts preserved;all formal fits restart.');write(run/'state.json',state)
    print({'canonical_recovery_registered':True,'remaining_seconds':remaining},flush=True)


def gpu(run):
    original_read=prior.read;original_write=core.write
    def adapted_read(path):return read(run/'canonical_recovery_registration.json') if Path(path)==run/'recovery_registration.json' else original_read(path)
    def annotated_write(path,value):
        if Path(path)==run/'gpu_smoke.json':value['actual_source_precision']='FP32train/originalCLIPmixeddeployment';value['precision_registration']='canonical_recovery_registration.json'
        return original_write(path,value)
    prior.read=adapted_read;prior.stable_fit=fit;core.checkpoint_smoke=checkpoint_smoke;core.write=annotated_write
    prior.gpu(run)


def supervise(run):
    reg=read(run/'canonical_recovery_registration.json');cfg=read(run/'registration.json')['config'];start=time.monotonic()
    with (run/'canonical_recovery_stdout.log').open('x') as log:
        command=[sys.executable,str(Path(__file__).resolve()),'gpu','--run',str(run.relative_to(ROOT))]
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=command,started_unix=time.time(),
                     prior_process_wall_seconds=reg['prior_process_wall_seconds'],remaining_seconds=reg['remaining_seconds'],
                     peak_child_RSS_bytes=read(run/'attempt04_process.json')['peak_child_RSS_bytes'],host_RSS_cap_bytes=cfg['budget']['host_RSS_GiB']*1024**3)
        write(run/'process.json',receipt);print({'canonical_worker_started':child.pid,'remaining_seconds':reg['remaining_seconds']},flush=True)
        while child.poll() is None:
            try:
                s=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in s.splitlines() if x.startswith('VmRSS:')))*1024
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>receipt['host_RSS_cap_bytes']:receipt['resource_violation']='host_RSS'
                if time.monotonic()-start>reg['remaining_seconds']:receipt['resource_violation']='total_wall_time'
                if 'resource_violation' in receipt:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            except FileNotFoundError:pass
            time.sleep(2)
        receipt.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,
             canonical_recovery_wall_seconds=time.monotonic()-start,wall_seconds=reg['prior_process_wall_seconds']+time.monotonic()-start)
        write(run/'process.json',receipt);write(run/'canonical_recovery_process.json',receipt)
        state=read(run/'state.json');state['GPU_seconds']=receipt['wall_seconds']
        if child.returncode:
            state.update(status='gpu_failed',no_active_GPU_job=True);state['failures'].append(dict(type='FP32_recovery_terminal',exit_code=child.returncode,resource_violation=receipt.get('resource_violation')))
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
