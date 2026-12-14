"""Infrastructure-only activation recomputation for the fixed target comparison.

Never modify imported baseline files or scientific settings. Each visual block
retains its original index during recomputation (block0 has an active baseline
entropy/temperature branch);dropout RNG is preserved. Numerical parity is required.
"""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import source_shared_label_target as target
from source_visual_relation_kd import ROOT,read,write,sha,new_model,encode
from resume_source_visual_relation_kd import PixelRows,clear_cpu,is_live


def wrap_visual_blocks(model):
    import torch
    from torch.utils.checkpoint import checkpoint
    for index,block in enumerate(model.image_encoder.transformer.resblocks):
        original=block.forward
        def wrapped(x,is_visual=False,params=None,_original=original,_index=index):
            if not block_training(params,is_visual) or not torch.is_grad_enabled():
                return _original(x,is_visual,params)
            def fn(value):
                saved=params.aux_container.get('visual_block_id')
                params.aux_container['visual_block_id']=_index
                try:return _original(value,is_visual,params)
                finally:params.aux_container['visual_block_id']=saved
            return checkpoint(fn,x,use_reentrant=False,preserve_rng_state=True)
        # Mode is read from the owning model:its train/eval lifecycle is unchanged.
        def block_training(params,is_visual,_model=model):
            return _model.training and is_visual
        block.forward=wrapped

def checkpoint_fit(run, task, condition, weights, pixels, cfg, smoke=False):
    import torch
    import compare_adaptation as base
    from run_support_seed_diagnostic import parameter_hash
    begin = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    model, params = new_model(weights, task['initialization_seed'], task['class_names'], run/'resume_model_build.log')
    wrap_visual_blocks(model)
    initial = base.snapshot(model); names = [n for n in initial if base.adaptation_group(n) is not None]
    initial_hash = parameter_hash(initial, names)
    assert initial_hash == task['cached']['initial_adapters_sha256']
    frozen = encode(model, params, pixels)
    initial_logits = base.predict(model, params, torch.from_numpy(pixels).cuda(), 10).numpy()
    base.restore(model, initial)
    info = base.train_support(model, params, torch.from_numpy(pixels[:25]).cuda(), torch.arange(5, device='cuda').repeat_interleave(5),
                              'joint', 100, task['optimizer_seed'])
    trained = base.snapshot(model)
    for name in initial:
        if base.adaptation_group(name) is None:
            torch.testing.assert_close(trained[name], initial[name], atol=0, rtol=0)
    logits = base.predict(model, params, torch.from_numpy(pixels).cuda(), 10).numpy()
    adapted = encode(model, params, pixels)
    arrays = dict(frozen_features=frozen, initial_logits=initial_logits, joint_logits=logits, joint_features=adapted)
    if smoke:
        old = next(r for r in read(run/'pre_resume_target_records.json') if (r['task_id'],r['condition']) == (task['task_id'],condition))
        with np.load(run/old['output']) as z:
            for key, value in arrays.items():np.testing.assert_array_equal(value, z[key])
        write(run/'resume_gpu_smoke.json', dict(status='passed', task_id=task['task_id'], condition=condition, steps=100,
              all_four_outputs_bitexact=True, initial_adapters_bitexact=True, query_labels_passed=False,
              runtime_seconds=time.monotonic()-begin, peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    else:
        out = run/'outputs'/f'{task["task_id"]}__{condition}.npz'; adapter = run/'adapters'/f'{task["task_id"]}__{condition}.pt'
        interrupted = run/'interrupted_attempts'; interrupted.mkdir(exist_ok=True)
        for path in [out, adapter]:
            if path.exists():
                archived = interrupted/path.name; assert not archived.exists(); shutil.move(path, archived)
        np.savez_compressed(out, **arrays); torch.save({n:trained[n] for n in names}, adapter)
        torch.cuda.synchronize()
        info.update(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],condition=condition,
                    initialization_seed=task['initialization_seed'],optimizer_seed=task['optimizer_seed'],
                    output=str(out.relative_to(run)),output_sha256=sha(out),adapters=str(adapter.relative_to(run)),adapters_sha256=sha(adapter),
                    initial_adapters_sha256=initial_hash, frozen_parameters_exact=True,target_adaptive_initialization_matched=True,
                    source_delta_baked_into_base=True,teacher_at_query=False,query_labels_passed=False,
                    options={k:v for k,v in vars(params).items() if k!='aux_container'},
                    runtime_seconds=time.monotonic()-begin,peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    technical_resume=True, visual_block_activation_checkpointing=True,checkpoint_preserves_rng=True,reader='bounded byte-identical NPY rows')
    del model, params, initial, trained, frozen, initial_logits, logits, adapted, arrays
    clear_cpu(); torch.cuda.empty_cache()
    return info


def cpu_smoke():
    import copy
    from types import SimpleNamespace
    import torch
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__();self.linear=torch.nn.Linear(7,7);self.drop=torch.nn.Dropout(.25)
        def forward(self,x,is_visual=False,params=None):
            if params.aux_container['visual_block_id']==0:x=x*1.1
            params.aux_container['x_beforeattn']=x
            return x+self.drop(self.linear(x).relu())
    torch.manual_seed(20261101);blocks=torch.nn.ModuleList([Block() for _ in range(4)])
    def make(bs):return SimpleNamespace(training=True,image_encoder=SimpleNamespace(transformer=SimpleNamespace(resblocks=bs)))
    plain=make(blocks);cp=make(copy.deepcopy(blocks));wrap_visual_blocks(cp)
    x=torch.randn(3,2,7);out={};grads={};rng={}
    for name,model in [('plain',plain),('checkpoint',cp)]:
        params=SimpleNamespace(aux_container={});z=x.clone();torch.manual_seed(20261102)
        for i,b in enumerate(model.image_encoder.transformer.resblocks):
            params.aux_container['visual_block_id']=i;z=b(z,True,params)
        z.square().mean().backward();out[name]=z.detach().clone();grads[name]=[v.grad.clone() for b in model.image_encoder.transformer.resblocks for v in b.parameters()];rng[name]=torch.get_rng_state()
    torch.testing.assert_close(out['plain'],out['checkpoint'],atol=0,rtol=0)
    for x,y in zip(grads['plain'],grads['checkpoint']):torch.testing.assert_close(x,y,atol=0,rtol=0)
    assert torch.equal(rng['plain'],rng['checkpoint'])
    return dict(status='passed',output_and_all_parameter_gradients_bitexact=True,first_block_conditional_index_preserved=True,dropout_RNG_after_backward_bitexact=True,input_requires_grad=False)


def register_trial(run):
    import copy
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    target.check(run);cfg=target.source.check(run)['config'];s=read(run/'state.json');w=read(run/'continuation_process.json')
    assert s['status']=='source_complete' and s['target_fits_completed']==0
    assert not (run/'target_process.json').exists()
    assert w['status']=='waiting_for_GPU6_free_memory' and not w.get('active_child_pid')
    pid=w['watcher_pid'];assert is_live(pid)
    # Freeze our idle observer before checking for a scheduling handoff race.
    os.kill(pid,signal.SIGSTOP)
    try:
        assert not Path(f'/proc/{pid}/task/{pid}/children').read_text().strip(),'Observer had an active child;do not replace it.'
        assert read(run/'continuation_process.json')['status']=='waiting_for_GPU6_free_memory'
        assert not (run/'target_process.json').exists()
        assert not (run/'checkpoint_trial_registration.json').exists()
        proof=cpu_smoke();write(run/'checkpoint_CPU_smoke.json',proof)
        oldpath=run/'pre_checkpoint_continuation_process.json';assert not oldpath.exists();shutil.copy2(run/'continuation_process.json',oldpath)
        first=next(t for t in read(run/'tasks.json') if t['dataset']=='CropDiseases' and t['episode_id']==0)
        reference=ROOT/cfg['parent_run']/'adapters'/f"{first['task_id']}__baseline_replay.pt"
        assert reference.exists()
        files=[Path(__file__),run/'target_registration.json',run/'checkpoint_CPU_smoke.json',reference,oldpath,
               ROOT/'scripts/source_shared_label_target.py',ROOT/'scripts/resume_source_visual_relation_kd.py',
               ROOT/'clip_baseline/clip/model.py',ROOT/'clip_baseline/loralib/layers.py']
        write(run/'checkpoint_trial_registration.json',dict(status='registered_before_GPU_recomputation_parity',UTC=datetime.now(timezone.utc).isoformat(),
              input_hashes={str(p):sha(p) for p in files},GPU_physical_index=6,GPU_memory_GiB=2.75,minimum_free_GiB=3.125,
              GPU_seconds_cap=180,host_RSS_GiB=6,cumulative_study_seconds_cap=9000,
              prior_source_process_seconds=read(run/'process.json')['wall_seconds'],
              infrastructure_change='Nonreentrant activation recomputation on existing12visualblocks,full unchanged25supportbatch;preserveCUDA/CPUdropoutRNG and originalvisualblockid during recomputation. Importedfirstblockhasactiveentropytemperaturerule,soitsindexmustberestored. Nochunking,loss,precision,optimizer,seed,step,feature,taskorcheckpointchange.',
              pass_requirement='Full100step native joint CoOp+LoRA replay;all4arrays and all144LoRA+CoOpadaptertensors bitexact versus archived native. CPUbranch/dropoutgradient smoke mustpass. Failure is technical,not scientific.',
              task_id=first['task_id'],reference_adapter=str(reference),no_target_method_outputs_opened=True,
              observer_handoff='IdleCPUobserver intentionally stopped before any targetGPUjob;no trainingworker is restarted. Originalobserver receipt preserved.',
              new_neural_method=False,goal_complete=False))
        os.kill(pid,signal.SIGTERM)
    finally:
        if Path(f'/proc/{pid}').exists():os.kill(pid,signal.SIGCONT)
    for _ in range(100):
        if not is_live(pid):break
        time.sleep(.02)
    assert not is_live(pid)
    w.update(status='intentionally_stopped_for_registered_recomputation_parity',stopped_pid=pid,no_active_GPU_job=True,UTC=datetime.now(timezone.utc).isoformat());write(run/'continuation_process.json',w)
    shutil.copy2(__file__,run/'source_code/checkpoint_shared_label_target.py')
    print(dict(registered=True,CPU_smoke=proof,idle_observer_stopped=pid),flush=True)


def verify_trial(run):
    reg=read(run/'checkpoint_trial_registration.json')
    for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    return reg


def configure_gpu(reg):
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(reg['GPU_physical_index'])
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(reg['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info();assert free>=reg['minimum_free_GiB']*1024**3,free
    return free


def gpu_trial(run):
    import torch
    begin=time.monotonic();reg=verify_trial(run);free=configure_gpu(reg)
    cfg=target.source.check(run)['config'];pcfg=read(ROOT/cfg['pixel_run']/'registration.json')['config']
    weights=torch.jit.load(str(ROOT/pcfg['weights']),map_location='cpu').state_dict()
    t=next(t for t in read(run/'tasks.json') if t['task_id']==reg['task_id']);images=read(ROOT/cfg['pixel_run']/'target_images.json')
    store=PixelRows(ROOT/cfg['pixel_run']/'target_pixels.npy');pixels=store.rows([images[k]['row'] for k in t['image_keys']]);store.close()
    for k,x in zip(t['image_keys'],pixels):assert target.source.core.digest_array(x)==images[k]['pixel_sha256']
    rec=checkpoint_fit(run,t,'checkpoint_baseline_replay',weights,pixels,cfg)
    with np.load(run/rec['output']) as z,np.load(t['cached']['output']) as old:
        for key,oldkey in [('frozen_features','frozen_F'),('initial_logits','initial_logits'),('joint_logits','native_logits'),('joint_features','adapted_F')]:np.testing.assert_array_equal(z[key],old[oldkey])
    trained=torch.load(run/rec['adapters'],map_location='cpu',weights_only=True)
    old=torch.load(reg['reference_adapter'],map_location='cpu',weights_only=True);assert trained.keys()==old.keys()
    for k in trained:torch.testing.assert_close(trained[k],old[k],atol=0,rtol=0)
    result=dict(status='passed_all_four_outputs_and_all_trained_adapters_bitexact',UTC=datetime.now(timezone.utc).isoformat(),
          task_id=t['task_id'],steps=100,fit_record=rec,adapter_tensors=len(trained),all_four_outputs_bitexact=True,
          all_trained_adapters_bitexact=True,initial_adapters_bitexact=True,query_labels_passed=False,
          peak_reserved_GiB=rec['peak_reserved_bytes']/1024**3,initial_free_GiB=free/1024**3,
          runtime_seconds=time.monotonic()-begin,registration_sha256=sha(run/'checkpoint_trial_registration.json'),goal_complete=False)
    assert rec['peak_reserved_bytes']<=reg['GPU_memory_GiB']*1024**3
    write(run/'checkpoint_GPU_smoke.json',result);print({k:v for k,v in result.items() if k!='fit_record'},flush=True)


def supervise(run,trial=False):
    reg=verify_trial(run) if trial else read(run/'checkpoint_deployment_registration.json')
    name='checkpoint_trial_process.json' if trial else 'target_process.json';assert not (run/name).exists()
    cap=reg['GPU_seconds_cap'] if trial else reg['remaining_target_seconds'];started=time.monotonic()
    command=[sys.executable,str(Path(__file__).resolve()),'gpu-trial' if trial else 'gpu-target','--run',str(run)]
    with (run/('checkpoint_trial_stdout.log' if trial else 'checkpoint_target_stdout.log')).open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        rec=dict(status='running',child_pid=child.pid,supervisor_pid=os.getpid(),command=command,started_unix=time.time(),peak_child_RSS_bytes=0,wall_seconds_cap=cap,activation_recomputation=True)
        write(run/name,rec);print(dict(stage='checkpoint_trial' if trial else 'checkpoint_target',child_pid=child.pid,cap_seconds=cap),flush=True)
        while child.poll() is None:
            try:
                s=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in s.splitlines() if x.startswith('VmRSS:')))*1024
                rec['peak_child_RSS_bytes']=max(rec['peak_child_RSS_bytes'],rss)
                if rss>6*1024**3:rec['resource_violation']='host_RSS'
                if time.monotonic()-started>=cap-1:rec['resource_violation']='wall_time'
                if 'resource_violation' in rec:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=.5)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            except (FileNotFoundError,StopIteration,ProcessLookupError):pass
            time.sleep(.25)
        rec.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,wall_seconds=time.monotonic()-started)
        if not trial:
            rec['total_study_seconds']=reg['charged_prior_process_seconds']+rec['wall_seconds']
            state=read(run/'state.json');state.update(GPU_seconds=rec['total_study_seconds'],no_active_GPU_job=True)
            if child.returncode:state['status']='target_failed';state['failures'].append(rec)
            write(run/'state.json',state)
        write(run/name,rec);print(rec,flush=True)
        if child.returncode:sys.exit(1)


def register_deployment(run):
    reg=verify_trial(run);process=read(run/'checkpoint_trial_process.json');proof=read(run/'checkpoint_GPU_smoke.json')
    assert process['status']=='completed' and process['exit_code']==0
    assert proof['all_four_outputs_bitexact'] and proof['all_trained_adapters_bitexact']
    assert not is_live(process['child_pid']) and not is_live(process['supervisor_pid'])
    assert not (run/'checkpoint_deployment_registration.json').exists()
    prior=reg['prior_source_process_seconds']+process['wall_seconds'];remaining=9000-prior;assert remaining>0
    files=[Path(__file__),run/'checkpoint_trial_registration.json',run/'checkpoint_trial_process.json',run/'checkpoint_GPU_smoke.json',run/'target_registration.json']
    for key in ['output','adapters']:files.append(run/proof['fit_record'][key])
    write(run/'checkpoint_deployment_registration.json',dict(status='registered_after_bitexact_smoke_before_formal_target_fits',UTC=datetime.now(timezone.utc).isoformat(),
         input_hashes={str(p):sha(p) for p in files},GPU_physical_index=6,GPU_memory_GiB=2.75,minimum_free_GiB=3.125,
         charged_prior_process_seconds=prior,remaining_target_seconds=remaining,cumulative_process_cap_seconds=9000,
         original_target_registration_sha256=sha(run/'target_registration.json'),formal_target_fits=160,
         method_settings_changed=False,raw_data_changed=False,existing_source_outputs_unchanged=True,
         original_idle_waiter_stopped=True,technical_trial_included_in_total_budget=True,goal_complete=False))
    print(dict(deployment_registered=True,charged_seconds=prior,remaining_seconds=remaining),flush=True)


def gpu_target(run):
    original_check=target.check;original_fit=target.fit_one
    reg=read(run/'checkpoint_deployment_registration.json')
    for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    def checked(path):
        original=original_check(path)
        return {**original,'GPU_memory_GiB':reg['GPU_memory_GiB'],'minimum_free_GiB':reg['minimum_free_GiB'],'remaining_target_seconds':reg['remaining_target_seconds']}
    def fit(path,task,condition,weights,pixels,cfg):
        if condition=='baseline_replay':
            proof=read(run/'checkpoint_GPU_smoke.json');record=proof['fit_record']
            for key,hkey in [('output','output_sha256'),('adapters','adapters_sha256')]:assert sha(run/record[key])==record[hkey]
            return record
        return checkpoint_fit(path,task,condition,weights,pixels,cfg)
    target.check=checked;target.fit_one=fit
    target.gpu(run)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register-trial','gpu-trial','supervise-trial','register-deployment','gpu-target','supervise-target']);p.add_argument('--run',required=True);a=p.parse_args();run=(ROOT/a.run).resolve()
    if a.stage=='register-trial':register_trial(run)
    elif a.stage=='gpu-trial':gpu_trial(run)
    elif a.stage=='supervise-trial':supervise(run,trial=True)
    elif a.stage=='register-deployment':register_deployment(run)
    elif a.stage=='gpu-target':gpu_target(run)
    elif a.stage=='supervise-target':supervise(run)


if __name__=='__main__':main()
