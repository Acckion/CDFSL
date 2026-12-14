"""Matched addition of source label supervision to episodic teacher directions.

The FP32 training/deployment function below is a surgical copy of the archived
canonical recovery. Only the objective and its component accounting change.
Imported baseline and historical experiments remain immutable.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import canonical_source_task_direction_kd as canonical
import source_task_direction_kd as core
from source_visual_relation_kd import ROOT, read, write, sha, timer, new_model, encode, canonical_merge
from resume_source_visual_relation_kd import PixelRows, clear_cpu, is_live
from run_observer_readout_match import unit

CONFIG=ROOT/'experiments/configs/source_shared_label_kd.json'

def source_fit(run,cfg,original,condition,store,schedule,smoke=False,large_scale=False):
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
    base.set_seed(cfg['source']['dropout_seed']);losses=[];label_losses=[];teacher_losses=[];gradnorm=[];scale=65536. if large_scale else 1.
    steps=cfg['budget']['source_smoke_steps_per_arm'] if smoke else cfg['source']['steps']
    for step in range(steps):
        pixels=store.rows(schedule['indices'][step]);target=schedule['teacher_directions'][step]
        if condition=='shared_label_shuffle':target=target[schedule['permutations'][step]]
        target=torch.from_numpy(np.array(target,copy=True)).cuda();opt.zero_grad(set_to_none=True)
        feature=canonical.forward(model,params,pixels);pred=core.direction_torch(core.task_torch(feature))
        supervised=(pred-torch.from_numpy(labels).cuda()).square().mean();distill=(pred-target).square().mean()
        loss=supervised if condition=='labels_replay' else supervised+distill
        assert bool(torch.isfinite(loss));(1000*loss*scale).backward()
        for n,p in named.items():
            assert p.grad is not None,n;p.grad.div_(scale);assert bool(torch.isfinite(p.grad).all()),n
        gn=float(torch.stack([p.grad.square().sum() for p in named.values()]).sum().sqrt());assert np.isfinite(gn)
        opt.step();losses.append(float(loss.detach()));label_losses.append(float(supervised.detach()));teacher_losses.append(float(distill.detach()));gradnorm.append(gn)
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
    record=dict(condition=condition,steps=steps,losses=losses,label_losses=label_losses,teacher_losses=teacher_losses,loss_definition='1000*(label_direction_MSE+teacher_direction_MSE);label coefficient unchanged from archived labels arm',gradient_norms=gradnorm,trainable_names=list(named),frozen_parameters_exact=True,
         merged_feature_bitexact=True,deployment_base_parameters_bitexact=True,source_forward_precision='FP32',source_task_solve_precision='FP32',source_deployment_precision='original_CLIP_mixed_precision',
         deployment_parameter_dtypes={n:str(t) for n,t in deployment_dtypes.items()},
         canonical_storage_quantization=True,canonical_projection_dtype=str(original['visual.transformer.resblocks.0.attn.in_proj_weight'].dtype),source_AMP_enabled=False,source_loss_scale=scale,successful_optimizer_steps_range=[min(optsteps),max(optsteps)],
         source_query_label_targets_used=True,source_support_labels_used=True,
         source_query_class_labels_used_for_task_sampling=True,source_query_class_labels_used_for_control_permutation=condition=='shared_label_shuffle',
         target_images_passed=False,checkpointed_chunks=5,delta_records=deltas,numerical_recovery=True,
         runtime_seconds=time.monotonic()-begin,peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    adapter={n:trained[n].clone() for n in named} if smoke else None
    if not smoke:
        torch.save({n:trained[n] for n in named},run/f'source_{condition}_adapter.pt');torch.save(merged,run/f'source_{condition}_canonical.pt')
        features={};parent=ROOT/cfg['pixel_run']
        for sp in ['train','validation']:
            st=PixelRows(parent/f'{sp}_pixels.npy');features[sp]=core.encode_store(model,params,st);st.close()
        np.savez_compressed(run/f'source_{condition}_features.npz',**features)
        record['output_hashes']={p.name:sha(p) for p in [run/f'source_{condition}_adapter.pt',run/f'source_{condition}_canonical.pt',run/f'source_{condition}_features.npz']}
        record['runtime_seconds']=time.monotonic()-begin;write(run/f'source_{condition}_record.json',record);del features
    del model,params,initial,trained,named,opt;clear_cpu();torch.cuda.empty_cache();return merged,record,adapter


def check(run, full=False):
    reg=read(run/'registration.json')
    for p,h in reg['source_hashes'].items():assert sha(p)==h,p
    for p,h in reg['manifest_hashes'].items():assert sha(run/p)==h,p
    if full:
        for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    return reg


def objective_smoke():
    import torch
    rng=np.random.default_rng(20261024)
    s=torch.tensor(rng.normal(size=(25,5)),dtype=torch.float64,requires_grad=True)
    labels=torch.tensor(unit(np.eye(5)[np.repeat(np.arange(5),5)]))
    teacher=torch.tensor(unit(rng.normal(size=(25,5))))
    direct=(s-labels).square().mean()+(s-teacher).square().mean()
    mean=(labels+teacher)/2
    equivalent=2*(s-mean).square().mean()+.5*(labels-teacher).square().mean()
    torch.testing.assert_close(direct,equivalent,atol=1e-15,rtol=1e-15)
    g=torch.autograd.grad(direct,s,retain_graph=True)[0]
    gg=torch.autograd.grad(equivalent,s)[0]
    torch.testing.assert_close(g,gg,atol=1e-15,rtol=1e-15)
    perm=np.concatenate([np.roll(np.arange(5*c,5*c+5),1) for c in range(5)])
    np.testing.assert_array_equal(labels.numpy()[perm],labels.numpy())
    return dict(status='passed',direct_sum_loss_and_gradient_identity=True,
                averaged_target_not_renormalized=True,shuffle_leaves_common_labels_exact=True,
                max_gradient_identity_error=float((g-gg).abs().max()))


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    prior=ROOT/cfg['parent_run'];pixel=ROOT/cfg['pixel_run']
    assert read(prior/'completed_research_unit_receipt.json')['target_fits']==240
    assert read(prior/'canonical_recovery_audit.json')['status'].startswith('passed')
    assert read(prior/'process.json')['status']=='completed'
    old=core.check(prior,full=True)
    assert cfg['source']['steps']==old['config']['source']['steps']==512
    for k in ['schedule_seed','derangement_seed','model_seed','dropout_seed','lr','weight_decay']:
        assert cfg['source'][k]==old['config']['source'][k]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_shared_label_kd');run.mkdir()
    (run/'source_code').mkdir()
    for f in ['source_schedule.npz','source_images.json','tasks.json']:
        shutil.copy2(prior/f,run/f)
    write(run/'math_smoke.json',objective_smoke())
    paths=[CONFIG,Path(__file__),ROOT/'scripts/canonical_source_task_direction_kd.py',
           ROOT/'scripts/source_task_direction_kd.py',ROOT/'scripts/resume_source_visual_relation_kd.py',
           ROOT/'scripts/source_visual_relation_kd.py',ROOT/'scripts/compare_adaptation.py',
           ROOT/'scripts/run_observer_readout_match.py',ROOT/'scripts/audit_source_task_direction_kd.py',
           ROOT/'docs/EXPERIMENT_RULES.md',ROOT/'docs/literature/source_common_labels_scope_20261024.json']
    paths += [ROOT/'clip_baseline'/f for f in ['coop_lora_trainer.py','clip/model.py','loralib/layers.py','loralib/utils.py','options/options_coop_lora.py']]
    inputs=dict(old['input_hashes'])
    inputs.update({str(prior/f):sha(prior/f) for f in ['registration.json','canonical_recovery_audit.json','completed_research_unit_receipt.json','source_stage_analysis.json','source_schedule.npz']})
    for c in ['labels','teacher','within_class_shuffle']:
        inputs.update({str(prior/f'source_{c}_{suffix}'):sha(prior/f'source_{c}_{suffix}') for suffix in ['features.npz','record.json']})
    for f in ['train_pixels.npy','validation_pixels.npy']:
        inputs[str(pixel/f)]=sha(pixel/f)
    for i,p in enumerate(paths):shutil.copy2(p,run/'source_code'/f'{i:02d}_{p.name}')
    for f,cmd in [('git_status.txt',['git','status','--short']),('tracked_dirty.diff',['git','diff','--binary'])]:
        (run/f).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'registration.json',dict(status='registered_before_new_source_outputs',UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg,source_hashes={str(p):sha(p) for p in paths},input_hashes=inputs,
        manifest_hashes={f:sha(run/f) for f in ['source_schedule.npz','source_images.json','tasks.json','math_smoke.json']},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,
        common_query_labels_used_on_source=True,target_images_in_source_fit=False,
        target_query_label_fitting_or_selection=False,source_validation_exposed=True,target_core80_exposed=True,
        baseline_description='Imported CoOp+visual/textLoRA+SDR code;SDR off in all compared target runs.',
        new_method_claim=False,goal_complete=False))
    write(run/'state.json',dict(status='registered',source_conditions_completed=[],target_fits_completed=0,failures=[],GPU_seconds=0,no_active_GPU_job=True))
    signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)),flush=True)


def gpu_source(run):
    import torch
    cfg=check(run,full=True)['config'];state=read(run/'state.json');assert state['status']=='registered'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(cfg['budget']['GPU_physical_index'])
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info();assert free>=cfg['budget']['minimum_free_GiB']*1024**3,free
    write(run/'environment.json',dict(command=[sys.executable,*sys.argv],python=sys.version,torch=torch.__version__,CUDA=torch.version.cuda,
         GPU=torch.cuda.get_device_name(),visible=os.environ['CUDA_VISIBLE_DEVICES'],initial_free_bytes=free,
         source_FP32=True,matmul_tf32=False,cudnn_tf32=True))
    (run/'gpu_pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (run/'nvidia_smi_start.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    pcfg=read(ROOT/cfg['pixel_run']/'registration.json')['config']
    original=torch.jit.load(str(ROOT/pcfg['weights']),map_location='cpu').state_dict()
    store=PixelRows(ROOT/cfg['pixel_run']/'train_pixels.npy')
    with np.load(run/'source_schedule.npz') as z:schedule={k:z[k].copy() for k in z.files}
    start=time.monotonic();state.update(status='source_smoke_running',no_active_GPU_job=False);write(run/'state.json',state)
    model,params=new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log')
    first=store.rows(list(range(10)));f=encode(model,params,first)
    with np.load(ROOT/pcfg['source_run']/'source_features.npz') as z:np.testing.assert_array_equal(f,z['train_X'][:10])
    del model,params,first,f;clear_cpu();torch.cuda.empty_cache()
    cp=canonical.checkpoint_smoke(run,original,store.rows([0,1]),None)
    _,old,reference=canonical.inner_fit(run,cfg,original,'labels',store,schedule,smoke=True)
    del _;clear_cpu();torch.cuda.empty_cache()
    _,replay,actual=source_fit(run,cfg,original,'labels_replay',store,schedule,smoke=True)
    del _;clear_cpu();torch.cuda.empty_cache()
    for k in reference:torch.testing.assert_close(actual[k],reference[k],atol=0,rtol=0)
    np.testing.assert_array_equal(old['losses'],replay['losses'])
    del reference,actual
    smokes=[]
    for c in cfg['source']['conditions']:
        weights,rec,ad=source_fit(run,cfg,original,c,store,schedule,smoke=True)
        assert len(rec['losses'])==2
        np.testing.assert_allclose(rec['losses'],np.array(rec['label_losses'])+rec['teacher_losses'],atol=1e-8,rtol=1e-6)
        assert rec['peak_reserved_bytes']<=cfg['budget']['GPU_memory_GiB']*1024**3
        smokes.append(rec);del weights,ad;clear_cpu();torch.cuda.empty_cache()
    write(run/'gpu_smoke.json',dict(status='passed',baseline_first10features_bitexact=True,FP32_checkpoint=cp,
         original_labels_two_update_adapter_and_losses_bitexact=True,shared_label_objectives=smokes,
         source_query_labels_used=True,target_images_passed=False,target_query_labels_passed=False,seconds=time.monotonic()-start))
    state['status']='source_running';write(run/'state.json',state)
    for c in cfg['source']['conditions']:
        weights,rec,_=source_fit(run,cfg,original,c,store,schedule)
        del weights;clear_cpu();torch.cuda.empty_cache()
        state['source_conditions_completed'].append(c);state['GPU_seconds']=time.monotonic()-start;write(run/'state.json',state)
    store.close();state.update(status='source_complete',GPU_seconds=time.monotonic()-start,no_active_GPU_job=True);write(run/'state.json',state)
    print(dict(status='source_complete',conditions=state['source_conditions_completed'],seconds=state['GPU_seconds']),flush=True)


def supervise(run):
    cfg=check(run)['config'];assert not (run/'process.json').exists();start=time.monotonic()
    cap=cfg['budget']['source_stage_seconds']
    command=[sys.executable,str(Path(__file__).resolve()),'gpu-source','--run',str(run)]
    with (run/'source_stdout.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=command,started_unix=time.time(),
                     source_seconds_cap=cap,total_study_seconds_cap=cfg['budget']['GPU_total_seconds'],
                     peak_child_RSS_bytes=0,host_RSS_cap_bytes=cfg['budget']['host_RSS_GiB']*1024**3)
        write(run/'process.json',receipt);print(dict(source_worker_pid=child.pid,source_cap_seconds=cap),flush=True)
        while child.poll() is None:
            try:
                text=Path(f'/proc/{child.pid}/status').read_text()
                rss=int(next(x.split()[1] for x in text.splitlines() if x.startswith('VmRSS:')))*1024
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>receipt['host_RSS_cap_bytes']:receipt['resource_violation']='host_RSS'
                if time.monotonic()-start>=cap-1:receipt['resource_violation']='source_wall_time'
                if 'resource_violation' in receipt:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=.5)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            except (FileNotFoundError,StopIteration,ProcessLookupError):pass
            time.sleep(.25)
        receipt.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,wall_seconds=time.monotonic()-start)
        write(run/'process.json',receipt);state=read(run/'state.json');state.update(GPU_seconds=receipt['wall_seconds'],no_active_GPU_job=True)
        if child.returncode:state.update(status='source_failed');state['failures'].append(receipt)
        write(run/'state.json',state);print(receipt,flush=True)
        if child.returncode:sys.exit(1)


def analyze_source(run):
    start=time.monotonic();cfg=check(run,full=True)['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'state.json')['status']=='source_complete'
    assert read(run/'process.json')['status']=='completed'
    assert not (run/'source_analysis.json').exists()
    from audit_source_task_direction_kd import primal
    prior=ROOT/cfg['parent_run'];pcfg=read(ROOT/cfg['pixel_run']/'registration.json')['config']
    banks={}
    with np.load(ROOT/pcfg['source_run']/'source_features.npz') as z:banks['baseline']={s:z[s+'_X'].copy() for s in ['train','validation']}
    with np.load(ROOT/cfg['source_teacher_run']/'source_qwen_features.npz') as z:banks['Qwen']={s:z[s+'_V'].copy() for s in ['train','validation']}
    for c in ['labels','teacher','within_class_shuffle',*cfg['source']['conditions']]:
        directory=run if c in cfg['source']['conditions'] else prior
        rec=read(directory/f'source_{c}_record.json');assert rec['steps']==512 and rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
        for p,h in rec['output_hashes'].items():assert sha(directory/p)==h,p
        if c in cfg['source']['conditions']:
            assert rec['source_query_label_targets_used'] and rec['source_forward_precision']=='FP32'
            np.testing.assert_allclose(rec['losses'],np.array(rec['label_losses'])+rec['teacher_losses'],atol=1e-8,rtol=1e-6)
        with np.load(directory/f'source_{c}_features.npz') as z:banks[c]={s:z[s].copy() for s in ['train','validation']}
    truth=np.repeat(np.arange(5),5);rows=[];maxerr=0.;scores={};svds=0
    original=read(prior/'source_stage_analysis.json');oldrows={r['task_id']:r for r in original['source_rows']}
    for task in read(ROOT/cfg['source_teacher_run']/'tasks.json'):
        ids=task['assignments']['rows'];sp=task['split'];z={k:core.task_numpy(b[sp][ids]) for k,b in banks.items()}
        for k,b in banks.items():
            independent=primal(b[sp][ids]);svds+=1
            err=float(np.max(abs(z[k]-independent)));maxerr=max(maxerr,err)
            np.testing.assert_allclose(z[k],independent,atol=1e-9,rtol=0)
            np.testing.assert_array_equal(z[k].argmax(1),independent.argmax(1))
            if k in oldrows[task['task_id']]['counts']:assert int((independent.argmax(1)==truth).sum())==oldrows[task['task_id']]['counts'][k]
            scores[task['task_id']+'__'+k]=z[k]
        good={k:v.argmax(1)==truth for k,v in z.items()};bm=good['baseline'];tm=good['Qwen']
        row=dict(task_id=task['task_id'],split=sp,nquery=25,counts={k:int(v.sum()) for k,v in good.items()},
             teacher_direction_MSE={k:float(np.square(unit(v)-unit(z['Qwen'])).mean()) for k,v in z.items()},
             corrects_baseline={k:int((~bm&v).sum()) for k,v in good.items()},breaks_baseline={k:int((bm&~v).sum()) for k,v in good.items()},
             teacher_only_count=int((~bm&tm).sum()),teacher_only_correct={k:int((~bm&tm&v).sum()) for k,v in good.items()},
             paired_new_vs_controls={c:dict(wins=int((good['shared_label_teacher']&~good[c]).sum()),losses=int((~good['shared_label_teacher']&good[c]).sum())) for c in ['labels','teacher','within_class_shuffle','shared_label_shuffle']})
        rows.append(row)
    summary={}
    for sp in ['train','validation']:
        rr=[r for r in rows if r['split']==sp]
        summary[sp]=dict(tasks=len(rr),nquery=sum(r['nquery'] for r in rr),
             correct={k:sum(r['counts'][k] for r in rr) for k in banks},
             teacher_direction_MSE={k:float(np.mean([r['teacher_direction_MSE'][k] for r in rr])) for k in banks},
             corrects_baseline={k:sum(r['corrects_baseline'][k] for r in rr) for k in banks},
             breaks_baseline={k:sum(r['breaks_baseline'][k] for r in rr) for k in banks},
             teacher_only_count=sum(r['teacher_only_count'] for r in rr),
             teacher_only_correct={k:sum(r['teacher_only_correct'][k] for r in rr) for k in banks},
             paired_new_vs_controls={c:{t:sum(r['paired_new_vs_controls'][c][t] for r in rr) for t in ['wins','losses']} for c in ['labels','teacher','within_class_shuffle','shared_label_shuffle']})
        for c,v in summary[sp]['paired_new_vs_controls'].items():assert v['wins']-v['losses']==summary[sp]['correct']['shared_label_teacher']-summary[sp]['correct'][c]
    result=dict(status='completed_source_only_comparison_independent_primal_replay',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),summary=summary,rows=rows,independent_primal_solutions=svds,max_primal_dual_score_error=maxerr,
        existing_source_marginals_reconciled=True,registration_sha256=sha(run/'registration.json'),script_sha256=sha(__file__),
        source_process_seconds=read(run/'process.json')['wall_seconds'],CPU_seconds=time.monotonic()-start,new_GPU_seconds=0,
        scope='Oldsource development tasks,repeated query allocations,not independent confirmation or target results. No source outcome continuation gate;all160 target fits remain planned subject to memory and total-study budget.',
        common_label_loss='Direction MSE,not standard CE+KL reproduction.',new_method_claim=False,goal_complete=False)
    np.savez_compressed(run/'source_scores.npz',**scores);write(run/'source_analysis.json',result)
    write(ROOT/'experiments/results/source_shared_label_kd_source_20261024.json',{k:v for k,v in result.items() if k!='rows'})
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=result['status'],validation=summary['validation'],CPU_seconds=result['CPU_seconds']),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','gpu-source','supervise-source','analyze-source']);p.add_argument('--run');args=p.parse_args()
    if args.stage=='prepare':prepare();return
    run=(ROOT/args.run).resolve()
    if args.stage=='supervise-source':supervise(run);return
    if args.stage=='analyze-source':assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';analyze_source(run);return
    try:gpu_source(run)
    except BaseException as e:
        state=read(run/'state.json');state['failures'].append(dict(type=type(e).__name__,message=str(e),UTC=datetime.now(timezone.utc).isoformat()))
        state.update(status='source_failed',no_active_GPU_job=True);write(run/'state.json',state);raise


if __name__=='__main__':main()
