"""Checkpointed copy of the pinned U source fitter; scientific operations unchanged."""
import numpy as np
import time
import torch.nn.functional as F
import canonical_source_task_direction_kd as canonical
import source_task_direction_kd as core
from source_visual_relation_kd import ROOT,read,write,sha,new_model,encode,canonical_merge
from resume_source_visual_relation_kd import PixelRows,clear_cpu
from run_observer_readout_match import unit

def uniform_non_target_probability(q):
    """Conditional mean over all non-target coordinate permutations.

    Known SOURCE query labels define the preserved coordinate. Do not turn
    these probabilities into normalized teacher score rows: that changes q_y.
    """
    import torch
    assert q.shape == (25, 5) and not q.requires_grad
    y = torch.arange(5, device=q.device).repeat_interleave(5)
    rows = torch.arange(25, device=q.device)
    true_mass = q[rows, y]
    out = ((1-true_mass)/4)[:, None].expand_as(q).clone()
    out[rows, y] = true_mass
    assert torch.equal(out[rows, y], true_mass)
    assert bool(torch.isfinite(out).all()) and bool((out > 0).all())
    torch.testing.assert_close(out.sum(1), torch.ones_like(true_mass), atol=3e-7, rtol=0)
    return out.detach()

def probability_shift(q):
    import torch
    y=torch.arange(5,device=q.device).repeat_interleave(5)
    rows=torch.arange(25,device=q.device)
    top=q.argmax(1)
    out=q.clone()
    out[rows,y]=q[rows,top]
    out[rows,top]=q[rows,y]
    return out.detach()

def relation_preserving_repair(q):
    import torch
    y = torch.arange(5, device=q.device).repeat_interleave(5)
    rows = torch.arange(25, device=q.device)
    mask = F.one_hot(y, 5).bool()
    top = q.argmax(1)
    A = q[rows, top]
    # Direct non-target sum avoids the historical subtractive-denominator failure.
    denominator = q.masked_fill(mask, 0).sum(1, keepdim=True)
    out = q * ((1-A)[:, None] / denominator)
    out[rows, y] = A
    out[top == y] = q[top == y]
    return out.detach()


def fit(run,cfg,original,condition,store,schedule,smoke=False,large_scale=False,
        resume_checkpoint=None,checkpoint_binding=None,checkpoint_every=128):
    import torch
    import torch.nn.functional as F
    import compare_adaptation as base
    begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
    raw_mode=condition.startswith('raw_');logical=condition[4:] if raw_mode else condition
    model,params=new_model(original,cfg['source']['model_seed'],['object']*5,run/'model_build.log')
    deployment_dtypes={n:p.dtype for n,p in model.image_encoder.named_parameters()};model.image_encoder.float()
    initial=base.snapshot(model)
    for n,p in model.named_parameters():p.requires_grad_(n.startswith('image_encoder.') and 'lora_' in n)
    named={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(named)==72 and all(p.dtype==torch.float32 for p in named.values())
    opt=torch.optim.AdamW(list(named.values()),lr=cfg['source']['lr'],weight_decay=cfg['source']['weight_decay'])
    labels=unit(np.eye(5)[np.repeat(np.arange(5),5)]).astype(np.float32)
    base.set_seed(cfg['source']['dropout_seed']);losses=[];label_losses=[];teacher_losses=[];gradnorm=[];scale=65536. if large_scale else 1.
    steps=cfg['budget']['source_smoke_steps_per_arm'] if smoke else cfg['source']['steps']
    # Resume files are continuation state, never validation-selected models.
    import source_training_resume_state as resume_state
    checkpoint_enabled = not smoke or checkpoint_binding is not None
    resume_step = 0
    if checkpoint_enabled:
        assert checkpoint_binding is not None
        assert set(checkpoint_binding) == {'initial_CLIP_sha256', 'source_schedule_sha256', 'scientific_fitter_sha256'}
        assert isinstance(checkpoint_every, int) and checkpoint_every > 0
        bound_inputs = dict(pinned_inputs=checkpoint_binding, source=cfg['source'], condition=condition)
        checkpoint_path = run / f'source_{condition}_training_resume.pt'
        if resume_checkpoint is not None:
            resume_step, saved_history = resume_state.restore(resume_checkpoint,named,opt,bound_inputs)
            assert 0 <= resume_step <= steps
            losses = saved_history['losses']; label_losses = saved_history['label_losses']
            teacher_losses = saved_history['teacher_losses']; gradnorm = saved_history['gradient_norms']
    else:
        assert resume_checkpoint is None
    for step in range(resume_step,steps):
        pixels=store.rows(schedule['indices'][step]);target=schedule['teacher_directions'][step]
        if logical in ['ce_kd_shuffle','ce_kd_probability_shift_shuffle','ce_kd_relation_preserving_repair_shuffle']:target=target[schedule['permutations'][step]]
        target=torch.from_numpy(np.array(target,copy=True)).cuda();opt.zero_grad(set_to_none=True)
        feature=canonical.forward(model,params,pixels);score=core.task_torch(feature)
        if raw_mode:
            pred=score-score.mean(1,keepdim=True);logits=cfg['source']['student_raw_gain']*pred
        else:
            pred=core.direction_torch(score);logits=cfg['source']['score_scale']*pred
        supervised=F.cross_entropy(logits,torch.from_numpy(labels.argmax(1)).cuda())
        teacher_probability=F.softmax(cfg['source']['score_scale']*target,dim=1)
        if logical == 'ce_kd_uniform_non_target':
            teacher_probability = uniform_non_target_probability(teacher_probability)
        if logical in ['ce_kd_probability_shift','ce_kd_probability_shift_shuffle']:
            teacher_probability=probability_shift(teacher_probability)
        elif logical in ['ce_kd_relation_preserving_repair','ce_kd_relation_preserving_repair_shuffle']:
            teacher_probability=relation_preserving_repair(teacher_probability)
        distill=F.kl_div(F.log_softmax(logits,dim=1),teacher_probability,reduction='batchmean')
        loss=supervised if logical=='ce_labels' else supervised+distill
        assert bool(torch.isfinite(loss));(1000*loss*scale).backward()
        for n,p in named.items():
            assert p.grad is not None,n;p.grad.div_(scale);assert bool(torch.isfinite(p.grad).all()),n
        gn=float(torch.stack([p.grad.square().sum() for p in named.values()]).sum().sqrt());assert np.isfinite(gn)
        opt.step();losses.append(float(loss.detach()));label_losses.append(float(supervised.detach()));teacher_losses.append(0. if raw_mode and logical=='ce_labels' else float(distill.detach()));gradnorm.append(gn)
        del pixels,target,feature,pred,loss;params.aux_container={}
        if checkpoint_enabled and ((step+1)%checkpoint_every==0 or step+1==steps):
            resume_state.save(checkpoint_path,named,opt,step+1,
                dict(losses=losses,label_losses=label_losses,teacher_losses=teacher_losses,gradient_norms=gradnorm),bound_inputs)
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
    record=dict(condition=condition,steps=steps,losses=losses,label_losses=label_losses,teacher_losses=teacher_losses,loss_definition='1000*(CE(4*unit(student),label)+KL(softmax(4*unit(teacher))||softmax(4*unit(student))));omitKLonlyfor ce_labels',gradient_norms=gradnorm,trainable_names=list(named),frozen_parameters_exact=True,
         merged_feature_bitexact=True,deployment_base_parameters_bitexact=True,source_forward_precision='FP32',source_task_solve_precision='FP32',source_deployment_precision='original_CLIP_mixed_precision',
         deployment_parameter_dtypes={n:str(t) for n,t in deployment_dtypes.items()},
         canonical_storage_quantization=True,canonical_projection_dtype=str(original['visual.transformer.resblocks.0.attn.in_proj_weight'].dtype),source_AMP_enabled=False,source_loss_scale=scale,successful_optimizer_steps_range=[min(optsteps),max(optsteps)],
         source_query_label_targets_used=True,source_support_labels_used=True,
         source_query_class_labels_used_for_task_sampling=True,source_query_class_labels_used_for_control_permutation=logical in ['ce_kd_shuffle','ce_kd_probability_shift_shuffle','ce_kd_relation_preserving_repair_shuffle'],
         target_images_passed=False,checkpointed_chunks=5,delta_records=deltas,numerical_recovery=True,
         runtime_seconds=time.monotonic()-begin,peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if logical in ['ce_kd_probability_shift','ce_kd_probability_shift_shuffle']:
        record.update(loss_definition='1000*(CE(4*unit(student),source_label)+KL(ProbabilityShift(softmax(4*unit(teacher)))||softmax(4*unit(student))))',
            source_query_class_labels_used_for_target_repair=True,known_ProbabilityShift=True,
            repaired_source_target_rows=int(sum(np.count_nonzero(d.argmax(1)!=np.repeat(np.arange(5),5)) for d in schedule['teacher_directions'][:steps])),
            target_query_labels_used_for_repair=False,new_method_claim=False)
    if logical in ['ce_kd_relation_preserving_repair','ce_kd_relation_preserving_repair_shuffle']:
        record.update(loss_definition='1000*(same CE + KL(repaired true-class mass with original conditional non-target probabilities || same normalized student))',
            known_relation_preserving_repair=True, source_query_class_labels_used_for_target_repair=True,
            repaired_source_target_rows=int(sum(np.count_nonzero(d.argmax(1)!=np.repeat(np.arange(5),5)) for d in schedule['teacher_directions'][:steps])),
            corrected_true_class_mass_matches_PS=True, natural_conditional_weight_matches_PS=True,
            target_renormalization_after_edit=False, target_query_labels_used_for_repair=False, new_method_claim=False)
    if raw_mode:
        record.update(score_parameterization='centered_raw_ridge',student_raw_gain=cfg['source']['student_raw_gain'],
            teacher_direction_score_scale=cfg['source']['score_scale'],output_row_L2_normalization=False,
            teacher_loss_applied=logical!='ce_labels',teacher_losses_definition='Applied KD contribution; zero when omitted for raw_ce_labels',
            source_query_class_labels_used_for_target_repair='probability_shift' in logical or 'relation_preserving' in logical,
            target_query_labels_used_for_repair=False,new_method_claim=False,
            loss_definition='1000*(CE(8*center(raw_student_ridge),source_y)+KL(unchanged original/PS/keep teacher q || same student p)); omit KL for raw_ce_labels')
    if logical == 'ce_kd_uniform_non_target':
        record.update(teacher_target='U: q_y unchanged; q_j=(1-q_y)/4 for j!=y',
            source_query_class_labels_used_for_target_uniformization=True,
            true_class_probability_preserved_bitexact=True,
            teacher_row_renormalization_after_uniformization=False,
            loss_definition='1000*(CE(8*center(raw_student_ridge),source_y)+KL(U(softmax(4*teacher_direction))||same student p))',
            not_teacher_free=True, new_method_claim=False)
    if checkpoint_enabled:
        record.update(training_resume_checkpoint=checkpoint_path.name,training_resume_checkpoint_sha256=sha(checkpoint_path),
            resumed_from_step=resume_step,checkpoint_every=checkpoint_every,checkpoint_is_for_continuation_only=True)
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
