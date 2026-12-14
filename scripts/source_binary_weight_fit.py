"""Matched source fitter with only a binary-teacher-target correction.

Student loss, normalization, source presentation and deployment are unchanged.
"""
import numpy as np
import time
import torch.nn.functional as F
import canonical_source_task_direction_kd as canonical
import source_task_direction_kd as core
from source_visual_relation_kd import ROOT,read,write,sha,new_model,encode,canonical_merge
from resume_source_visual_relation_kd import PixelRows,clear_cpu
from run_observer_readout_match import unit

def bind_teacher_probability(q, permutation, condition):
    import torch
    y=torch.arange(5,device=q.device).repeat_interleave(5)
    mask=F.one_hot(y,num_classes=5).to(q.dtype)
    a=(q*mask).sum(1,keepdim=True)
    rest=q*(1-mask)
    # Avoid cancellation in 1-q_y; identical conditional distribution in real arithmetic.
    r=rest/rest.sum(1,keepdim=True)
    if condition=='ce_kd_mass_shuffled':
        a=a[permutation]
    elif condition=='ce_kd_relations_shuffled':
        r=r[permutation]
    else:
        raise ValueError(condition)
    result=a*mask+(1-a)*r
    assert bool(torch.isfinite(result).all()) and bool((result>0).all())
    torch.testing.assert_close(result.sum(1),torch.ones_like(result[:,0]),atol=1e-6,rtol=0)
    return result.detach()


def binary_mass_correction(logits, q, permutation):
    import torch
    y=torch.arange(5,device=q.device).repeat_interleave(5)
    mask=F.one_hot(y,num_classes=5).to(q.dtype)
    a=(q*mask).sum(-1)
    donor=torch.gather(a,dim=-1,index=permutation)
    logodds=(logits*mask).sum(-1)-torch.logsumexp(logits.masked_fill(mask.bool(),-torch.inf),dim=-1)
    entropy=lambda v:-v*v.log()-(1-v)*(1-v).log()
    return ((a-donor)*logodds+entropy(a)-entropy(donor)).mean()


def fit(run,cfg,original,condition,store,schedule,smoke=False,large_scale=False):
    import torch
    import torch.nn.functional as F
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
        if condition=='ce_kd_shuffle':target=target[schedule['permutations'][step]]
        target=torch.from_numpy(np.array(target,copy=True)).cuda();opt.zero_grad(set_to_none=True)
        feature=canonical.forward(model,params,pixels);pred=core.direction_torch(core.task_torch(feature))
        logits=cfg['source']['score_scale']*pred
        supervised=F.cross_entropy(logits,torch.from_numpy(labels.argmax(1)).cuda())
        teacher_probability=F.softmax(cfg['source']['score_scale']*target,dim=1)
        if condition in ['ce_kd_mass_shuffled','ce_kd_relations_shuffled']:
            teacher_probability=bind_teacher_probability(teacher_probability,
                torch.as_tensor(schedule['permutations'][step],device='cuda'),condition)
        distill=F.kl_div(F.log_softmax(logits,dim=1),teacher_probability,reduction='batchmean')
        if condition=='ce_kd_binary_mass_shuffled_weight_original':
            distill=distill+binary_mass_correction(logits,teacher_probability,
                torch.as_tensor(schedule['permutations'][step],device=logits.device))
        loss=supervised if condition=='ce_labels' else supervised+distill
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
    record=dict(condition=condition,steps=steps,losses=losses,label_losses=label_losses,teacher_losses=teacher_losses,loss_definition='1000*(CE(4*unit(student),label)+KL(binding(softmax(4*unit(teacher)))||softmax(4*unit(student))));binding is identity except for the registered hybrid condition',gradient_norms=gradnorm,trainable_names=list(named),frozen_parameters_exact=True,
         merged_feature_bitexact=True,deployment_base_parameters_bitexact=True,source_forward_precision='FP32',source_task_solve_precision='FP32',source_deployment_precision='original_CLIP_mixed_precision',
         deployment_parameter_dtypes={n:str(t) for n,t in deployment_dtypes.items()},
         canonical_storage_quantization=True,canonical_projection_dtype=str(original['visual.transformer.resblocks.0.attn.in_proj_weight'].dtype),source_AMP_enabled=False,source_loss_scale=scale,successful_optimizer_steps_range=[min(optsteps),max(optsteps)],
         source_query_label_targets_used=True,source_support_labels_used=True,
         source_query_class_labels_used_for_task_sampling=True,source_query_class_labels_used_for_control_permutation=condition in ['ce_kd_shuffle','ce_kd_mass_shuffled','ce_kd_relations_shuffled','ce_kd_binary_mass_shuffled_weight_original'],
         target_images_passed=False,checkpointed_chunks=5,delta_records=deltas,numerical_recovery=True,
         runtime_seconds=time.monotonic()-begin,peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if condition=='ce_kd_binary_mass_shuffled_weight_original':
        record.update(loss_definition='1000*(CE+KLoriginal+(a-a_donor)*student_true_vs_rest_logodds+H(a)-H(a_donor))',conditional_KL_weights_original=True,conditional_relations_original=True,binary_teacher_mass_reassigned=True,new_coefficients=0)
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
