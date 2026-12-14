"""Fixed pure-response learner; controlled unlabeled exposure, no new objective."""
import numpy as np
import torch
import torch.nn.functional as F

import compare_adaptation as base
from evidence_response_intervention import functional_evaluation
from response_target_intervention import auxiliary_loss


def make_split(task_id, cfg):
    import hashlib
    entropy = int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:8], "little")
    rng = np.random.default_rng(np.random.SeedSequence([cfg["split_seed"], entropy]))
    order = rng.permutation(75) + 25
    U, E = order[:40], order[40:]
    assert len(set(U) & set(E)) == 0 and len(U) == 40 and len(E) == 35
    rng = np.random.default_rng(np.random.SeedSequence([cfg["permutation_seed"], entropy]))
    perm = (np.arange(40) + int(rng.integers(1, 40))) % 40
    rng = np.random.default_rng(np.random.SeedSequence([cfg["schedule_seed"], entropy]))
    schedules = {"U10": [], "U40": [], "U40_shuffled": []}
    for step in range(cfg["training"]["steps"]):
        s = rng.permutation(25)[:10]
        uniform = rng.random(15)
        small = np.r_[s, U[np.floor(uniform*10).astype(int)]].tolist()
        large = np.r_[s, U[np.floor(uniform*40).astype(int)]].tolist()
        schedules["U10"].append(small)
        schedules["U40"].append(large)
        schedules["U40_shuffled"].append(large)
    for condition, schedule in schedules.items():
        allowed = set(range(25)) | set(U[:10] if condition == "U10" else U)
        assert len(schedule) == 100
        for row in schedule:
            assert len(row) == 25 and set(row) <= allowed and not (set(row) & set(E))
            assert len(set(row[:10])) == 10 and all(i < 25 for i in row[:10])
            assert all(i >= 25 for i in row[10:])
    assert schedules["U40"] == schedules["U40_shuffled"]
    return dict(U40=U.tolist(), U10=U[:10].tolist(), E=E.tolist(),
                shuffle_permutation=perm.tolist(), schedules=schedules)


def target_packet(teacher, split):
    from response_target_intervention import targets
    from student_evidence_response import softmax
    old = targets(teacher)
    response = softmax(teacher["changed"]-teacher["original"][:, :, None])-.2
    average = response.mean(0)
    average[:25] = old["pure"]
    shuffled = average.copy()
    u = np.array(split["U40"])
    shuffled[u] = average[u[np.array(split["shuffle_permutation"])]]
    np.testing.assert_allclose(shuffled[u].sum(0), average[u].sum(0), atol=1e-12, rtol=0)
    np.testing.assert_allclose((shuffled[u]**2).sum(), (average[u]**2).sum(), atol=1e-12, rtol=0)
    return dict(real=average, shuffled=shuffled, point_q=old["point_q"]), old["denominator_pure"]


def cpu_smoke(cfg):
    rng = np.random.default_rng(84559)
    teacher = dict(original=rng.normal(size=(5,100,5)), changed=rng.normal(size=(5,100,2,5)))
    from student_evidence_response import softmax
    i = np.arange(25)
    teacher["own_RAW_full"] = .5*np.eye(5)[i//5]+.5*softmax(teacher["original"][i%5,i])
    split = make_split("synthetic_task", cfg)
    packet, den = target_packet(teacher, split)
    x = torch.tensor(rng.normal(size=(5,2,5)), dtype=torch.float64, requires_grad=True)
    y = torch.tensor(rng.normal(size=(5,5,5)), dtype=torch.float64).softmax(-1)-.2
    student = (x[:,1]-x[:,0]).softmax(-1)-.2
    l1 = ((student[None]-y)**2).mean()
    l2 = ((student-y.mean(0))**2).mean()
    g1 = torch.autograd.grad(l1,x,retain_graph=True)[0]
    g2 = torch.autograd.grad(l2,x)[0]
    torch.testing.assert_close(g1,g2,atol=1e-15,rtol=0)
    assert den > 0 and np.isfinite(packet["real"]).all()
    return dict(status="passed", split_schedule_disjoint=True,
                whole_pair_target_multiset_preserved=True, expected_teacher_gradient_equals_mean_target=True,
                no_query_labels_in_split_or_targets=True)


def train(model, params, allviews, labels, packet, denominator, split, condition, steps, seed, weight):
    base.set_seed(seed)
    model.train()
    optimizers = base.configure_trainable(model, "joint", params)
    support = allviews[:25].cuda()
    probabilities = torch.as_tensor(packet["point_q"], dtype=torch.float32, device=support.device)
    selected_target = packet["shuffled"] if condition == "U40_shuffled" else packet["real"]
    target = torch.as_tensor(selected_target, dtype=torch.float32, device=support.device)
    records = []
    allowed = set(range(25)) if condition == "support" else (
        set(range(25)) | set(split["U10"] if condition == "U10" else split["U40"]))
    E = set(split["E"])
    for step in range(steps):
        order = torch.as_tensor(np.random.permutation(25), device=support.device)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        params.aux_container = {"label":labels[order]}
        logits = model(support[order,0], label=labels[order], params=params)
        hard = F.cross_entropy(logits, labels[order])
        soft = -(probabilities[order]*F.log_softmax(logits.float(),dim=1)).sum(1).mean()
        point = .5*hard+.5*soft
        assert torch.isfinite(point)
        point.backward()
        native_trace = logits.detach().float().cpu().numpy().tolist()
        del logits
        params.aux_container = {}
        cpu_rng,gpu_rng = torch.get_rng_state().clone(),torch.cuda.get_rng_state().clone()
        ids = list(range(25)) if condition == "support" else split["schedules"][condition][step]
        assert set(ids) <= allowed and not (set(ids) & E)
        view = step % 2
        loss_sum, auxlogits = 0., []
        for start in range(0,25,5):
            use = ids[start:start+5]
            # Retain the canonical native strides on replay; stream extra views to limit VRAM.
            block = support[start:start+5] if condition == "support" else allviews[use].cuda()
            index = torch.as_tensor(use,device=support.device)
            rt = target[index,view]
            with functional_evaluation(model,params) as forward:
                z = forward(block[:,0])
                zv = forward(block[:,view+1])
                # The pure branch has exactly the original squared-response loss.
                loss, _ = auxiliary_loss(z,zv,rt,rt,denominator,denominator,"pure_common")
                (weight*(5/25)*loss).backward()
                loss_sum += float(loss.detach())*(5/25)
                auxlogits.extend(torch.stack([z.detach(),zv.detach()],dim=1).float().cpu().numpy().tolist())
            del z,zv,loss,block,rt
        assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state())
        assert model.training and all(not x.merged for x in model.modules() if hasattr(x,"w_lora_A"))
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        for optimizer in optimizers:
            optimizer.step()
        records.append(dict(step=step, point_loss=float(point.detach()), hardCE=float(hard.detach()),
                            softCE=float(soft.detach()), response_loss=loss_sum,
                            total_loss=float(point.detach())+weight*loss_sum,
                            support_permutation=order.cpu().tolist(), view=view, training_logits=native_trace,
                            auxiliary_logits=auxlogits, auxiliary_indices=ids, auxiliary_RNG_unchanged=True))
    actual = {n:int(optimizers[1].state[p].get("step",0)) for n,p in model.named_parameters()
              if base.adaptation_group(n) == "lora"}
    assert len(actual) == 144 and all(v == steps for v in actual.values())
    params.aux_container = {}
    return dict(trajectory=records, actual_lora_optimizer_steps=actual, CoOp_update_steps=steps,
                response_weight=weight, denominator=denominator, condition=condition,
                labeled_rows=list(range(25)), auxiliary_allowed_rows=sorted(allowed),
                evaluation_rows=split["E"], heldout_E_used_for_adaptation=False,
                target_unlabeled_adaptation=condition != "support", no_changed_image_hard_labels=True)

