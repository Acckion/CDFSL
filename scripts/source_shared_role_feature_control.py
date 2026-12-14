"""One-sided source attainability control; no image encoder or target-data access."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time

STARTED = time.monotonic()

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def save(p, v):
    with p.open('x') as f:
        json.dump(v, f, indent=2, ensure_ascii=False)
        f.write('\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def scores(table, ids):
    # A single global row is gathered in every role; there is no support detach.
    x = F.normalize(table[ids], dim=-1)
    x = x - x[:, :25].mean(1, keepdim=True)
    x = x / x[:, :25].square().sum(-1).mean(1).sqrt()[:, None, None]
    s, q = x[:, :25], x[:, 25:]
    y = torch.eye(5, dtype=x.dtype)[torch.arange(5).repeat_interleave(5)] - .2
    return (q @ s.transpose(1, 2)) @ torch.linalg.solve(
        s @ s.transpose(1, 2) + torch.eye(25, dtype=x.dtype),
        y.expand(len(ids), -1, -1)) + .2


def logits(s):
    return 8 * (s - s.mean(-1, keepdim=True))


def objective(s, m):
    # Mean over BOTH episodes and queries. kl_div(batchmean) on a 3D tensor
    # instead divides only by the episode count and changes the scale by25.
    return 2 * (m * (m.log() - F.log_softmax(logits(s), dim=-1))).sum(-1).mean()


def numpy_score(feature, selected, primal=False):
    x = np.asarray(feature[selected], dtype=np.float64)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    x = x - x[:25].mean(0)
    x = x / np.sqrt(np.square(x[:25]).sum(1).mean())
    y = np.eye(5)[np.arange(5).repeat(5)] - .2
    if primal:
        B = np.linalg.solve(x[:25].T @ x[:25] + np.eye(512), x[:25].T @ y)
        return x[25:] @ B + .2
    return x[25:] @ x[:25].T @ np.linalg.solve(x[:25] @ x[:25].T + np.eye(25), y) + .2


def np_logp(score):
    z = 8 * (score - score.mean(-1, keepdims=True))
    z -= z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def metrics(score, original, effective, wrong):
    lp = np_logp(score).reshape(-1, 5)
    qq = original.reshape(-1, 5)
    mm = effective.reshape(-1, 5)
    y = np.tile(np.arange(5).repeat(5), 512)
    other = np.arange(5)[None, :] != y[:, None]
    r = qq[other].reshape(-1, 4)
    r /= r.sum(1, keepdims=True)
    lr = lp[other].reshape(-1, 4)
    lr -= np.log(np.exp(lr).sum(1, keepdims=True))
    ckl = (r * (np.log(r) - lr)).sum(1)
    full = (mm * (np.log(mm) - lp)).sum(1)
    prob = np.exp(lp)
    pred = lp.argmax(1)
    original_pred = qq.argmax(1)
    return dict(original_conditional_KL_on_teacher_errors=float(ckl[wrong].mean()),
                copied_original_teacher_errors=int((pred[wrong] == original_pred[wrong]).sum()),
                source_teacher_error_correct=int((pred[wrong] == y[wrong]).sum()),
                source_total_correct=int((pred == y).sum()),
                mean_effective_target_KL=float(full.mean()),
                max_effective_target_KL=float(full.max()),
                mean_absolute_probability_error=float(np.abs(prob - mm).mean()),
                maximum_absolute_probability_error=float(np.abs(prob - mm).max()),
                mean_KL_per_episode=full.reshape(512, 25).mean(1).tolist())


def smoke(W, ids, q, m, archive, cfg):
    from source_task_direction_kd import task_torch
    p = cfg['verification']
    with torch.no_grad():
        initial = torch.cat([scores(W, ids[i:i+32]) for i in range(0, 512, 32)])
    err = float(np.abs(initial.numpy() - archive).max())
    assert err < p['score_atol'], err
    for i in [0, 31, 256, 511]:
        torch.testing.assert_close(initial[i], task_torch(W[ids[i]]), atol=p['score_atol'], rtol=0)
        np.testing.assert_allclose(initial[i].numpy(), numpy_score(W.detach().numpy(), ids[i].numpy()), atol=p['score_atol'], rtol=0)
    v = W.detach().clone().requires_grad_(True)
    s = scores(v, ids[:2])
    ce = F.cross_entropy(logits(s).reshape(-1, 5), torch.arange(5).repeat_interleave(5).repeat(2))
    kd = (q[:2] * (q[:2].log() - F.log_softmax(logits(s), -1))).sum(-1).mean()
    g1 = torch.autograd.grad(ce + kd, v, retain_graph=True)[0]
    g2 = torch.autograd.grad(objective(s, m[:2]), v)[0]
    ge = float((g1 - g2).abs().max())
    assert ge < p['gradient_atol'], ge
    # Locate, without using labels/outcomes, an image present in opposite roles.
    roles = {}
    pair = None
    for i, row in enumerate(ids.numpy()):
        for j, image in enumerate(row):
            role = int(j >= 25)
            if (int(image), 1-role) in roles:
                pair = (roles[(int(image), 1-role)][0], i, int(image))
                break
            roles.setdefault((int(image), role), (i, j))
        if pair is not None:
            break
    assert pair is not None and pair[0] != pair[1]
    selected = list(pair[:2])
    v = W.detach().clone().requires_grad_(True)
    loss = objective(scores(v, ids[selected]), m[selected])
    shared = torch.autograd.grad(loss, v)[0]
    separate = torch.zeros_like(v)
    for i in selected:
        separate += torch.autograd.grad(objective(scores(v, ids[i:i+1]), m[i:i+1]), v)[0] / 2
    se = float((shared - separate).abs().max())
    assert se < p['gradient_atol'], se
    fd_errors = []
    for i, j in [(pair[2], 0), (pair[2], 73), (int(ids[selected[0], 0]), 9), (int(ids[selected[1], 49]), 11)]:
        plus = W.detach().clone()
        minus = W.detach().clone()
        plus[i, j] += p['finite_difference_h']
        minus[i, j] -= p['finite_difference_h']
        fd = float((objective(scores(plus, ids[selected]), m[selected]) - objective(scores(minus, ids[selected]), m[selected])) / (2*p['finite_difference_h']))
        fd_errors.append(abs(fd - float(shared[i, j])))
    assert max(fd_errors) < p['finite_difference_atol'], fd_errors
    v = W.detach().clone().requires_grad_(True)
    ss = scores(v, ids[selected])
    own = F.softmax(logits(ss.detach()), -1)
    own_loss = objective(ss, own)
    own_grad = torch.autograd.grad(own_loss, v)[0]
    assert abs(float(own_loss)) < 1e-12 and float(own_grad.abs().max()) < 1e-12
    return dict(status='passed', archive_max_score_error=err,
                objective_gradient_equivalence_max_error=ge, shared_role_gradient_max_error=se,
                shared_role_episode_image=list(pair), finite_difference_max_error=max(fd_errors),
                self_target_loss=float(own_loss), self_target_max_gradient=float(own_grad.abs().max()),
                support_and_query_gradients_live=True), initial.numpy()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    cfg_path = ROOT / 'experiments/configs/source_shared_role_feature_control.json'
    cfg = read(cfg_path)
    b, p = cfg['budget'], cfg['fixed_protocol']
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('registered CPU wall cap')))
    signal.setitimer(signal.ITIMER_REAL, b['CPU_total_seconds']-(time.monotonic()-STARTED))
    torch.set_num_threads(b['CPU_threads'])
    torch.set_num_interop_threads(1)
    torch.manual_seed(p['seed'])
    torch.use_deterministic_algorithms(True)
    parent = ROOT / cfg['parent_run']
    assert read(parent/'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    feature_path = parent/'source_raw_ce_kd_relation_preserving_repair_features.npz'
    record = read(parent/'source_raw_ce_kd_relation_preserving_repair_record.json')
    assert sha(feature_path) == record['output_hashes'][feature_path.name]
    inputs = [feature_path, parent/'source_schedule.npz', parent/'seen_comparison_scores.npz',
              parent/'source_acquisition_arrays.npz', parent/'analysis.json', parent/'environment.json',
              parent/'registration.json', parent/'completed_research_unit_receipt.json', ROOT/cfg['target_file']]
    code = [cfg_path, Path(__file__).resolve(), ROOT/cfg['literature_scope'], ROOT/cfg['prior_evidence'],
            ROOT/'scripts/source_task_direction_kd.py', ROOT/'docs/EXPERIMENT_RULES.md']
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_shared_role_feature_control')
    run.mkdir()
    for path in code:
        shutil.copy2(path, run/path.name)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'], cwd=ROOT))
    reg = dict(status='registered_before_new_optimization', UTC=datetime.now(timezone.utc).isoformat(),
               config=cfg, pid=os.getpid(), input_and_code_sha256={str(x.relative_to(ROOT)):sha(x) for x in inputs+code},
               command=[sys.executable,*sys.argv], python=sys.version, numpy=np.__version__, torch=torch.__version__,
               git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
               platform=platform.platform(), environment_inherited=str((parent/'environment.json').relative_to(ROOT)),
               CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'], deterministic=True,
               CPU_threads=torch.get_num_threads(), new_target_or_validation_access=False)
    save(run/'registration.json',reg)
    print(json.dumps(dict(stage='registered',run=str(run.relative_to(ROOT)),pid=os.getpid(),CPU_cap_seconds=b['CPU_total_seconds'])),flush=True)
    with np.load(parent/'source_schedule.npz') as z:
        indices = z['indices'].copy()
        classes = z['classes'].copy()
    assert indices.shape == (512,50) and len(set(indices.reshape(-1).tolist())) == 2048
    for row, cls in zip(indices,classes):
        assert len(set(row.tolist())) == 50
        np.testing.assert_array_equal(row//32,np.r_[cls.repeat(5),cls.repeat(5)])
    with np.load(feature_path) as z:
        feature = np.asarray(z['train'],dtype=np.float64)
    assert feature.shape == (2048,512) and np.isfinite(feature).all()
    with np.load(ROOT/cfg['target_file']) as z:
        original = z['original'].copy()
        keep = z['corrected_mass_original_relations'].copy()
    labels = np.broadcast_to(np.eye(5)[np.arange(5).repeat(5)],(512,25,5)).copy()
    m = (labels+keep)/2
    assert np.isfinite(m).all() and (m>0).all()
    np.testing.assert_allclose(m.sum(-1),1,atol=1e-12,rtol=0)
    wrong = original.reshape(-1,5).argmax(1) != labels.reshape(-1,5).argmax(1)
    assert int(wrong.sum()) == 382
    with np.load(parent/'seen_comparison_scores.npz') as z:
        archive = z['raw_ce_kd_relation_preserving_repair'].copy()
        rscore = z['raw_ce_kd_real'].copy()
        pscore = z['raw_ce_kd_probability_shift'].copy()
    W = torch.nn.Parameter(F.normalize(torch.from_numpy(feature),dim=1))
    ids = torch.from_numpy(indices)
    tq, tm = torch.from_numpy(keep), torch.from_numpy(m)
    checks, initial_score = smoke(W,ids,tq,tm,archive,cfg)
    save(run/'smoke.json',checks)
    print(json.dumps(dict(stage='smoke_passed',shared_image=checks['shared_role_episode_image'])),flush=True)
    before = metrics(initial_score,original,m,wrong)
    opt = torch.optim.Adam([W],lr=p['lr'],betas=tuple(p['betas']),eps=p['eps'],weight_decay=p['weight_decay'])
    loss_trace = []
    for step in range(p['updates']):
        start = (step*p['episode_batch']) % 512
        sl = slice(start,start+p['episode_batch'])
        opt.zero_grad(set_to_none=True)
        loss = objective(scores(W,ids[sl]),tm[sl])
        assert torch.isfinite(loss)
        loss.backward()
        assert W.grad is not None and torch.isfinite(W.grad).all()
        opt.step()
        with torch.no_grad():
            W.div_(W.norm(dim=1,keepdim=True))
        loss_trace.append(float(loss.detach()))
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 < b['host_RSS_GiB']*1024**3
        if (step+1)%128==0:
            print(json.dumps(dict(stage='free_features',updates=step+1,planned=p['updates'],elapsed_seconds=time.monotonic()-STARTED)),flush=True)
    assert int(opt.state[W]['step']) == 512
    final_feature = W.detach().numpy().copy()
    with torch.no_grad():
        final_score = torch.cat([scores(W,ids[i:i+32]) for i in range(0,512,32)]).numpy()
    endpoint = metrics(final_score,original,m,wrong)
    independent = np.array([numpy_score(final_feature,row) for row in indices])
    np.testing.assert_allclose(independent,final_score,atol=cfg['verification']['score_atol'],rtol=0)
    primal_error = 0.
    for i in range(0,512,16):
        primal_error=max(primal_error,float(np.abs(numpy_score(final_feature,indices[i],primal=True)-final_score[i]).max()))
    assert primal_error < cfg['verification']['score_atol'], primal_error
    assert np.max(np.abs(np.linalg.norm(final_feature,axis=1)-1)) < cfg['verification']['unit_norm_atol']
    # Independently recompute all382 conditional KL and copied-error decisions.
    scalar_kl, copied, correct = [],0,0
    for j in np.flatnonzero(wrong):
        yy = (j%25)//5
        sc = final_score.reshape(-1,5)[j].tolist()
        zz = [8*(v-math.fsum(sc)/5) for v in sc]
        rest = [i for i in range(5) if i!=yy]
        qr = original.reshape(-1,5)[j]
        den = math.fsum(float(qr[i]) for i in rest)
        rr = [float(qr[i])/den for i in rest]
        shift=max(zz[i] for i in rest)
        ld=shift+math.log(math.fsum(math.exp(zz[i]-shift) for i in rest))
        scalar_kl.append(math.fsum(r*(math.log(r)-zz[i]+ld) for r,i in zip(rr,rest)))
        pred = max(range(5),key=lambda i:zz[i])
        copied += int(pred == int(qr.argmax()))
        correct += int(pred == yy)
    assert abs(math.fsum(scalar_kl)/382-endpoint['original_conditional_KL_on_teacher_errors']) < 1e-11
    assert copied == endpoint['copied_original_teacher_errors'] and correct == endpoint['source_teacher_error_correct']
    reference_R=metrics(rscore,original,m,wrong)
    reference_PS=metrics(pscore,original,m,wrong)
    rk=reference_R['original_conditional_KL_on_teacher_errors']
    pk=reference_PS['original_conditional_KL_on_teacher_errors']
    ek=endpoint['original_conditional_KL_on_teacher_errors']
    restored=(pk-ek)/(pk-rk)
    strong=bool(ek<=.1 and restored>=.5 and copied<=8 and endpoint['mean_effective_target_KL']<=.01)
    np.savez_compressed(run/'endpoint_arrays.npz',feature=final_feature,score=final_score,
                        initial_score=initial_score,indices=indices,original=original,effective=m,wrong=wrong,
                        objective_trace=np.array(loss_trace),scalar_teacher_error_KL=np.array(scalar_kl))
    elapsed=time.monotonic()-STARTED
    assert elapsed < b['CPU_total_seconds']
    result=dict(status='completed_and_verified_shared_role_feature_control',run=str(run.relative_to(ROOT)),
                UTC=datetime.now(timezone.utc).isoformat(),smoke=checks,before=before,endpoint=endpoint,
                reference_original_KD=reference_R,reference_PS=reference_PS,
                fraction_of_PS_excess_conditional_KL_reversed=float(restored),strong_approximate_witness=strong,
                checks=dict(numpy_dual_readouts=512,numpy_primal_readouts=32,scalar_teacher_error_rows=382,
                            max_dual_score_error=float(np.abs(independent-final_score).max()),
                            max_primal_score_error=primal_error,all_images_shared_across_roles=True,
                            all512updates_completed=True),
                resources=dict(CPU_wall_seconds=elapsed,CPU_cap_seconds=b['CPU_total_seconds'],
                               peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,
                               new_encoder_fits=0,new_visual_forwards=0,new_target_fits=0),
                endpoint_arrays_sha256=sha(run/'endpoint_arrays.npz'),
                interpretation=('A single finite-source feature table supplies a strong approximate acquisition witness across both roles; no encoder or new-image inference is supplied.' if strong else
                                'This finite optimization did not meet the conjunctive approximate-witness reference. Neither incompatibility nor encoder/optimizer incapacity is established.'),
                target_or_validation_evaluation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    save(run/'result.json',result)
    save(run/'completed_research_unit_receipt.json',dict(status='completed_and_curated',run=str(run.relative_to(ROOT)),
         result_sha256=sha(run/'result.json'),registration_sha256=sha(run/'registration.json'),
         no_live_workers_after_exit=True,**result['resources']))
    print(json.dumps({k:v for k,v in result.items() if k in ['status','run','fraction_of_PS_excess_conditional_KL_reversed','strong_approximate_witness','resources']}),flush=True)


if __name__=='__main__':
    main()
