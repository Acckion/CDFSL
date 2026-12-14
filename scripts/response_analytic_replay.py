"""Fixed analytic response replay onactual targets andarchived matched states."""
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from response_target_qualification import ROOT, npdata, probability, read, score, sha, unit, write

CONFIG = ROOT/'experiments/configs/response_analytic_replay.json'
SOURCES = ['scripts/response_analytic_replay.py', 'scripts/response_target_qualification.py',
           str(CONFIG.relative_to(ROOT)), 'docs/literature/response_analytic_replay_20261022.json',
           'docs/EXPERIMENT_RULES.md']
EXCHANGE_FAMILIES = ['teacher_actual', 'real_response_anchor', 'anchor_only']


def center(x):
    return x-x.mean(-1, keepdims=True)


def decode_p(p):
    assert np.isfinite(p).all() and (p > 0).all()
    np.testing.assert_allclose(p.sum(-1), 1., atol=2e-14, rtol=0)
    return -center(np.log(p)).sum(-2)/3


def decode_logits(z0, zv):
    delta = zv-z0[:, None]
    shifted = delta-delta.max(-1, keepdims=True)
    logp = shifted-np.log(np.exp(shifted).sum(-1, keepdims=True))
    value = -center(delta).sum(-2)/3
    np.testing.assert_allclose(value, -center(logp).sum(-2)/3, atol=2e-12, rtol=1e-12)
    return value, probability(delta)-.2


def scalar_unit(x):
    z = [float(v)-math.fsum(float(a) for a in x)/5 for v in x]
    n = math.sqrt(math.fsum(a*a for a in z))
    return np.array([a/n for a in z]) if n > 1e-12 else np.zeros(5)


def smoke():
    rng = np.random.default_rng(20261022)
    p = probability(rng.normal(size=(5, 7, 2, 5)))
    meanp = (p-.2).mean(0)+.2
    j = np.log(meanp)-np.log(p).mean(0)
    np.testing.assert_allclose(decode_p(meanp)-decode_p(p).mean(0), -center(j).sum(-2)/3, atol=2e-14, rtol=0)
    zero = decode_p(np.full((7, 2, 5), .2))
    np.testing.assert_allclose(zero, 0., atol=1e-15, rtol=0)
    n = rng.normal(size=(7, 5))
    assert np.array_equal((.5*unit(n)+.5*unit(zero)).argmax(-1), n.argmax(-1))
    z0, zv = rng.normal(size=(7, 5)), rng.normal(size=(7, 2, 5))
    g, _ = decode_logits(z0, zv)
    np.testing.assert_allclose(g, decode_p(probability(zv-z0[:, None])), atol=2e-14, rtol=0)
    return dict(status='passed', decoder_identity=True, Jensen_identity=True, zero_response_native_identity=True,
                new_fits=0)


def register(cfg):
    cp, rp = [ROOT/cfg[k] for k in ['component_run', 'replay_run']]
    cm, rm = [read(p/'metadata.json') for p in [cp, rp]]
    for p, m in [(cp, cm), (rp, rm)]:
        assert m['status'] == 'completed_audited' and sha(p/'summary.json') == m['summary_sha256']
        for f, h in m['source_hashes'].items():
            assert sha(p/'source'/f) == h
    assert sha(rp/'features.npz') == rm['features_sha256']
    assert sha(rp/'heads.npz') == rm['heads_sha256']
    original = Path(rm['parent'])
    tasks, inputs, splits = [read(original/f) for f in ['tasks.json', 'inputs.json', 'splits.json']]
    assert len(tasks) == 16 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == cfg['episode_ids'] for d in cfg['datasets'])
    pins = {str(p/f): sha(p/f) for p, files in [(cp, ['metadata.json', 'summary.json']),
            (rp, ['metadata.json', 'summary.json', 'features.npz', 'heads.npz'])] for f in files}
    for f in ['metadata.json', 'tasks.json', 'inputs.json', 'splits.json', 'images.json', 'targets.npz']:
        pins[str(original/f)] = sha(original/f)
    assert pins[str(original/'targets.npz')] == rm['input_hashes'][str(original/'targets.npz')]
    for item in inputs:
        p = original/item['teacher_path']
        assert sha(p) == item['teacher_sha256']
        pins[str(p)] = item['teacher_sha256']
        paths = rm['condition_paths'][item['task_id']]
        assert set(paths) == set(cfg['model_conditions'])
        for path in paths.values():
            assert sha(path) == rm['input_hashes'][path]
            pins[path] = rm['input_hashes'][path]
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_response_analytic_replay')
    run.mkdir()
    for f in SOURCES:
        dest = run/'source'/f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/f, dest)
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    m = dict(status='registered_before_analytic_scores', config=cfg, registered_UTC=datetime.now(timezone.utc).isoformat(),
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             source_hashes={f: sha(ROOT/f) for f in SOURCES}, input_hashes=pins,
             replay_parent=str(rp), component_parent=str(cp), original_parent=str(original), condition_paths=rm['condition_paths'],
             source_provenance=rm['source_provenance'], weights_sha256=rm['weights_sha256'],
             command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
             environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
             exposure='All16olddevelopmenttasks withknownoverlap;no confirmation. SameS25/U40/E35.',
             inherited_not_freshly_revalidated=['raw images', 'neural checkpoints'],
             baseline='ImportedCoOp+bothencoderLoRA,SDRoff;auxiliarystudentsalso useU40. No newfit.', goal_complete=False)
    write(run/'registered_metadata.json', m)
    write(run/'metadata.json', m)
    return run, m, tasks, {i['task_id']: i for i in inputs}, splits


def prepare(run, m, tasks, inputs, splits):
    rp, original = Path(m['replay_parent']), Path(m['original_parent'])
    old, oldh, bank = [npdata(p) for p in [rp/'features.npz', rp/'heads.npz', original/'targets.npz']]
    data, audit = {}, dict(tasks=0, max_Jensen_identity_error=0., minimum_Jensen_gap=1., minimum_teacher_probability=1.,
                           scalar_scores_checked=0, max_scalar_score_error=0., positivity_rounding={})
    S = np.arange(25)
    for task in tasks:
        tid = task['task_id']
        E, U = np.asarray(splits[tid]['E']), np.asarray(splits[tid]['U40'])
        assert len(E) == 35 and len(U) == 40 and sorted(E.tolist()+U.tolist()) == list(range(25, 100))
        assert len(set(task['image_keys'])) == 100
        tp = npdata(original/inputs[tid]['teacher_path'])
        pf = probability(tp['changed']-tp['original'][:, :, None])
        rt = (pf-.2).mean(0)
        rt[S] = (pf-.2)[S % 5, S]
        np.testing.assert_allclose(rt, bank[tid+'__real'], atol=1e-14, rtol=0)
        rt = bank[tid+'__real']
        assert np.isfinite(rt).all()
        g = {'teacher_actual': decode_p(rt+.2)}
        gf = decode_p(pf)
        geometric = gf.mean(0)
        pmean = (pf-.2).mean(0)+.2
        j = np.log(pmean)-np.log(pf).mean(0)
        je = float(abs((decode_p(pmean)-geometric)-(-center(j).sum(-2)/3)).max())
        audit['max_Jensen_identity_error'] = max(audit['max_Jensen_identity_error'], je)
        audit['minimum_Jensen_gap'] = min(audit['minimum_Jensen_gap'], float(j.min()))
        audit['minimum_teacher_probability'] = min(audit['minimum_teacher_probability'], float((rt+.2).min()))
        assert je < 2e-14 and j.min() > -1e-12
        native = old[tid+'__native__original_E']
        data[tid+'__native_E'] = native
        data[tid+'__E_rows'], data[tid+'__U_rows'] = E, U
        data[tid+'__teacher_geometric'] = geometric[E]
        data[tid+'__teacher_functions'] = gf[:, E]
        data[tid+'__Jensen_correction'] = -center(j[E]).sum(-2)/3
        for c, path in m['condition_paths'][tid].items():
            z = npdata(path)
            z0, zv = z['original'].astype(float), z['changed'].astype(float)
            assert z0.shape == (100, 5) and zv.shape == (100, 2, 5)
            values, responses = decode_logits(z0, zv)
            g[c] = values
            for k, ids in [('S', S), ('E', E)]:
                np.testing.assert_array_equal(responses[ids].reshape(len(ids), 10), old[tid+'__'+c+'__'+k])
            reconstructed = responses+.2
            good = (reconstructed > 0).all(axis=(1, 2))
            err = float(abs(decode_p(reconstructed[good])-values[good]).max()) if good.any() else None
            audit['positivity_rounding'][tid+'__'+c] = dict(nonpositive_coordinates=int((reconstructed <= 0).sum()),
                valid_log_reconstruction_rows=int(good.sum()), max_decoded_cache_error_on_valid_rows=err,
                policy='Allrowsclassifiedusingstableoriginal-logitdecoder;no clipping orrowdropping.')
            data[tid+'__'+c+'__original_E'] = z0[E]
            data[tid+'__'+c+'__response_S'] = responses[S]
        data[tid+'__teacher_actual__response_S'] = rt[S]
        for c, values in g.items():
            data[tid+'__'+c+'__decoded'] = values
            data[tid+'__'+c+'__fusion'] = .5*unit(native)+.5*unit(values[E])
            for split, ids in [('S', S), ('U', U), ('E', E)]:
                delta = values[ids]-g['teacher_actual'][ids]
                direction = (unit(values[ids])*unit(g['teacher_actual'][ids])).sum(-1)
                data[tid+'__'+c+'__'+split+'__behavior'] = np.array([np.mean(delta*delta), direction.mean(),
                    int((np.linalg.norm(center(values[ids]), axis=-1) <= 1e-12).sum())])
            if c in m['config']['model_conditions']:
                data[tid+'__'+c+'__own_fusion'] = .5*unit(data[tid+'__'+c+'__original_E'])+.5*unit(values[E])
        for c in EXCHANGE_FAMILIES:
            v = g[c][E]
            data[tid+'__'+c+'__cross_fusion'] = .5*unit(native[:, None])+.5*unit(v[None])
            const = decode_p(data[tid+'__'+c+'__response_S'].mean(0)+.2)
            data[tid+'__'+c+'__constant_decoded'] = const
            data[tid+'__'+c+'__constant_fusion'] = .5*unit(native)+.5*unit(const)
            np.testing.assert_array_equal(data[tid+'__'+c+'__cross_fusion'][np.arange(35), np.arange(35)], data[tid+'__'+c+'__fusion'])
        h = {k: oldh[tid+'__operator_descriptor__'+k] for k in ['mu', 'radius', 'w']}
        op = score(old[tid+'__operator_descriptor__E'], h)
        data[tid+'__operator_decoded'] = op
        data[tid+'__operator_fusion'] = .5*unit(native)+.5*unit(op)
        data[tid+'__teacher_geometric_fusion'] = .5*unit(native)+.5*unit(geometric[E])
        data[tid+'__teacher_functions_fusion'] = .5*unit(native)[None]+.5*unit(gf[:, E])
        audit['tasks'] += 1
    np.savez_compressed(run/'scores.npz', **data)
    m.update(status='all_scores_saved_before_E_labels_or_metrics', scores_sha256=sha(run/'scores.npz'))
    write(run/'metadata.json', m)
    return data, audit


def evaluate(run, m, tasks, data, audit):
    old = {e['task_id']: e for e in read(Path(m['replay_parent'])/'summary.json')['episodes']}
    comp = {e['task_id']: e for e in read(Path(m['component_parent'])/'summary.json')['episodes']}
    episodes = []
    audit.update(old_original_outcomes=0, old_operator_outcomes=0, per_function_references=0)
    for t in tasks:
        tid = t['task_id']
        E, native = data[tid+'__E_rows'], data[tid+'__native_E']
        truth = (E-25)//15
        nc = native.argmax(-1) == truth
        assert int(nc.sum()) == old[tid]['native_correct']
        e = dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'], E_rows=E.tolist(),
                 truth=truth.tolist(), native_correct=int(nc.sum()), families={})
        def verify(n, g, out):
            ref = .5*scalar_unit(n)+.5*scalar_unit(g)
            error = float(abs(ref-out).max())
            assert error < 1e-11 and ref.argmax() == out.argmax()
            audit['max_scalar_score_error'] = max(audit['max_scalar_score_error'], error)
            audit['scalar_scores_checked'] += 1
        def record(fusion, context_ok):
            ok = fusion.argmax(-1) == truth
            return dict(correct=int(ok.sum()), accuracy_pp=float(ok.mean()*100),
                rescues=int((~context_ok & ok).sum()), breaks=int((context_ok & ~ok).sum()), predictions=fusion.argmax(-1).tolist())
        for c in ['teacher_actual', *m['config']['model_conditions']]:
            g = data[tid+'__'+c+'__decoded'][E]
            fusion = data[tid+'__'+c+'__fusion']
            rec = record(fusion, nc)
            rec['head_correct'] = int((g.argmax(-1) == truth).sum())
            rec['behavior'] = {k: dict(decoded_MSE=float(v[0]), normalized_direction_dot=float(v[1]), zero_vectors=int(v[2]))
                for k in ['S', 'U', 'E'] for v in [data[tid+'__'+c+'__'+k+'__behavior']]}
            for i in range(35):verify(native[i], g[i], fusion[i])
            if c in m['config']['model_conditions']:
                own = data[tid+'__'+c+'__original_E']
                oc = own.argmax(-1) == truth
                assert int(oc.sum()) == old[tid]['conditions'][c]['original_correct']
                audit['old_original_outcomes'] += 1
                rec['own_original_correct'] = int(oc.sum())
                rec['own_context'] = record(data[tid+'__'+c+'__own_fusion'], oc)
                for i in range(35):verify(own[i], g[i], data[tid+'__'+c+'__own_fusion'][i])
            if c in EXCHANGE_FAMILIES:
                cross = data[tid+'__'+c+'__cross_fusion']
                cp = cross.argmax(-1)
                correct = cp == truth[:, None]
                off = ~np.eye(35, dtype=bool)
                shifted = [int(correct[np.arange(35), (np.arange(35)+k)%35].sum()) for k in range(1, 35)]
                count = int(correct[off].sum())
                assert sum(shifted) == count
                rec['reassignment'] = dict(correct_events=count, total_events=35*34, accuracy_pp=count*100/(35*34), all_shift_correct=shifted)
                for i in range(35):
                    for j in range(35):verify(native[i], g[j], cross[i, j])
                constant = data[tid+'__'+c+'__constant_fusion']
                rec['support_mean_control'] = record(constant, nc)
                for i in range(35):verify(native[i], data[tid+'__'+c+'__constant_decoded'], constant[i])
            assert rec['correct']-e['native_correct'] == rec['rescues']-rec['breaks']
            e['families'][c] = rec
        op = data[tid+'__operator_fusion']
        e['operator'] = record(op, nc)
        assert e['operator']['correct'] == old[tid]['operator_fusion_correct']
        audit['old_operator_outcomes'] += 1
        for i in range(35):verify(native[i], data[tid+'__operator_decoded'][i], op[i])
        e['teacher_geometric'] = record(data[tid+'__teacher_geometric_fusion'], nc)
        for i in range(35):verify(native[i], data[tid+'__teacher_geometric'][i], data[tid+'__teacher_geometric_fusion'][i])
        ff = data[tid+'__teacher_functions_fusion']
        e['teacher_per_function'] = dict(correct_events=int((ff.argmax(-1) == truth).sum()), mean_accuracy_pp=float((ff.argmax(-1) == truth).mean()*100))
        assert e['teacher_per_function']['correct_events'] == comp[tid]['conditions']['residual']['correct_events']
        audit['per_function_references'] += 1
        for f in range(5):
            for i in range(35):verify(native[i], data[tid+'__teacher_functions'][f, i], ff[f, i])
        def a(c):return e['families'][c]['accuracy_pp']
        e['primary_contrasts'] = dict(teacher_minus_native=a('teacher_actual')-nc.mean()*100,
            teacher_minus_operator=a('teacher_actual')-e['operator']['accuracy_pp'],
            real_anchor_minus_anchor=a('real_response_anchor')-a('anchor_only'))
        e['secondary_contrasts'] = dict(teacher_minus_geometric=a('teacher_actual')-e['teacher_geometric']['accuracy_pp'],
            real_anchor_minus_shuffled=a('real_response_anchor')-a('shuffled_response_anchor'),
            real_minus_point=a('real_response')-a('point_only'), real_anchor_minus_real=a('real_response_anchor')-a('real_response'),
            real_anchor_own_gain=e['families']['real_response_anchor']['own_context']['accuracy_pp']-e['families']['real_response_anchor']['own_original_correct']*100/35,
            real_own_gain=e['families']['real_response']['own_context']['accuracy_pp']-e['families']['real_response']['own_original_correct']*100/35)
        episodes.append(e)
    assert audit['old_original_outcomes'] == 112 and audit['old_operator_outcomes'] == audit['per_function_references'] == 16
    assert audit['scalar_scores_checked'] == 72800
    audit['status'] = 'passed'
    write(run/'audit.json', audit)
    return episodes


def summarize(episodes, cfg):
    groups = [[e for e in episodes if e['dataset'] == d] for d in cfg['datasets']]
    values = {}
    for name, es in [('all', episodes), *zip(cfg['datasets'], groups)]:
        values[name] = dict(task_count=len(es), E_slots=35*len(es), native_correct=sum(e['native_correct'] for e in es),
            operator_correct=sum(e['operator']['correct'] for e in es),
            teacher_geometric_correct=sum(e['teacher_geometric']['correct'] for e in es),
            teacher_per_function_accuracy_pp=float(np.mean([e['teacher_per_function']['mean_accuracy_pp'] for e in es])),
            families={c: dict(correct=sum(e['families'][c]['correct'] for e in es),
                rescues=sum(e['families'][c]['rescues'] for e in es), breaks=sum(e['families'][c]['breaks'] for e in es),
                own_correct=sum(e['families'][c].get('own_context', {}).get('correct', 0) for e in es) if c in cfg['model_conditions'] else None,
                own_original_correct=sum(e['families'][c].get('own_original_correct', 0) for e in es) if c in cfg['model_conditions'] else None,
                reassignment_accuracy_pp=float(np.mean([e['families'][c]['reassignment']['accuracy_pp'] for e in es])) if c in EXCHANGE_FAMILIES else None,
                support_mean_correct=sum(e['families'][c]['support_mean_control']['correct'] for e in es) if c in EXCHANGE_FAMILIES else None)
                for c in ['teacher_actual', *cfg['model_conditions']]} )
    rng = np.random.default_rng(20261022)
    draws = [rng.integers(0, 4, size=(8000, 4)) for _ in groups]
    contrasts = {}
    for kind in ['primary_contrasts', 'secondary_contrasts']:
        contrasts[kind] = {}
        for key in episodes[0][kind]:
            data = [np.array([e[kind][key] for e in g]) for g in groups]
            boot = np.mean([a[b].mean(1) for a, b in zip(data, draws)], axis=0)
            contrasts[kind][key] = dict(mean_pp=float(np.mean(data)), descriptive_bootstrap95_pp=np.quantile(boot, [.025, .975]).tolist(),
                by_dataset_mean_pp={d: float(a.mean()) for d, a in zip(cfg['datasets'], data)})
    return dict(values=values, contrasts=contrasts)


def main():
    begin, cpu = time.monotonic(), time.process_time()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(_signum, _frame):raise TimeoutError('Registered180second CPU stage exhausted;no automatic extension.')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_stage_wall_seconds'])
    run = None
    try:
        check = smoke()
        run, m, tasks, inputs, splits = register(cfg)
        write(run/'smoke.json', check)
        data, audit = prepare(run, m, tasks, inputs, splits)
        episodes = evaluate(run, m, tasks, data, audit)
        metrics = summarize(episodes, cfg)
        resources = dict(CPU_stage_wall_seconds=time.monotonic()-begin, CPU_process_seconds=time.process_time()-cpu,
                         peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         GPU_seconds=0, new_model_forwards=0, new_readout_fits=0, new_neural_fits=0)
        assert resources['peak_host_RSS_bytes'] < cfg['budget']['host_memory_GiB']*1024**3
        summary = dict(status='completed_audited_pending_interpretation', episodes=episodes, metrics=metrics,
                       audit=audit, resources=resources, new_method_claim=False, confirmation_claim=False, goal_complete=False)
        write(run/'summary.json', summary)
        m.update(status='completed_audited', summary_sha256=sha(run/'summary.json'), resources=resources)
        write(run/'metadata.json', m)
        import json
        print(json.dumps(dict(run=str(run), status=m['status'], metrics=metrics, resources=resources), ensure_ascii=False), flush=True)
    except BaseException as exc:
        if run is not None:write(run/'failure.json', dict(error=repr(exc), CPU_stage_seconds=time.monotonic()-begin))
        raise
    finally:signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':main()
