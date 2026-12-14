"""Unchanged response-rule diagnosis on all archived16100step tasks."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from response_target_qualification import ROOT, descriptor, fit, npdata, probability, read, response, score, sha, synthetic_smoke, unit, write
from response_replay_correspondence import scalar_score

CONFIG = ROOT / 'experiments/configs/response_rule_replication16.json'
SOURCES = ['scripts/response_rule_replication16.py', 'scripts/response_target_qualification.py',
           'scripts/response_replay_correspondence.py', str(CONFIG.relative_to(ROOT)),
           'docs/literature/response_correspondence_scope_20261022.json', 'docs/EXPERIMENT_RULES.md']


def register(cfg):
    parent = ROOT / cfg['parent_run']
    m = read(parent / 'metadata.json')
    assert m['status'] == 'completed_audited'
    assert sha(parent / 'summary.json') == m['summary_sha256']
    assert read(parent / 'audit.json')['status'] == 'passed'
    for name, h in m['source_hashes'].items():
        assert sha(parent / 'source' / name) == h
    tasks, inputs, splits = [read(parent / f) for f in ['tasks.json', 'inputs.json', 'splits.json']]
    assert len(tasks) == 16 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == cfg['episode_ids'] for d in cfg['datasets'])
    rows = [json.loads(l) for l in (parent / 'full_conditions.jsonl').read_text().splitlines()]
    pins = {str(parent / f): sha(parent / f) for f in ['metadata.json', 'registered_metadata.json', 'summary.json',
            'audit.json', 'tasks.json', 'inputs.json', 'images.json', 'splits.json', 'targets.npz', 'full_conditions.jsonl']}
    condition_paths = {}
    for item in inputs:
        tid = item['task_id']
        paths = {'native': item['native']['path']}
        assert sha(item['native']['path']) == item['native']['sha256']
        for c, entry in item['controls'].items():
            assert sha(entry['path']) == entry['sha256']
            paths[c] = entry['path']
        for row in rows:
            if row['task_id'] != tid:
                continue
            path = parent / row['output']
            assert sha(path) == row['output_sha256']
            assert row['steps'] == 100
            paths[row['condition']] = str(path)
        assert set(paths) == set(cfg['response_conditions']) - {'teacher_response'}
        condition_paths[tid] = paths
        for path in paths.values():
            pins[path] = sha(path)
        tp = parent / item['teacher_path']
        assert sha(tp) == item['teacher_sha256'] and sha(item['probe_input_path']) == item['probe_input_sha256']
        pins[str(tp)], pins[item['probe_input_path']] = item['teacher_sha256'], item['probe_input_sha256']
    prior = {}
    for name in ['qualification', 'correspondence', 'training_control']:
        path = ROOT / cfg[name + '_run']
        pm = read(path / 'metadata.json')
        assert pm['status'] == 'completed_audited' and sha(path / 'summary.json') == pm['summary_sha256']
        for f in ['metadata.json', 'summary.json']:
            pins[str(path / f)] = sha(path / f)
        prior[name] = str(path)
    for f in ['heads.npz', 'scores.npz']:
        path = Path(prior['qualification']) / f
        pins[str(path)] = sha(path)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_response_rule_replication16')
    run.mkdir()
    for name in SOURCES:
        dest = run / 'source' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                          ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    metadata = dict(status='registered_before_new16task_readout_fits', registered_UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg, source_hashes={f: sha(ROOT / f) for f in SOURCES}, input_hashes=pins, condition_paths=condition_paths,
        parent=str(parent), prior=prior, source_provenance=m['source_provenance'], weights_sha256=m['weights_sha256'],
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        python=sys.version, numpy=np.__version__, command=[sys.executable, *sys.argv],
        environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        baseline='ImportedCoOp+visual/textLoRA,SDRoff;auxiliarystudentsuseU40. No newneuralupdates.',
        new_readout_outcomes_opened=False, inherited_not_reloaded=['raw images', 'neural checkpoints'], goal_complete=False)
    write(run / 'registered_metadata.json', metadata)
    write(run / 'metadata.json', metadata)
    return run, metadata, tasks, {i['task_id']: i for i in inputs}, splits


def build_heads(run, m, tasks, inputs, splits):
    parent = Path(m['parent'])
    bank = npdata(parent / 'targets.npz')
    features, heads, errors = {}, {}, []
    for t in tasks:
        tid, S = t['task_id'], np.arange(25)
        E, U = np.array(splits[tid]['E']), np.array(splits[tid]['U40'])
        assert sorted(E.tolist() + U.tolist()) == list(range(25, 100)) and len(E) == 35 and len(U) == 40
        assert len(set(t['image_keys'])) == 100
        tp = npdata(parent / inputs[tid]['teacher_path'])
        rt = probability(tp['changed'] - tp['original'][:, :, None]) - .2
        exact = rt.mean(0)
        exact[S] = rt[S % 5, S]
        np.testing.assert_allclose(exact[np.r_[S, U]], bank[tid + '__real'][np.r_[S, U]], atol=1e-14, rtol=0)
        family = {'teacher_response': exact.reshape(100, 10)}
        for c, path in m['condition_paths'][tid].items():
            z = npdata(path)
            assert z['original'].shape == (100, 5) and z['changed'].shape == (100, 2, 5)
            family[c] = response(z)
            features[tid + '__' + c + '__original_E'] = z['original'][E].astype(float)
        op = descriptor(read(inputs[tid]['probe_input_path'])['interventions'])
        for c, x in family.items():
            features[tid + '__' + c + '__S'] = x[S]
            features[tid + '__' + c + '__E'] = x[E]
        features[tid + '__operator_descriptor__S'] = op[S]
        features[tid + '__operator_descriptor__E'] = op[E]
        features[tid + '__E_rows'] = E
        features[tid + '__teacher_original_E'] = tp['original'][:, E]
        y = np.repeat(np.arange(5), 5)
        for name, x in [('teacher_response', family['teacher_response'][S]), ('operator_descriptor', op[S])]:
            h = fit(x, y)
            for key, value in h.items():
                heads[tid + '__' + name + '__' + key] = np.asarray(value)
            a = (x - x.mean(0)) / float(h['radius']) if h['radius'] > 1e-12 else np.zeros_like(x)
            u, s, vt = np.linalg.svd(a, full_matrices=False)
            independent = (vt.T * (s / (s * s + .8))) @ u.T @ (np.eye(5)[y] - .2)
            errors.append(float(abs(h['w'] - independent).max()))
            np.testing.assert_allclose(h['w'], independent, atol=2e-12, rtol=1e-12)
    assert len(errors) == 32
    np.savez_compressed(run / 'features.npz', **features)
    np.savez_compressed(run / 'heads.npz', **heads)
    m.update(status='all32support_heads_fitted_before_E_scoring', primary_ridge_fits=32,
             independent_primal_reconstructions=32, max_primal_weight_error=max(errors),
             features_sha256=sha(run / 'features.npz'), heads_sha256=sha(run / 'heads.npz'))
    write(run / 'metadata.json', m)
    return features, heads


def evaluate(run, m, tasks, features, heads):
    parent = Path(m['parent'])
    original = {e['task_id']: e for e in read(parent / 'summary.json')['episodes']}
    old_heads = npdata(Path(m['prior']['qualification']) / 'heads.npz')
    old_scores = npdata(Path(m['prior']['qualification']) / 'scores.npz')
    old_correspondence = {e['task_id']: e for e in read(Path(m['prior']['correspondence']) / 'summary.json')['episodes']}
    old_controls = {e['task_id']: e for e in read(Path(m['prior']['training_control']) / 'summary.json')['episodes']}
    packets, episodes = {}, []
    cross_checked, constant_checked, max_error, original_checked = 0, 0, 0., 0
    old_head_checks, old_replay_checks = 0, 0
    for t in tasks:
        tid = t['task_id']
        E = features[tid + '__E_rows']
        truth = (E - 25) // 15
        context = features[tid + '__native__original_E']
        native = context.argmax(1)
        nc = native == truth
        h = {k: heads[tid + '__teacher_response__' + k] for k in ['mu', 'radius', 'w']}
        oh = {k: heads[tid + '__operator_descriptor__' + k] for k in ['mu', 'radius', 'w']}
        op_scores = score(features[tid + '__operator_descriptor__E'], oh)
        operator_fusion = .5 * unit(context) + .5 * unit(op_scores)
        rec = dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'], E_rows=E.tolist(), truth=truth.tolist(),
                   native_correct=int(nc.sum()), native_predictions=native.tolist(),
                   operator_fusion_correct=int((operator_fusion.argmax(1) == truth).sum()),
                   operator_head_correct=int((op_scores.argmax(1) == truth).sum()), conditions={})
        if t['episode_id'] == 4:
            for name in ['teacher_response', 'operator_descriptor']:
                for key in ['mu', 'radius', 'w']:
                    np.testing.assert_array_equal(heads[tid + '__' + name + '__' + key], old_heads[tid + '__' + name + '__' + key])
                old_head_checks += 1
            np.testing.assert_array_equal(operator_fusion, old_scores[tid + '__fusion_operator_descriptor'])
        for c in m['config']['response_conditions']:
            rs, re = features[tid + '__' + c + '__S'], features[tid + '__' + c + '__E']
            values = score(re, h)
            cross = .5 * unit(context[:, None]) + .5 * unit(values[None])
            predictions = cross.argmax(2)
            correct = predictions == truth[:, None]
            diag = predictions.diagonal()
            dc = diag == truth
            offmask = ~np.eye(35, dtype=bool)
            offcount = int(correct[offmask].sum())
            shifts = [dict(shift=k, correct=int(correct[np.arange(35), (np.arange(35) + k) % 35].sum())) for k in range(1, 35)]
            assert sum(x['correct'] for x in shifts) == offcount
            constants = {}
            for name, x in [('zero_response', np.zeros(10)), ('own_S_mean_response', rs.mean(0)), ('teacher_S_mean_response', h['mu'])]:
                scores = .5 * unit(context) + .5 * unit(score(x[None], h))
                pred = scores.argmax(1)
                for i in range(35):
                    ref = scalar_score(context[i], x, h)
                    max_error = max(max_error, float(abs(ref - scores[i]).max()))
                    np.testing.assert_allclose(ref, scores[i], atol=1e-11, rtol=1e-12)
                    assert int(ref.argmax()) == int(pred[i])
                    constant_checked += 1
                constants[name] = dict(correct=int((pred == truth).sum()), predictions=pred.tolist())
            assert constants['teacher_S_mean_response']['predictions'] == native.tolist()
            for i in range(35):
                for j in range(35):
                    ref = scalar_score(context[i], re[j], h)
                    max_error = max(max_error, float(abs(ref - cross[i, j]).max()))
                    np.testing.assert_allclose(ref, cross[i, j], atol=1e-11, rtol=1e-12)
                    assert int(ref.argmax()) == int(predictions[i, j])
                    cross_checked += 1
            v = dict(fixed_rule_correct=int(dc.sum()), fixed_rule_accuracy_pp=float(dc.mean() * 100),
                     fixed_rule_head_correct=int((values.argmax(1) == truth).sum()), fixed_rule_predictions=diag.tolist(),
                     native_rescues=int((~nc & dc).sum()), native_breaks=int((nc & ~dc).sum()),
                     offdiagonal_correct_events=offcount, offdiagonal_ordered_pairs=35 * 34,
                     offdiagonal_accuracy_pp=offcount * 100 / (35 * 34),
                     correspondence_effect_pp=float(dc.mean() * 100 - offcount * 100 / (35 * 34)),
                     all_nonzero_shifts=shifts, constants=constants)
            assert v['fixed_rule_correct'] - rec['native_correct'] == v['native_rescues'] - v['native_breaks']
            if c != 'teacher_response':
                actual = features[tid + '__' + c + '__original_E'].argmax(1)
                v['original_correct'] = int((actual == truth).sum())
                v['original_accuracy_pp'] = v['original_correct'] * 100 / 35
                assert abs(v['original_accuracy_pp'] - original[tid]['metrics'][c]['E_accuracy_pp']) < 1e-12
                original_checked += 1
            rec['conditions'][c] = v
            packets[tid + '__' + c + '__scores'] = cross
            packets[tid + '__' + c + '__predictions'] = predictions
            if t['episode_id'] == 4:
                alias = {'teacher_response': 'true_teacher_response', 'native': 'native_response100',
                         'real_response_anchor': 'real_student_response100'}.get(c)
                if alias:
                    old = old_correspondence[tid]['families'][alias]
                    assert old['correct_correspondence_correct'] == v['fixed_rule_correct']
                    assert old['reassignment_correct_events'] == offcount
                    np.testing.assert_array_equal(cross[np.arange(35), np.arange(35)], old_scores[tid + '__replay_fusion_' + alias])
                    old_replay_checks += 1
                if c == 'anchor_only':
                    old = old_controls[tid]['conditions']['anchor_only_100']
                    assert old['correct_correspondence_correct'] == v['fixed_rule_correct']
                    assert abs(old['reassignment_mean_accuracy_pp'] - v['offdiagonal_accuracy_pp']) < 1e-12
                    old_replay_checks += 1
        full = .5 * unit(context)[None] + .5 * unit(features[tid + '__teacher_original_E'])
        rec['full_teacher_fusion_function_accuracy_pp'] = [(p.argmax(1) == truth).mean() * 100 for p in full]
        rec['full_teacher_fusion_mean_accuracy_pp'] = float(np.mean(rec['full_teacher_fusion_function_accuracy_pp']))
        real, anchor, shuffled = [rec['conditions'][c] for c in ['real_response_anchor', 'anchor_only', 'shuffled_response_anchor']]
        rp, ap = np.asarray(real['fixed_rule_predictions']), np.asarray(anchor['fixed_rule_predictions'])
        rec['real_vs_anchor_images'] = dict(real_only_correct=int(((rp == truth) & (ap != truth)).sum()),
            anchor_only_correct=int(((ap == truth) & (rp != truth)).sum()), prediction_agreement=int((rp == ap).sum()))
        rec['primary_differences'] = dict(real_minus_anchor_accuracy_pp=real['fixed_rule_accuracy_pp'] - anchor['fixed_rule_accuracy_pp'],
            real_minus_anchor_rescues_per35_pp=(real['native_rescues'] - anchor['native_rescues']) * 100 / 35,
            real_minus_anchor_breaks_per35_pp=(real['native_breaks'] - anchor['native_breaks']) * 100 / 35,
            real_minus_Uonlyshuffled_correspondence_pp=real['correspondence_effect_pp'] - shuffled['correspondence_effect_pp'],
            teacher_response_minus_native_pp=rec['conditions']['teacher_response']['fixed_rule_accuracy_pp'] - rec['native_correct'] * 100 / 35,
            teacher_response_minus_operator_pp=(rec['conditions']['teacher_response']['fixed_rule_correct'] - rec['operator_fusion_correct']) * 100 / 35)
        assert abs(rec['primary_differences']['real_minus_anchor_accuracy_pp'] -
                   (rec['primary_differences']['real_minus_anchor_rescues_per35_pp'] - rec['primary_differences']['real_minus_anchor_breaks_per35_pp'])) < 1e-12
        episodes.append(rec)
    assert cross_checked == 16 * 8 * 35 * 35 and constant_checked == 16 * 8 * 3 * 35
    assert original_checked == 16 * 7 and old_head_checks == 8 and old_replay_checks == 16
    np.savez_compressed(run / 'all_pair_predictions.npz', **packets)
    audit = dict(status='passed', primary_ridge_heads=32, independent_primal_reconstructions=32,
        original4_head_arrays_exact=old_head_checks, original4_replay_cases_exact=old_replay_checks,
        independent_scalar_pair_scores=cross_checked, independent_scalar_constant_scores=constant_checked,
        original_model_accuracies_reproduced=original_checked, max_scalar_score_error=max_error,
        target_packet_S_U_verified_before_fit=True, exact_native_rescue_break_identity=True,
        teacher_mean_identity=True, shifted_pairs_count_identity=True)
    write(run / 'audit.json', audit)
    return episodes, audit


def statistics(episodes, cfg):
    output = {}
    for cohort, ids in cfg['statistics']['cohorts'].items():
        selected = [e for e in episodes if e['episode_id'] in ids]
        groups = [[e for e in selected if e['dataset'] == d] for d in cfg['datasets']]
        assert len({len(g) for g in groups}) == 1
        rng = np.random.default_rng(20261022)
        draws = [rng.integers(0, len(g), size=(8000, len(g))) for g in groups] if len(ids) > 1 else None
        contrasts = {}
        for key in selected[0]['primary_differences']:
            means = [np.array([e['primary_differences'][key] for e in g]) for g in groups]
            point = float(np.mean([v.mean() for v in means]))
            ci = np.quantile(np.mean([v[draw].mean(1) for v, draw in zip(means, draws)], axis=0), [.025, .975]).tolist() if draws is not None else None
            contrasts[key] = dict(mean_pp=point, descriptive_bootstrap95_pp=ci,
                                  by_dataset_mean_pp={d: float(v.mean()) for d, v in zip(cfg['datasets'], means)})
        values = {c: {key: float(np.mean([e['conditions'][c][key] for e in selected])) for key in
                  ['fixed_rule_accuracy_pp', 'native_rescues', 'native_breaks', 'offdiagonal_accuracy_pp', 'correspondence_effect_pp']} for c in cfg['response_conditions']}
        output[cohort] = dict(task_count=len(selected), episode_ids=ids, conditions=values, primary_contrasts=contrasts,
            native_original_accuracy_pp=float(np.mean([e['native_correct'] * 100 / 35 for e in selected])),
            operator_fusion_accuracy_pp=float(np.mean([e['operator_fusion_correct'] * 100 / 35 for e in selected])),
            full_teacher_fusion_mean_accuracy_pp=float(np.mean([e['full_teacher_fusion_mean_accuracy_pp'] for e in selected])))
    return output


def main():
    begin, cpu = time.monotonic(), time.process_time()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(signum, frame):
        raise TimeoutError('Registered CPU-stage wall budget exhausted;no automatic extension.')
    signal.signal(signal.SIGALRM, timeout)
    prior_failed_seconds = sum(a['tool_wall_seconds'] for a in cfg.get('prior_failed_attempts', []))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_total_seconds'] - prior_failed_seconds)
    run = None
    try:
        smoke = synthetic_smoke()
        run, m, tasks, inputs, splits = register(cfg)
        write(run / 'CPU_smoke.json', smoke)
        features, heads = build_heads(run, m, tasks, inputs, splits)
        episodes, audit = evaluate(run, m, tasks, features, heads)
        cohorts = statistics(episodes, cfg)
        keycounts, Skeys, Ukeys, Ekeys = Counter(), set(), set(), set()
        for t in tasks:
            keys = t['image_keys']
            keycounts.update(keys)
            Skeys.update(keys[:25])
            Ukeys.update(keys[i] for i in splits[t['task_id']]['U40'])
            Ekeys.update(keys[i] for i in splits[t['task_id']]['E'])
        for path, h in m['input_hashes'].items():
            assert sha(path) == h
        elapsed, peak = time.monotonic() - begin, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        assert elapsed + prior_failed_seconds < cfg['budget']['CPU_total_seconds'] and peak < cfg['budget']['host_memory_GiB'] * 2 ** 30
        result = dict(status='completed_audited_pending_interpretation', episodes=episodes, cohorts=cohorts, audit=audit,
            exposure=dict(role='Allolddevelopmenttasks;additional12notfreshholdouts', image_slots=sum(keycounts.values()),
                distinct_images=len(keycounts), images_in_multiple_tasks=sum(v > 1 for v in keycounts.values()),
                distinct_S=len(Skeys), distinct_U=len(Ukeys), distinct_E=len(Ekeys), S_E_cross_episode_overlap=len(Skeys & Ekeys)),
            resources=dict(CPU_stage_wall_seconds=elapsed, prior_failed_tool_wall_seconds=prior_failed_seconds,
                cumulative_CPU_stage_wall_including_prior_failure=elapsed + prior_failed_seconds,
                CPU_process_seconds=time.process_time() - cpu, peak_host_RSS_bytes=peak,
                GPU_seconds=0, new_model_forwards=0, primary_ridge_fits=32, independent_ridge_reconstructions=32,
                synthetic_smoke_ridge_solutions=2, neural_optimizer_steps=0),
            query_label_fitting=False, new_method_claim=False, goal_complete=False)
        write(run / 'summary.json', result)
        m.update(status='completed_audited', summary_sha256=sha(run / 'summary.json'), audit_sha256=sha(run / 'audit.json'),
                 prediction_packet_sha256=sha(run / 'all_pair_predictions.npz'), resources=result['resources'], new_readout_outcomes_opened=True)
        write(run / 'metadata.json', m)
        print(json.dumps(dict(run=str(run.relative_to(ROOT)), status=result['status'],
             primary={k: v['primary_contrasts'] for k, v in cohorts.items()}, resources=result['resources']), ensure_ascii=False), flush=True)
    except BaseException as exc:
        if run is not None:
            write(run / 'failure.json', dict(error=repr(exc), elapsed_seconds=time.monotonic() - begin, automatic_restart=False))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
