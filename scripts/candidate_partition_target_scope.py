"""Availability of fixed target functions on archived development tasks; no fitting."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
from teacher_head_transport import ROOT, read, write, sha, unit_log, counts


CONFIG = ROOT / 'experiments/configs/candidate_partition_target_scope.json'


def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def targets(native, teacher):
    pair = np.argsort(-native, axis=1, kind='stable')[:, :2]
    mask = np.zeros_like(native, dtype=bool); mask[np.arange(len(pair))[:, None], pair] = True
    result = {}
    for mode in ['TT', 'TN', 'NT', 'NN']:
        p = teacher if mode[0] == 'T' else native
        r = teacher if mode[1] == 'T' else native
        r = r / r.sum(1, keepdims=True)
        mass = np.where(mask, r, 0).sum(1, keepdims=True)
        cond = p / np.where(mask, p, 0).sum(1, keepdims=True)
        value = np.where(mask, mass * cond, r)
        np.testing.assert_allclose(value.sum(1), 1, atol=1e-14, rtol=0)
        assert (value > 0).all() and np.isfinite(value).all()
        for source in [value, p]:
            assert (np.where(mask, source, 0).sum(1) > 0).all()
        a = np.where(mask, value, 0); b = np.where(mask, p, 0)
        np.testing.assert_allclose(a / a.sum(1, keepdims=True), b / b.sum(1, keepdims=True), atol=1e-14, rtol=0)
        if mode in ['TT', 'NN']:
            reference = teacher if mode == 'TT' else native
            np.testing.assert_allclose(value, reference, atol=1e-14, rtol=0)
            value = reference.copy()
        result[mode] = value
    return pair, result


def predict(native, pair, p):
    gn = unit_log(np.log(native)); gp = unit_log(np.log(p))
    margin = np.log(p[np.arange(len(pair)), pair[:, 1]]) - np.log(p[np.arange(len(pair)), pair[:, 0]])
    return dict(standalone=p.argmax(1), fused=(gn + gp).argmax(1),
                restricted=pair[np.arange(len(pair)), (margin > 1e-12).astype(int)])


def smoke():
    rng = np.random.default_rng(20261022)
    native = rng.dirichlet(np.ones(5), 1000); teacher = rng.dirichlet(np.ones(5), 1000)
    pair, bank = targets(native, teacher)
    prediction = predict(native, pair, bank['TN'])
    for kind in ['standalone', 'fused']:
        assert (pair == prediction[kind][:, None]).any(1).all()
    return dict(status='passed', random_positive_distributions=1000,
                native_rest_top2_bound_verified=True, coherent_optima_and_same_pair_conditionals=True)


def bootstrap(diff):
    assert diff.shape == (4, 15)
    rng = np.random.default_rng(20261022)
    draw = rng.integers(0, 15, (8000, 4, 15))
    by_domain = np.take_along_axis(np.broadcast_to(diff, (8000, 4, 15)), draw, axis=2).mean(2) * 100
    macro = by_domain.mean(1)
    return dict(mean_pp=float(diff.mean() * 100), development_CI98_75_pp=np.quantile(macro, [.00625, .99375]).tolist(),
                descriptive_CI95_pp=np.quantile(macro, [.025, .975]).tolist(),
                per_domain_mean_pp=(diff.mean(1) * 100).tolist(),
                per_domain_descriptive_CI95_pp=np.quantile(by_domain, [.025, .975], axis=0).T.tolist())


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic(); cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU target-scope budget')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_seconds'])
    teacher_root = ROOT / cfg['teacher_cache']; proposal = ROOT / cfg['proposal_parent']
    transport = ROOT / cfg['transport_parent']; pilot = ROOT / cfg['pilot']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run = ROOT / 'experiments/runs' / (stamp + '_candidate_partition_target_scope'); run.mkdir()
    sources = ['scripts/candidate_partition_target_scope.py', 'scripts/teacher_head_transport.py', str(CONFIG.relative_to(ROOT)), 'docs/EXPERIMENT_RULES.md', *cfg['literature']]
    for source in sources:
        dst = run / 'source' / source; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / source, dst)
    registration = dict(status='registered_before_new_ideal_functions', UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
                        source_sha256={f:sha(ROOT / f) for f in sources}, input_sha256={},
                        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                        command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
                        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
                        parent_outcomes_previously_exposed=True, formal_outcomes_opened=False,
                        confirmation=False, new_method_claim=False, goal_complete=False)
    write(run / 'registration.json', registration)
    (run / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=ROOT))
    (run / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    try:
        tasks = read(transport / 'tasks.json'); heads = {x['task_id']:x for x in read(teacher_root / 'inputs.json')}
        teacher_tasks = {x['task_id']:x for x in read(teacher_root / 'tasks.json')}
        original_registration = read(transport / 'registration.json'); pins = {}
        for folder, files in [(transport, ['registration.json', 'result.json', 'tasks.json', 'predictions.npz', 'predictions_frozen_before_accuracy.json']),
                              (proposal, ['registration.json', 'result.json', 'audit.json', 'predictions.npz']),
                              (teacher_root, ['metadata.json', 'tasks.json', 'inputs.json']),
                              (pilot, ['metadata.json', 'summary.json', 'scores.npz', 'splits.json', 'independent_execution_audit.json', 'independent_classification_audit.json', 'objective_contract/ideal_targets.npz', 'objective_contract/target_accounting.json'])]:
            for f in files: pins[str((folder / f).relative_to(ROOT))] = sha(folder / f)
        assert len(tasks) == 64 and set(t['dataset'] for t in tasks) == set(cfg['datasets'])
        assert read(transport / 'result.json')['audit']['status'] == 'passed'
        assert read(proposal / 'audit.json')['status'] == 'passed'
        assert read(pilot / 'independent_execution_audit.json')['status'] == read(pilot / 'independent_classification_audit.json')['status'] == 'passed'
        for task in tasks:
            tid = task['task_id']; item = heads[tid]
            assert task['assignments'] == teacher_tasks[tid]['assignments'] and task['image_keys'] == teacher_tasks[tid]['image_keys']
            for path in [Path(item['native']), teacher_root / item['head_path']]:
                key = str(path.relative_to(ROOT)); actual = sha(path)
                assert actual == original_registration['input_sha256'][key]
                pins[key] = actual
        registration['input_sha256'] = pins; write(run / 'registration.json', registration); write(run / 'tasks.json', tasks)
        controls = dict(synthetic=smoke(), task_replays=[])
        arrays = {}; predictions = {}; sources_used = []
        with np.load(transport / 'predictions.npz', allow_pickle=False) as old, np.load(proposal / 'predictions.npz', allow_pickle=False) as prior, np.load(pilot / 'scores.npz', allow_pickle=False) as actual, np.load(pilot / 'objective_contract/ideal_targets.npz', allow_pickle=False) as ideal:
            for task in tasks:
                tid = task['task_id']; item = heads[tid]
                with np.load(item['native'], allow_pickle=False) as z: native = softmax(z['native_logits'])
                with np.load(teacher_root / item['head_path'], allow_pickle=False) as z: teacher = softmax(4 * z['z']).mean(0)
                assert native.shape == teacher.shape == (100, 5)
                pair, bank = targets(native, teacher)
                np.testing.assert_allclose(unit_log(np.log(native)), old[tid + '__native'], atol=2e-12, rtol=0)
                reconstructed = .5 * (unit_log(np.log(native)) + unit_log(np.log(teacher)))
                np.testing.assert_allclose(reconstructed[25:], old[tid + '__teacher'][25:], atol=2e-12, rtol=0)
                bank_predictions = {mode:predict(native, pair, p) for mode, p in bank.items()}
                previous = prior[tid + '__predictions']
                for got, ref in [(native.argmax(1), previous[:, 0]), (bank_predictions['TT']['restricted'], previous[:, 1]), (bank_predictions['TT']['standalone'], previous[:, 2]), (bank_predictions['TT']['fused'], previous[:, 3])]:
                    np.testing.assert_array_equal(got[25:], ref[25:])
                for kind in ['standalone', 'fused']:
                    assert (pair == bank_predictions['TN'][kind][:, None]).any(1).all()
                np.testing.assert_array_equal(bank_predictions['TT']['restricted'], bank_predictions['TN']['restricted'])
                np.testing.assert_array_equal(bank_predictions['NT']['restricted'], bank_predictions['NN']['restricted'])
                if task['episode_id'] == cfg['context_episode_id']:
                    np.testing.assert_array_equal(native, actual[tid + '__native'])
                    np.testing.assert_array_equal(teacher[25:], actual[tid + '__teacher'][25:])
                    for mode in bank:
                        np.testing.assert_allclose(bank[mode][25:], ideal[tid + '__' + mode][25:], atol=1e-14, rtol=0)
                arrays[tid + '__native'] = native; arrays[tid + '__teacher'] = teacher; arrays[tid + '__pair'] = pair
                for mode in bank:
                    arrays[tid + '__' + mode] = bank[mode]
                    for kind, pred in bank_predictions[mode].items(): arrays[tid + '__' + mode + '__' + kind] = pred
                predictions[tid] = bank_predictions
                sources_used.append(dict(task_id=tid, dataset=task['dataset'], native_path=item['native'], native_sha256=pins[str(Path(item['native']).relative_to(ROOT))], teacher_head_path=str(teacher_root / item['head_path']), teacher_head_sha256=item['head_sha256']))
                controls['task_replays'].append(dict(task_id=tid, all_prior_query_predictions_exact=True, TN_native_top2_bound_all100=True, identical_sameP_restricted_predictions=True))
        np.savez_compressed(run / 'functions.npz', **arrays); write(run / 'inputs.json', sources_used); write(run / 'positive_controls.json', controls)
        write(run / 'functions_frozen_before_accuracy.json', dict(UTC=datetime.now(timezone.utc).isoformat(), functions_sha256=sha(run / 'functions.npz'), controls_sha256=sha(run / 'positive_controls.json'), parent_outcomes_previously_exposed=True))
        registration['formal_outcomes_opened'] = True; write(run / 'registration.json', registration)
        split = read(pilot / 'splits.json'); rows = []
        for task in tasks:
            tid = task['task_id']; pair = arrays[tid + '__pair']; base = arrays[tid + '__native'].argmax(1); bank = predictions[tid]
            ids = np.arange(25, 100) if task['episode_id'] in cfg['primary_episode_ids'] else np.array(split[tid]['E'])
            truth = (ids - 25) // 15; nn = base[ids]; inside = (pair[ids] == truth[:, None]).any(1)
            tt_rescue = (bank['TT']['fused'][ids] == truth) & (nn != truth)
            tn_miss = bank['TN']['fused'][ids] != truth
            row = dict(task_id=tid, dataset=task['dataset'], episode_id=task['episode_id'], scope='primary60_Q75' if len(ids) == 75 else 'context4_E35',
                       n=len(ids), native=counts(nn, truth, nn), truth_in_candidates=int(inside.sum()),
                       TT_rescues_inside_C=int((tt_rescue & inside).sum()), TT_rescues_outside_C=int((tt_rescue & ~inside).sum()),
                       TN_misses_TT_rescues_inside_C=int((tt_rescue & tn_miss & inside).sum()), TN_misses_TT_rescues_outside_C=int((tt_rescue & tn_miss & ~inside).sum()),
                       TN_rescues_when_TT_wrong=int(((bank['TN']['fused'][ids] == truth) & (bank['TT']['fused'][ids] != truth) & (nn != truth)).sum()),
                       states={mode:{kind:counts(pred[ids], truth, nn) for kind, pred in value.items()} for mode, value in bank.items()})
            rows.append(row)
        primary = [r for r in rows if r['scope'] == 'primary60_Q75']; assert len(primary) == 60
        context = [r for r in rows if r['scope'] == 'context4_E35']; assert len(context) == 4
        aggregate = {mode:{kind:{k:sum(r['states'][mode][kind][k] for r in primary) for k in ['correct', 'n', 'rescues', 'breaks']} for kind in ['standalone', 'fused', 'restricted']} for mode in ['TT', 'TN', 'NT', 'NN']}
        for mode in aggregate:
            for kind in aggregate[mode]:
                v = aggregate[mode][kind]; v['accuracy_percent'] = 100 * v['correct'] / v['n']
        assert aggregate['NN']['fused']['correct'] == 2953 and aggregate['TT']['fused']['correct'] == 3053
        assert aggregate['TT']['restricted']['correct'] == aggregate['TN']['restricted']['correct'] == 2979
        assert [sum(r['states'][mode]['fused']['correct'] for r in context) for mode in ['TT', 'TN', 'NT', 'NN']] == [95, 94, 89, 89]
        contrasts = {}
        def value(row, mode): return row['states'][mode]['fused']['correct']
        for name, formula in [('TN-NN', lambda r:value(r, 'TN')-value(r, 'NN')), ('TT-NN', lambda r:value(r, 'TT')-value(r, 'NN')), ('TN-TT', lambda r:value(r, 'TN')-value(r, 'TT')), ('(TT-NT)-(TN-NN)', lambda r:value(r, 'TT')-value(r, 'NT')-value(r, 'TN')+value(r, 'NN'))]:
            diff = np.array([[formula(r) / 75 for r in primary if r['dataset'] == d] for d in cfg['datasets']])
            contrasts[name] = bootstrap(diff)
        by_domain = {d:{mode:{kind:{k:sum(r['states'][mode][kind][k] for r in primary if r['dataset'] == d) for k in ['correct', 'n', 'rescues', 'breaks']} for kind in ['standalone', 'fused', 'restricted']} for mode in aggregate} for d in cfg['datasets']}
        scope_counts = {k:sum(r[k] for r in primary) for k in ['truth_in_candidates', 'TT_rescues_inside_C', 'TT_rescues_outside_C', 'TN_misses_TT_rescues_inside_C', 'TN_misses_TT_rescues_outside_C', 'TN_rescues_when_TT_wrong']}
        result = dict(status='completed_pending_independent_audit', run=str(run.relative_to(ROOT)), date=cfg['date'], config=cfg,
                      primary=aggregate, primary_fused_contrasts=contrasts, by_dataset=by_domain, scope_counts=scope_counts, episodes=rows,
                      resources=dict(CPU_seconds=time.monotonic()-start, peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, GPU_seconds=0, new_forwards=0, new_fits=0),
                      confirmation=False, trained_student_result=False, new_method_claim=False, goal_complete=False)
        assert result['resources']['peak_host_RSS_bytes'] <= cfg['budget']['host_memory_GiB'] * 2**30
        write(run / 'result.json', result); registration.update(status=result['status'], result_sha256=sha(run / 'result.json')); write(run / 'registration.json', registration)
        print(json.dumps({k:result[k] for k in ['run', 'primary', 'primary_fused_contrasts', 'scope_counts', 'resources']}), flush=True)
    except BaseException as exc:
        registration.update(status='technical_failure', failure=dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(), CPU_seconds=time.monotonic()-start)); write(run / 'registration.json', registration); raise


if __name__ == '__main__': main()
