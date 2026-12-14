"""Paired source-context evaluation of fixed students; zero neural forwards."""
from datetime import datetime, timezone
import hashlib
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

from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/source_student_competition_transport.json'
RUN = None


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def create(path, value):
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def events(scores, mask, names):
    truth = np.repeat(np.arange(5), 5)
    good = {m: s.argmax(1) == truth for m, s in scores.items()}
    B, L, T = [good[m] for m in ['baseline', 'ce_labels', 'Qwen']]
    cells = {}
    for b in [0, 1]:
        for l in [0, 1]:
            for t in [0, 1]:
                selected = mask & (B == b) & (L == l) & (T == t)
                cells[f'B{b}_L{l}_T{t}'] = dict(n=int(selected.sum()),
                    correct={m: int((selected & g).sum()) for m, g in good.items()})
    pairs = {}
    for left, right in [('ce_kd_real', 'ce_kd_self'), ('ce_kd_real', 'ce_labels'),
                        ('ce_kd_real', 'ce_kd_shuffle'), ('ce_kd_self', 'ce_labels')]:
        a, b = good[left], good[right]
        pairs[left+'_minus_'+right] = dict(wins=int((mask & a & ~b).sum()),
            losses=int((mask & ~a & b).sum()))
    return dict(n=int(mask.sum()), correct={m: int((mask & good[m]).sum()) for m in names},
        rescues={m: int((mask & good[m] & ~B).sum()) for m in names},
        damage={m: int((mask & ~good[m] & B).sum()) for m in names}, cells=cells, pairs=pairs)


def pool(rows, names):
    counts = {m: sum(r['correct'][m] for r in rows) for m in names}
    total = sum(r['n'] for r in rows)
    cells = {key: dict(n=sum(r['cells'][key]['n'] for r in rows),
        correct={m: sum(r['cells'][key]['correct'][m] for r in rows) for m in names})
        for key in rows[0]['cells']}
    assert sum(cell['n'] for cell in cells.values()) == total
    for m in names:
        assert sum(cell['correct'][m] for cell in cells.values()) == counts[m]
    return dict(query_allocations=total, correct=counts,
        accuracy_percent={m: 100*v/total for m, v in counts.items()},
        rescues={m: sum(r['rescues'][m] for r in rows) for m in names},
        damage={m: sum(r['damage'][m] for r in rows) for m in names}, cells=cells,
        pairs={key: {k: sum(r['pairs'][key][k] for r in rows) for k in ['wins', 'losses']}
               for key in rows[0]['pairs']})


def main():
    global RUN
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic()
    cfg = read(CONFIG)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s registered CPU cap')))
    signal.alarm(cfg['budget']['CPU_total_seconds'])
    parent, ce, paired, qr = [ROOT/cfg[k] for k in ['parent_run', 'ce_run', 'paired_tasks_run', 'qwen_run']]
    for r in [parent, ce]:
        assert read(r/'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
        process = read(r/'process.json')
        assert not any(Path('/proc', str(process[k])).exists() for k in ['supervisor_pid', 'child_pid'])
    registration = read(parent/'registration.json')
    feature_files = dict(baseline=Path(registration['baseline_features']), Qwen=qr/'source_qwen_features.npz')
    for name in ['ce_labels', 'ce_kd_real', 'ce_kd_shuffle']:
        feature_files[name] = ce/f'source_{name}_features.npz'
        assert sha(feature_files[name]) == read(ce/f'source_{name}_record.json')['output_hashes'][feature_files[name].name]
    feature_files['ce_kd_self'] = parent/'source_ce_kd_self_features.npz'
    assert sha(feature_files['ce_kd_self']) == read(parent/'source_ce_kd_self_record.json')['output_hashes'][feature_files['ce_kd_self'].name]
    assert sha(feature_files['baseline']) == registration['input_hashes'][str(feature_files['baseline'])]
    assert sha(feature_files['Qwen']) == read(qr/'metadata.json')['feature_sha256']
    inputs = [*feature_files.values(), parent/'registration.json', parent/'completed_research_unit_receipt.json',
        parent/'source_scores.npz', parent/'analysis.json', ce/'completed_research_unit_receipt.json',
        paired/'tasks.json', paired/'cohorts.json', paired/'audit.json', qr/'audit.json', qr/'metadata.json',
        parent/'source_images.json', ROOT/cfg['evidence']]
    assert read(paired/'audit.json')['status'] == read(qr/'audit.json')['status'] == 'passed'
    tasks = read(paired/'tasks.json')
    old_tasks = {t['task_id']: t for t in read(parent/'source_tasks.json')}
    cohorts = read(paired/'cohorts.json')
    assert len(tasks) == 224
    for task in tasks:
        split = task['split']; width = 32 if split == 'train' else 16
        assert task['uniform'] == old_tasks[task['task_id']]['assignments']
        anchors = set(sum(cohorts[split]['anchors'], []))
        f = task['uniform']['focal_local']
        assert task['similar']['focal_local'] == f
        for mode in ['uniform', 'similar']:
            d = task[mode]
            assert d['rows'] == sum(d['support'], []) + sum(d['query'], [])
            assert len(set(d['rows'])) == 50 and not set(d['rows']) & anchors
            assert d['classes'][f] == task['focal_class']
            for c, ss, qq in zip(d['classes'], d['support'], d['query']):
                assert all(i//width == c for i in ss+qq)
        for role in ['support', 'query']:
            assert task['uniform'][role][f] == task['similar'][role][f]
            for c in set(task['uniform']['classes']) & set(task['similar']['classes']):
                a = task['uniform'][role][task['uniform']['classes'].index(c)]
                b = task['similar'][role][task['similar']['classes'].index(c)]
                assert a == b
    sources = [CONFIG, Path(__file__).resolve(), ROOT/'scripts/source_task_direction_kd.py',
        ROOT/'scripts/audit_source_task_direction_kd.py', ROOT/'docs/EXPERIMENT_RULES.md']
    RUN = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_student_competition_transport')
    RUN.mkdir(); (RUN/'source_code').mkdir()
    for p in sources:
        shutil.copy2(p, RUN/'source_code'/p.name)
    pins = {str(p): sha(p) for p in inputs}
    create(RUN/'registration.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg, source_hashes={str(p): sha(p) for p in sources}, input_hashes=pins,
        command=[sys.executable, *sys.argv], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        python=sys.version, numpy=np.__version__, source_validation_exposed=True,
        target_inputs_opened=False, new_neural_fits=0, new_visual_forwards=0,
        preparation_history='Initial preflight stopped before run creation: Qwen feature hash belongs to its own metadata, not the immediate parent input dictionary. Repaired provenance lookup; no scores or outcomes were produced. Initial command wall time 0.169s.'))
    (RUN/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary']))
    rng = np.random.default_rng(20261107)
    toy = rng.normal(size=(15, 9))
    np.testing.assert_allclose(task_numpy(toy, 2), primal(toy, 2), atol=1e-12, rtol=0)
    np.testing.assert_allclose(task_numpy(toy[:11], 2)[0], task_numpy(toy, 2)[0], atol=1e-12, rtol=0)
    create(RUN/'smoke.json', dict(status='passed', assignments_and_anchor_exclusions=True,
        identical_focal_and_shared_class_images=True, independent_primal_toy=True, query_batch_independence=True))
    features = {}
    for name, path in feature_files.items():
        with np.load(path) as z:
            suffix = '_X' if name == 'baseline' else '_V' if name == 'Qwen' else ''
            features[name] = {sp: z[sp+suffix].copy() for sp in ['train', 'validation']}
    names = cfg['banks']; bank = {}; solutions = 0; replays = 0; maxerr = 0.
    with np.load(parent/'source_scores.npz') as old:
        for task in tasks:
            for mode in ['uniform', 'similar']:
                for name in names:
                    feature = features[name][task['split']][task[mode]['rows']]
                    score = task_numpy(feature); independent = primal(feature); solutions += 1
                    np.testing.assert_allclose(score, independent, atol=1e-9, rtol=0)
                    np.testing.assert_array_equal(score.argmax(1), independent.argmax(1))
                    maxerr = max(maxerr, float(abs(score-independent).max()))
                    if mode == 'uniform':
                        np.testing.assert_array_equal(score, old[task['task_id']+'__'+name]); replays += 1
                    bank[task['task_id']+'__'+mode+'__'+name] = score
    assert solutions == 2688 and replays == 1344
    np.savez_compressed(RUN/'scores.npz', **bank)
    create(RUN/'scores_frozen_before_correctness_join.json', dict(score_arrays=len(bank),
        sha256=sha(RUN/'scores.npz'), target_inputs_opened=False))
    rows = []; old_rows = {r['task_id']: r for r in read(parent/'analysis.json')['rows']}
    for task in tasks:
        for mode in ['uniform', 'similar']:
            scores = {m: bank[task['task_id']+'__'+mode+'__'+m] for m in names}
            mask = np.zeros(25, dtype=bool); f = task[mode]['focal_local']; mask[5*f:5*f+5] = True
            full = events(scores, np.ones(25, dtype=bool), names)
            focal = events(scores, mask, names)
            if mode == 'uniform':
                for m in names:
                    assert full['correct'][m] == old_rows[task['task_id']]['counts'][m]
            rows.append(dict(task_id=task['task_id'], split=task['split'], mode=mode,
                focal_class=task['focal_class'], full=full, focal=focal))
    summary = {}; rng = np.random.default_rng(20261107)
    for split, nclass, repeats in [('train', 64, 2), ('validation', 16, 6)]:
        rr = [r for r in rows if r['split'] == split]
        pooled = {mode: {scope: pool([r[scope] for r in rr if r['mode'] == mode], names)
                  for scope in ['full', 'focal']} for mode in ['uniform', 'similar']}
        blocks = np.empty((nclass, 2, len(names)))
        for c in range(nclass):
            for i, mode in enumerate(['uniform', 'similar']):
                mm = [r for r in rr if r['focal_class'] == c and r['mode'] == mode]
                assert len(mm) == repeats
                blocks[c, i] = [np.mean([r['focal']['correct'][m]/5 for r in mm]) for m in names]
        draws = rng.integers(nclass, size=(4000, nclass))
        samples = 100*blocks[draws].mean(1)
        real, own = [names.index(m) for m in ['ce_kd_real', 'ce_kd_self']]
        gap = blocks[:, :, real]-blocks[:, :, own]
        metrics = {'similar_focal_real_minus_self': gap[:, 1],
                   'focal_real_minus_self_similar_minus_uniform': gap[:, 1]-gap[:, 0]}
        primary = {}
        for key, values in metrics.items():
            direct = 100*values[draws].mean(1)
            scalar = np.array([100*sum(values[k] for k in draw)/nclass for draw in draws])
            np.testing.assert_allclose(direct, scalar, atol=1e-12, rtol=0)
            primary[key] = dict(mean_pp=float(100*values.mean()),
                descriptive_97_5CI_pp=np.quantile(direct, [.0125, .9875]).tolist())
        for i, mode in enumerate(['uniform', 'similar']):
            pooled[mode]['focal']['descriptive_accuracy95CI_percent'] = {
                m: np.quantile(samples[:, i, j], [.025, .975]).tolist() for j, m in enumerate(names)}
        summary[split] = dict(modes=pooled, primary=primary, focal_classes=nclass)
    for path, expected in pins.items():
        assert sha(Path(path)) == expected, path
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert peak < cfg['budget']['host_RSS_GiB']*1024**3
    result = dict(status='completed_fixed_student_paired_source_context_diagnostic',
        UTC=datetime.now(timezone.utc).isoformat(), run=str(RUN.relative_to(ROOT)),
        summary=summary, rows=rows, independent_primal_solutions=solutions,
        max_primal_dual_error=maxerr, legacy_score_and_count_replays=replays,
        both_primary_intervals_scalar_replayed=True, CPU_seconds=time.monotonic()-start,
        peak_host_RSS_bytes=peak, GPU_seconds=0, new_visual_forwards=0, new_neural_fits=0,
        source_validation_exposed=True, target_inputs_opened=False,
        new_method_claim=False, major_progress_claim=False, goal_complete=False)
    create(RUN/'analysis.json', result)
    create(ROOT/'experiments/results/source_student_competition_transport_20261024.json',
        {k: v for k, v in result.items() if k != 'rows'})
    print(json.dumps(dict(run=result['run'], status=result['status'],
        validation_primary=summary['validation']['primary'],
        validation_focal={mode: summary['validation']['modes'][mode]['focal'] for mode in ['uniform', 'similar']},
        CPU_seconds=result['CPU_seconds']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        if RUN is not None:
            create(RUN/'technical_failure.json', dict(type=type(error).__name__, message=str(error)))
        raise
