"""Cached matched training controls for the same fixed response rule."""
from datetime import datetime, timezone
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from response_target_qualification import ROOT, npdata, read, response, score, sha, unit, write
from response_replay_correspondence import scalar_score

CONFIG = ROOT / 'experiments/configs/response_correspondence_training_controls.json'
SOURCES = ['scripts/response_correspondence_training_controls.py', 'scripts/response_replay_correspondence.py',
           'scripts/response_target_qualification.py', str(CONFIG.relative_to(ROOT)), 'docs/EXPERIMENT_RULES.md']


def main():
    start, cpu = time.monotonic(), time.process_time()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(signum, frame):
        raise TimeoutError('Registered CPU-stage wall budget exhausted;no automatic extension.')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_total_seconds'])
    run = None
    try:
        paths = {k: ROOT / cfg[k + '_run'] for k in ['correspondence', 'qualification', 'utility']}
        pins = {}
        for key, path in paths.items():
            m = read(path / 'metadata.json')
            assert m['status'] == 'completed_audited' and sha(path / 'summary.json') == m['summary_sha256']
            for name, value in m['source_hashes'].items():
                assert sha(path / 'source' / name) == value
            for f in ['metadata.json', 'registered_metadata.json', 'summary.json']:
                pins[str(path / f)] = sha(path / f)
        for f in ['features.npz', 'heads.npz']:
            pins[str(paths['qualification'] / f)] = sha(paths['qualification'] / f)
        for f in ['tasks.json', 'splits.json', 'evaluate_conditions.jsonl']:
            pins[str(paths['utility'] / f)] = sha(paths['utility'] / f)
        tasks = read(paths['utility'] / 'tasks.json')
        assert len(tasks) == 4 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
        assert all(t['episode_id'] == cfg['episode_id'] for t in tasks)
        rows = [json.loads(line) for line in (paths['utility'] / 'evaluate_conditions.jsonl').read_text().splitlines()]
        selected = [r for r in rows if r['condition'] in cfg['new_conditions'] and r['horizon'] in cfg['horizons']]
        assert len(selected) == 24
        for r in selected:
            p = paths['utility'] / r['output']
            assert sha(p) == r['output_sha256']
            pins[str(p)] = r['output_sha256']
        run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_response_correspondence_training_controls')
        run.mkdir()
        for name in SOURCES:
            dest = run / 'source' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, dest)
        for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                              ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
            (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
        pm = read(paths['qualification'] / 'metadata.json')
        m = dict(status='registered_before_matched_control_readouts', registered_UTC=datetime.now(timezone.utc).isoformat(),
                 config=cfg, input_hashes=pins, source_hashes={f: sha(ROOT / f) for f in SOURCES},
                 source_provenance=pm['source_provenance'], weights_sha256=pm['weights_sha256'],
                 git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                 python=sys.version, numpy=np.__version__, command=[sys.executable, *sys.argv],
                 environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
                 new_fits=0, new_model_forwards=0, exposure=cfg['analysis_scope'], goal_complete=False)
        write(run / 'registered_metadata.json', m)
        write(run / 'metadata.json', m)
        features, heads = [npdata(paths['qualification'] / f) for f in ['features.npz', 'heads.npz']]
        prior = {e['task_id']: e for e in read(paths['correspondence'] / 'summary.json')['episodes']}
        prior_native = {e['task_id']: e for e in read(paths['utility'] / 'summary.json')['episodes']}
        episodes, arrays = [], {}
        checked, maxerr, native100_reproduced = 0, 0., 0
        for task in tasks:
            tid = task['task_id']
            E = features[tid + '__E_rows']
            truth = (E - 25) // 15
            context = features[tid + '__native_context']
            h = {k: heads[tid + '__teacher_response__' + k] for k in ['mu', 'radius', 'w']}
            rec = dict(task_id=tid, dataset=task['dataset'], E_rows=E.tolist(), truth=truth.tolist(), conditions={})
            for condition in cfg['new_conditions']:
                for horizon in cfg['horizons']:
                    name = condition + '_' + str(horizon)
                    row = next(r for r in selected if r['task_id'] == tid and r['condition'] == condition and r['horizon'] == horizon)
                    z = npdata(paths['utility'] / row['output'])
                    r = response(z)
                    values = score(r[E], h)
                    cross = .5 * unit(context[:, None, :]) + .5 * unit(values[None])
                    predictions = cross.argmax(-1)
                    correct = predictions == truth[:, None]
                    mask = ~np.eye(35, dtype=bool)
                    diag = int(correct.diagonal().sum())
                    shifts = []
                    for shift in range(1, 35):
                        donor = (np.arange(35) + shift) % 35
                        shifts.append(dict(shift=shift, correct=int(correct[np.arange(35), donor].sum())))
                    off = int(correct[mask].sum())
                    assert sum(v['correct'] for v in shifts) == off
                    constants = {}
                    for key, x in [('zero_response', np.zeros(10)), ('own_S_mean_response', r[:25].mean(0)), ('teacher_S_mean_response', h['mu'])]:
                        const_scores = .5 * unit(context) + .5 * unit(score(x[None], h))
                        cpred = const_scores.argmax(1)
                        constants[key] = dict(correct=int((cpred == truth).sum()), predictions=cpred.tolist(), head_score=score(x[None], h)[0].tolist())
                        arrays[tid + '__' + name + '__' + key + '__scores'] = const_scores
                        for i in range(35):
                            ref = scalar_score(context[i], x, h)
                            maxerr = max(maxerr, float(abs(ref - const_scores[i]).max()))
                            np.testing.assert_allclose(ref, const_scores[i], atol=1e-11, rtol=1e-12)
                            assert int(ref.argmax()) == int(cpred[i])
                            checked += 1
                    assert constants['teacher_S_mean_response']['predictions'] == context.argmax(1).tolist()
                    for i in range(35):
                        for j in range(35):
                            ref = scalar_score(context[i], r[E[j]], h)
                            maxerr = max(maxerr, float(abs(ref - cross[i, j]).max()))
                            np.testing.assert_allclose(ref, cross[i, j], atol=1e-11, rtol=1e-12)
                            assert int(ref.argmax()) == int(predictions[i, j])
                            checked += 1
                    native_original = z['original'][E].argmax(1)
                    assert native_original.tolist() == prior_native[tid]['E_predictions'][name]
                    rec['conditions'][name] = dict(correct_correspondence_correct=diag,
                        correct_correspondence_accuracy_pp=diag * 100 / 35, reassignment_mean_accuracy_pp=off * 100 / (35 * 34),
                        diagonal_minus_reassignment_pp=diag * 100 / 35 - off * 100 / (35 * 34),
                        all_nonzero_shifts=shifts, constants=constants,
                        actual_original_predictions=native_original.tolist(), actual_original_correct=int((native_original == truth).sum()))
                    arrays[tid + '__' + name + '__cross_scores'] = cross
                    arrays[tid + '__' + name + '__cross_predictions'] = predictions
                    if condition == 'native' and horizon == 100:
                        old = prior[tid]['families']['native_response100']
                        assert old['correct_correspondence_correct'] == diag
                        assert old['reassignment_correct_events'] == off
                        assert old['constants']['own_S_mean_response']['predictions'] == constants['own_S_mean_response']['predictions']
                        native100_reproduced += 1
            for horizon in cfg['horizons']:
                old = prior[tid]['families']['real_student_response' + str(horizon)]
                rec['conditions']['response_real_' + str(horizon)] = {
                    k: old[k] for k in ['correct_correspondence_correct', 'correct_correspondence_accuracy_pp',
                                       'reassignment_mean_accuracy_pp', 'diagonal_minus_reassignment_pp', 'constants']}
                real_name = 'response_real_' + str(horizon)
                rec['conditions'][real_name]['actual_original_correct'] = prior_native[tid]['metrics'][real_name]['E_correct']
            rec['contrasts'] = {}
            for horizon in cfg['horizons']:
                real = rec['conditions']['response_real_' + str(horizon)]
                for control in cfg['new_conditions']:
                    ctrl = rec['conditions'][control + '_' + str(horizon)]
                    rec['contrasts']['real_minus_' + control + '_' + str(horizon)] = dict(
                        actual_correspondence_accuracy_pp=real['correct_correspondence_accuracy_pp'] - ctrl['correct_correspondence_accuracy_pp'],
                        correspondence_effect_pp=real['diagonal_minus_reassignment_pp'] - ctrl['diagonal_minus_reassignment_pp'])
            episodes.append(rec)
        assert checked == 24 * (35 * 35 + 35 * 3) and native100_reproduced == 4
        np.savez_compressed(run / 'all_pair_predictions.npz', **arrays)
        names = list(episodes[0]['conditions'])
        report = {name: {key: float(np.mean([e['conditions'][name][key] for e in episodes])) for key in
                  ['correct_correspondence_accuracy_pp', 'reassignment_mean_accuracy_pp', 'diagonal_minus_reassignment_pp', 'actual_original_correct']} for name in names}
        contrasts = {name: {key: float(np.mean([e['contrasts'][name][key] for e in episodes])) for key in
                     ['actual_correspondence_accuracy_pp', 'correspondence_effect_pp']} for name in episodes[0]['contrasts']}
        audit = dict(status='passed', native100_same_cohort_reproduced=native100_reproduced,
                     independently_reconstructed_scores=checked, max_score_error=maxerr,
                     original_predictions_match_parent=24, diagonal_and_shift_offdiag_counts_verified=True,
                     teacher_mean_identity_verified=True)
        write(run / 'audit.json', audit)
        for path, value in pins.items():
            assert sha(path) == value
        elapsed, peak = time.monotonic() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        assert elapsed < cfg['budget']['CPU_total_seconds'] and peak < cfg['budget']['host_memory_GiB'] * 2 ** 30
        result = dict(status='completed_audited_pending_interpretation', episodes=episodes, descriptive_macro=report,
                      descriptive_macro_contrasts=contrasts, audit=audit, scope=cfg['analysis_scope'],
                      resources=dict(CPU_stage_wall_seconds=elapsed, CPU_process_seconds=time.process_time() - cpu,
                                     peak_host_RSS_bytes=peak, GPU_seconds=0, new_fits=0, new_model_forwards=0),
                      new_method_claim=False, goal_complete=False)
        write(run / 'summary.json', result)
        m.update(status='completed_audited', summary_sha256=sha(run / 'summary.json'), audit_sha256=sha(run / 'audit.json'),
                 prediction_packet_sha256=sha(run / 'all_pair_predictions.npz'), resources=result['resources'])
        write(run / 'metadata.json', m)
        print(json.dumps(dict(run=str(run.relative_to(ROOT)), status=result['status'], macro=report, contrasts=contrasts,
                              resources=result['resources']), ensure_ascii=False), flush=True)
    except BaseException as exc:
        if run is not None:
            write(run / 'failure.json', dict(error=repr(exc), elapsed_seconds=time.monotonic() - start, automatic_restart=False))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
