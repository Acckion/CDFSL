"""Post-hoc counts from frozen predictions; no fitting, inference or selection."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import io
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

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'experiments/runs/20261025T102347_297957Z_source_identity_target_transfer_continuation'
CURATED = ROOT / 'experiments/results/source_identity_target_transfer_20261025.json'
DATASETS = ['CropDiseases', 'EuroSAT RGB', 'ISIC 2018 Task 3', 'ChestX']
METHODS = ['X', 'P', 'N']
FINALS = ['joint_ridge', 'joint_text']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    analysis = read(PARENT / 'analysis.json')
    assert read(PARENT / 'curation.json')['status'] == 'independently_curated'
    assert sha(PARENT / 'predictions.npz') == analysis['predictions_sha256']
    assert sha(CURATED) == '7af5376669c05ca853ab97016cf0e323765d6c2fd60bd943bde7faaf6edae5e3'
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_cached_prediction_transition_accounting')
    run.mkdir()
    shutil.copy2(__file__, run / 'source.py')
    inputs = [PARENT / x for x in ['predictions.npz', 'tasks.json', 'analysis.json', 'curation.json']]
    inputs.append(CURATED)
    write(run / 'registration.json', dict(
        UTC=datetime.now(timezone.utc).isoformat(), status='declared_before_new_count_tabulation',
        input_hashes={str(p): sha(p) for p in inputs}, script_sha256=sha(__file__),
        command=[sys.executable, *sys.argv], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        primary='All16correctness patterns for native/X frozen ridge and adapted ridge on the same query allocations.',
        symmetric_controls='Repeat all16patterns for P,N;repeat final joint-text endpoint as secondary. Report every dataset and every pattern.',
        membership='For native-wrong rescues and native-correct regressions,tabulate all8X/P/N membership patterns under both final readouts.',
        bit_order=['native_frozen_ridge', 'method_frozen_ridge', 'native_final', 'method_final'],
        independent_replay='Scalar query-level Counter and recovery of all curated marginal accuracies and paired correction/regression counts.',
        budget=dict(CPU_wall_seconds=60, CPU_threads=2, host_RSS_MiB=512, GPU_seconds=0),
        posthoc=True, old_tasks_development=True, prior_outcomes_exposed=True,
        no_new_model_outputs=True, no_new_training=True, no_new_inference=True,
        no_new_hypothesis_tests=True, no_CI_or_threshold_search=True, no_method_selection=True,
        independent_confirmation=False, causal_mechanism_identified=False, goal_complete=False))
    (run / 'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=ROOT))
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    print(str(run.relative_to(ROOT)), flush=True)


def account(run, recovery=False):
    start = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    reg = read(run / 'registration.json')
    assert reg['script_sha256'] == sha(run / 'source.py')
    if recovery:
        amendment = read(run / 'technical_recovery_registration.json')
        assert sha(__file__) == amendment['recovery_script_sha256']
        for name, digest in amendment['preserved_artifact_hashes'].items():
            assert sha(run / name) == digest
    else:
        assert sha(__file__) == reg['script_sha256']
    for p, digest in reg['input_hashes'].items():
        assert sha(p) == digest, p
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU accounting cap')))
    signal.setitimer(signal.ITIMER_REAL, reg['budget']['CPU_wall_seconds'])
    analysis = read(PARENT / 'analysis.json')
    tasks = read(PARENT / 'tasks.json')
    models, heads = analysis['models'], analysis['readouts']
    assert models == ['native', 'X', 'P', 'N']
    assert heads == ['initial_text', 'frozen_ridge', 'joint_text', 'joint_ridge']
    assert len(tasks) == 80
    with np.load(PARENT / 'predictions.npz') as z:
        predictions = z['predictions'][:, :, :, 25:].copy()
    assert predictions.shape == (80, 4, 4, 75)
    assert np.logical_and(predictions >= 0, predictions < 5).all()
    truth = np.repeat(np.arange(5), 15)
    correct = predictions == truth
    ds = np.array([t['dataset'] for t in tasks])
    selections = {'all': np.ones(80, dtype=bool), **{d: ds == d for d in DATASETS}}
    for d in DATASETS:
        assert int(selections[d].sum()) == 20
    # Validate the joins to the authoritative, independently curated outcomes.
    for j, m in enumerate(models):
        for k, h in enumerate(heads):
            for d, ix in selections.items():
                expected = analysis['metrics'][m][h]['mean_pct'] if d == 'all' else analysis['metrics'][m][h]['by_dataset'][d]
                assert abs(float(correct[ix, j, k].mean() * 100) - expected) < 1e-10
    for key, value in analysis['comparisons'].items():
        h, pair = key.split(':'); a, b = pair.split('-')
        ca, cb = correct[:, models.index(a), heads.index(h)], correct[:, models.index(b), heads.index(h)]
        assert int(np.sum(ca & ~cb)) == value['corrected']
        assert int(np.sum(~ca & cb)) == value['harmed']
    output = {}
    pattern_rows = []
    episode_rows = []
    for method in METHODS:
        for final in FINALS:
            fb = correct[:, 0, heads.index('frozen_ridge')]
            fm = correct[:, models.index(method), heads.index('frozen_ridge')]
            ab = correct[:, 0, heads.index(final)]
            am = correct[:, models.index(method), heads.index(final)]
            code = 8 * fb.astype(np.int64) + 4 * fm + 2 * ab + am
            episode = np.stack([np.bincount(row, minlength=16) for row in code])
            scalar = []
            for i in range(80):
                counts = Counter()
                for q in range(75):
                    y = q // 15
                    bits = [predictions[i, 0, 1, q] == y,
                            predictions[i, models.index(method), 1, q] == y,
                            predictions[i, 0, heads.index(final), q] == y,
                            predictions[i, models.index(method), heads.index(final), q] == y]
                    counts[''.join('1' if bit else '0' for bit in bits)] += 1
                scalar.append([counts[format(c, '04b')] for c in range(16)])
            np.testing.assert_array_equal(episode, scalar)
            assert np.all(episode.sum(1) == 75)
            tables = {d: episode[ix].sum(0).tolist() for d, ix in selections.items()}
            cohorts = {}
            for d, counts in tables.items():
                cohorts[d] = dict(initial_method_only=sum(counts[4:8]),
                    final_both_correct=counts[7], final_method_only=counts[5],
                    final_both_wrong=counts[4], final_native_only=counts[6])
            output[f'{method}:{final}'] = dict(pattern_counts=tables, initial_method_only=cohorts)
            for c in range(16):
                pattern_rows.append([method, final, format(c, '04b')] + [tables[d][c] for d in selections])
                for i, t in enumerate(tasks):
                    episode_rows.append([t['task_id'], t['dataset'], method, final, format(c, '04b'), int(episode[i, c])])
    membership = {}; member_rows = []
    for final in FINALS:
        b = correct[:, 0, heads.index(final)]
        for kind, population in [('corrected', ~b), ('harmed', b)]:
            events = [correct[:, models.index(m), heads.index(final)] for m in METHODS]
            if kind == 'harmed':
                events = [~a for a in events]
            code = sum(w * a.astype(np.int64) for w, a in zip([4, 2, 1], events))
            tables = {d: np.bincount(code[ix][population[ix]], minlength=8).tolist() for d, ix in selections.items()}
            for d, ix in selections.items():
                scalar = Counter()
                for i in np.flatnonzero(ix):
                    for q in range(75):
                        if bool(b[i, q]) != (kind == 'harmed'):
                            continue
                        bits = [bool(predictions[i, models.index(m), heads.index(final), q] == q // 15) for m in METHODS]
                        if kind == 'harmed': bits = [not bit for bit in bits]
                        scalar[''.join('1' if bit else '0' for bit in bits)] += 1
                assert tables[d] == [scalar[format(c, '03b')] for c in range(8)]
                assert sum(tables[d]) == int(population[ix].sum())
            membership[f'{final}:{kind}'] = tables
            for c in range(8):
                member_rows.append([final, kind, format(c, '03b')] + [tables[d][c] for d in selections])
    artifacts = {}
    for name, header, rows in [
        ('patterns.tsv', ['method', 'final_head', 'bits'] + list(selections), pattern_rows),
        ('membership.tsv', ['final_head', 'kind', 'XPN_bits'] + list(selections), member_rows),
        ('per_episode.tsv', ['task_id', 'dataset', 'method', 'final_head', 'bits', 'query_count'], episode_rows)]:
        if recovery:
            stream = io.StringIO(newline='')
            writer = csv.writer(stream, delimiter='\t'); writer.writerow(header); writer.writerows(rows)
            assert (run / name).read_bytes() == stream.getvalue().encode('utf-8')
        else:
            with (run / name).open('x', newline='') as f:
                writer = csv.writer(f, delimiter='\t'); writer.writerow(header); writer.writerows(rows)
        artifacts[name] = dict(rows=len(rows), sha256=sha(run / name))
    assert 'torch' not in sys.modules
    elapsed = time.monotonic() - start
    # Linux rusage can retain the pre-exec maximum; VmHWM belongs to this image.
    memory = Path('/proc/self/status').read_text().splitlines()
    peak = int(next(x for x in memory if x.startswith('VmHWM:')).split()[1]) / 1024
    inherited_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    assert elapsed <= 60 and peak <= 512
    result = dict(status='completed_scalar_replayed_existing_prediction_accounting',
        UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
        environment=dict(python=sys.version, numpy=np.__version__, CUDA_VISIBLE_DEVICES='', torch_imported=False),
        command=[sys.executable, *sys.argv], bit_order=reg['bit_order'],
        transitions=output, membership=membership, artifacts=artifacts,
        source_result_sha256=sha(CURATED), input_hashes=reg['input_hashes'],
        script_sha256=sha(__file__), CPU_wall_seconds=elapsed, peak_RSS_MiB=peak,
        rusage_maxrss_MiB=inherited_peak, technical_recovery=recovery,
        preserved_original_artifacts_bitexact=recovery,
        posthoc=True, old_tasks_development=True, independent_confirmation=False,
        causal_mechanism_identified=False, new_model_outputs=0, new_training=0,
        new_inference=0, GPU_seconds=0, new_method_claim=False, goal_complete=False)
    write(run / 'accounting.json', result)
    write(ROOT / 'experiments/results/source_target_prediction_accounting_20261026.json', result)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=result['status'], run=result['run'], primary_X=result['transitions']['X:joint_ridge'],
        final_text_membership={k: v for k, v in membership.items() if k.startswith('joint_text')},
        CPU_wall_seconds=elapsed), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'account', 'recover']); parser.add_argument('--run')
    args = parser.parse_args()
    if args.stage == 'prepare': prepare()
    else: account(ROOT / args.run, recovery=args.stage == 'recover')
