"""Independent scalar verification of frozen functional output decompositions."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import shutil
import sys
import time
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, x): p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
def winner(x): return max(range(5), key=lambda c: x[c])


def normalized_log(p):
    z = [math.log(float(v)) for v in p]; mean = sum(z) / 5
    centered = [v - mean for v in z]; norm = math.sqrt(sum(v * v for v in centered))
    return [v / norm for v in centered], norm


def count(pred, truth, native):
    return dict(correct=sum(p == y for p, y in zip(pred, truth)), n=len(truth),
                rescues=sum(p == y and n != y for p, y, n in zip(pred, truth, native)),
                breaks=sum(p != y and n == y for p, y, n in zip(pred, truth, native)))


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic(); out = run / 'functional_readout_accounting'
    registration = read(out / 'registration.json'); result = read(out / 'result.json')
    assert sha(out / 'functions.npz') == result['functions_sha256'] == read(out / 'functions_frozen_before_derived_accuracy.json')['sha256']
    audit_registration = dict(UTC=datetime.now(timezone.utc).isoformat(), source_sha256=sha(Path(__file__)),
                              parent_and_derived_classification_outcomes_already_opened=True,
                              scope='Scalar reconstruction of all fixed hybrid probabilities and classification events;verify exact pair-margin identity for fixed-pair/source and changed-rest. Count all prediction flips with both winners inside native candidates versus other flips. No alternative normalization,prediction rule or method selection.',
                              CPU_cap_seconds=30, GPU_seconds=0, new_fits=0, new_forwards=0,
                              functions_sha256=sha(out / 'functions.npz'), result_sha256=sha(out / 'result.json'))
    write(out / 'audit_registration.json', audit_registration); shutil.copy2(Path(__file__), out / 'audit_source.py')
    scores = dict(np.load(run / 'scores.npz', allow_pickle=False)); functions = dict(np.load(out / 'functions.npz', allow_pickle=False))
    tasks = read(run / 'tasks.json'); splits = read(run / 'splits.json')
    expected = {(x['task_id'], x['split'], x['contrast']):x for x in result['episodes']}
    probability_rows = events = controls = 0; max_probability_error = max_margin_error = 0.; rows = []
    for task in tasks:
        tid = task['task_id']; native = scores[tid + '__native']; teacher = scores[tid + '__teacher']
        pairs = [sorted(range(5), key=lambda c: (-float(p[c]), c))[:2] for p in native]
        assert pairs == functions[tid + '__pair'].tolist()
        support = [c for c, images in enumerate(task['assignments']['support']) for _ in images]
        query = [c for c, images in enumerate(task['assignments']['query']) for _ in images]
        labels = support + query
        for old, new in registration['contrasts']:
            bank = {'old':scores[tid + '__' + old], 'new':scores[tid + '__' + new]}
            predictions = {}
            for p in ['old', 'new']:
                for r in ['old', 'new']:
                    values = functions['__'.join([tid, old + '_to_' + new, p, r])]
                    pred = []; fused = []; restricted = []; margins = []; norms = []
                    for i, pair in enumerate(pairs):
                        pm = sum(float(bank[p][i, c]) for c in pair); rm = sum(float(bank[r][i, c]) for c in pair)
                        scalar = [rm * float(bank[p][i, c]) / pm if c in pair else float(bank[r][i, c]) for c in range(5)]
                        error = max(abs(float(a) - b) for a, b in zip(values[i], scalar)); max_probability_error = max(max_probability_error, error); assert error < 2e-15
                        pred.append(winner(values[i])); sn, norm = normalized_log(values[i]); nn, n_norm = normalized_log(native[i]); norms.append(norm)
                        combined = [a + b for a, b in zip(sn, nn)]; fused.append(winner(combined))
                        student_margin = math.log(float(values[i, pair[1]])) - math.log(float(values[i, pair[0]]))
                        native_margin = math.log(float(native[i, pair[1]])) - math.log(float(native[i, pair[0]]))
                        identity = native_margin / n_norm + student_margin / norm
                        error = abs(identity - (combined[pair[1]] - combined[pair[0]])); max_margin_error = max(max_margin_error, error); assert error < 2e-14
                        margins.append(identity); restricted.append(pair[int(student_margin > 1e-12)]); probability_rows += 1
                    predictions[p, r] = dict(single=pred, fused=fused, restricted=restricted, margins=margins, norms=norms)
            for split in ['U40', 'E']:
                ids = splits[tid][split]; truth = [labels[i] for i in ids]; nn = [winner(native[i]) for i in ids]
                ty = [pair[int(math.log(float(teacher[i, pair[1]])) - math.log(float(teacher[i, pair[0]])) > 1e-12)] for i, pair in zip(ids, [pairs[i] for i in ids])]
                reference = expected[tid, split, old + '_to_' + new]
                for p in ['old', 'new']:
                    for r in ['old', 'new']:
                        state = predictions[p, r]; target = reference['states'][p + '_pair__' + r + '_rest']
                        for kind, field in [('standalone', 'single'), ('fused', 'fused'), ('restricted', 'restricted')]:
                            assert count([state[field][i] for i in ids], truth, nn) == target[kind]; events += len(ids); controls += 1
                        helpful = harmful = 0
                        for i, y, n, t in zip(ids, truth, nn, ty):
                            helpful += int(t == y and n != y and state['restricted'][i] == t)
                            harmful += int(t != y and n == y and state['restricted'][i] == t)
                        assert helpful == target['helpful_retained'] and harmful == target['harmful_retained']; controls += 2
                    a = predictions[p, 'old']; b = predictions[p, 'new']
                    pair_flips = other_flips = near_tie_flips = pair_net = other_net = near_net = 0
                    for i in ids:
                        assert a['restricted'][i] == b['restricted'][i]
                        old_pred = a['fused'][i]; new_pred = b['fused'][i]
                        if old_pred == new_pred: continue
                        delta = int(new_pred == labels[i]) - int(old_pred == labels[i])
                        if old_pred in pairs[i] and new_pred in pairs[i]:
                            if min(abs(a['margins'][i]), abs(b['margins'][i])) <= 1e-12:
                                near_tie_flips += 1; near_net += delta
                            else:
                                assert a['margins'][i] * b['margins'][i] < 0
                                # Pair log odds remain fixed. Only the full-five-class norm changes this fused candidate margin.
                                pair_flips += 1; pair_net += delta
                        else:
                            other_flips += 1; other_net += delta
                    total = sum(int(b['fused'][i] == labels[i]) - int(a['fused'][i] == labels[i]) for i in ids)
                    assert pair_net + other_net + near_net == total
                    rows.append(dict(task_id=tid, dataset=task['dataset'], split=split, contrast=old + '_to_' + new, fixed_pair_source=p,
                                     fused_candidate_flips_from_global_norm=pair_flips, candidate_flip_net_correct_change=pair_net,
                                     fused_flips_involving_outside_candidate=other_flips, outside_flip_net_correct_change=other_net,
                                     near_tie_flips=near_tie_flips, near_tie_net_correct_change=near_net, total_net_correct_change=total))
            assert time.monotonic() - start < 30
    assert probability_rows == 3200 and events == 7200
    answer = dict(status='passed', CPU_seconds=time.monotonic() - start, GPU_seconds=0, probability_rows_recomputed=probability_rows,
                  classification_events_recounted=events, classification_count_controls=controls,
                  max_probability_error=max_probability_error, max_pair_fused_margin_identity_error=max_margin_error,
                  fixed_pair_rest_change_accounting=rows, source_sha256=sha(Path(__file__)), audit_registration_sha256=sha(out / 'audit_registration.json'),
                  limitation='Descriptive output-function intervention on previously inspected development tasks;global normalization identity is exact,but these swaps do not identify learned semantic causes or define a new single-network method.')
    write(out / 'audit.json', answer)
    print(json.dumps({k:v for k,v in answer.items() if k != 'fixed_pair_rest_change_accounting'}), flush=True)


if __name__ == '__main__': main(Path(sys.argv[1]).resolve())
