"""Independent scalar source/probability/count audit of target-function scope."""
from pathlib import Path
from datetime import datetime, timezone
import json
import math
import os
import shutil
import signal
import sys
import time
import numpy as np
from teacher_head_transport import ROOT, read, write, sha


def prob(z):
    zz = [float(v) for v in z]; maximum = max(zz)
    e = [math.exp(v - maximum) for v in zz]; total = sum(e)
    return [v / total for v in e]


def normlog(p):
    z = [math.log(float(v)) for v in p]; mu = sum(z) / 5
    centered = [v - mu for v in z]; norm = math.sqrt(sum(v * v for v in centered))
    return [v / norm for v in centered], norm


def winner(z): return max(range(5), key=lambda c:z[c])


def count(pred, y, native):
    return dict(correct=sum(p == t for p, t in zip(pred, y)), n=len(y),
                rescues=sum(p == t and n != t for p, t, n in zip(pred, y, native)),
                breaks=sum(p != t and n == t for p, t, n in zip(pred, y, native)))


def quantile(v, f):
    v = sorted(v); k = (len(v) - 1) * f; a = math.floor(k); b = math.ceil(k)
    return v[a] + (v[b] - v[a]) * (k - a)


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic(); reg = read(run / 'registration.json'); cfg = reg['config']
    assert reg['status'] == 'completed_pending_independent_audit'
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU independent target-scope audit budget')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_seconds'])
    assert sha(run / 'result.json') == reg['result_sha256']
    for f, expected in reg['source_sha256'].items(): assert sha(ROOT / f) == sha(run / 'source' / f) == expected
    for f, expected in reg['input_sha256'].items(): assert sha(ROOT / f) == expected
    freeze = read(run / 'functions_frozen_before_accuracy.json'); assert sha(run / 'functions.npz') == freeze['functions_sha256']
    src = Path(__file__).resolve(); dst = run / 'source' / src.relative_to(ROOT); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
    audit_registration = dict(UTC=datetime.now(timezone.utc).isoformat(), source_sha256=sha(src),
                              fixed_scope='Independently recompute all source probabilities,four target functions,all three fixed readouts,counts and paired bootstrap intervals. For every primary TT/TNfusedchange with both winners in C,verify same teacher conditional log-odds and the global-norm margin identity. Partition all missedTTrescues inside/outsideC;no alternative prediction rule.',
                              parent_outcomes_already_opened=True, GPU_seconds=0, new_fits=0, new_forwards=0, command=[sys.executable, *sys.argv])
    write(run / 'audit_registration.json', audit_registration)
    result = read(run / 'result.json'); inputs = {x['task_id']:x for x in read(run / 'inputs.json')}; tasks = read(run / 'tasks.json')
    expected_rows = {x['task_id']:x for x in result['episodes']}
    arrays = dict(np.load(run / 'functions.npz', allow_pickle=False)); scalar_rows = events = checks = 0
    error_max = margin_error_max = 0.; episodes = []; missed_inside = []; changes = []
    for task in tasks:
        tid = task['task_id']; item = inputs[tid]; expected = expected_rows[tid]
        with np.load(item['native_path'], allow_pickle=False) as z: raw_native = z['native_logits']
        with np.load(item['teacher_head_path'], allow_pickle=False) as z: raw_teacher = 4 * z['z']
        pred = {mode:{kind:[] for kind in ['standalone', 'fused', 'restricted']} for mode in ['TT', 'TN', 'NT', 'NN']}
        norms = {mode:[] for mode in ['TT', 'TN', 'NT', 'NN']}; margins = {mode:[] for mode in ['TT', 'TN', 'NT', 'NN']}; native_pred = []
        for i in range(100):
            native = prob(raw_native[i]); fold = [prob(raw_teacher[j, i]) for j in range(5)]
            teacher = [sum(f[c] for f in fold) / 5 for c in range(5)]
            assert max(abs(float(a) - b) for a, b in zip(arrays[tid + '__native'][i], native)) < 2e-15
            assert max(abs(float(a) - b) for a, b in zip(arrays[tid + '__teacher'][i], teacher)) < 2e-15
            pair = sorted(range(5), key=lambda c:(-native[c], c))[:2]
            assert pair == arrays[tid + '__pair'][i].tolist(); native_pred.append(winner(native))
            gn, native_norm = normlog(native)
            for mode in pred:
                P = teacher if mode[0] == 'T' else native; R = teacher if mode[1] == 'T' else native
                total = sum(R); mass = sum(R[c] for c in pair) / total; pc = sum(P[c] for c in pair)
                value = [mass * P[c] / pc if c in pair else R[c] / total for c in range(5)]
                actual = arrays[tid + '__' + mode][i]
                error = max(abs(float(a) - b) for a, b in zip(actual, value)); error_max = max(error_max, error); assert error < 2e-15
                gp, pnorm = normlog(actual); ff = [a + b for a, b in zip(gn, gp)]
                raw_margin = math.log(float(actual[pair[1]])) - math.log(float(actual[pair[0]]))
                native_margin = math.log(native[pair[1]]) - math.log(native[pair[0]])
                fm = native_margin / native_norm + raw_margin / pnorm
                error = abs(fm - (ff[pair[1]] - ff[pair[0]])); margin_error_max = max(margin_error_max, error); assert error < 2e-14
                pred[mode]['standalone'].append(winner(actual)); pred[mode]['fused'].append(winner(ff)); pred[mode]['restricted'].append(pair[int(raw_margin > 1e-12)])
                norms[mode].append(pnorm); margins[mode].append((raw_margin, fm)); scalar_rows += 1
                for kind in pred[mode]: assert pred[mode][kind][-1] == int(arrays[tid + '__' + mode + '__' + kind][i])
            assert pred['TN']['standalone'][-1] in pair and pred['TN']['fused'][-1] in pair
            assert abs(margins['TT'][-1][0] - margins['TN'][-1][0]) < 2e-14
        ids = list(range(25, 100)) if expected['scope'] == 'primary60_Q75' else read(ROOT / cfg['pilot'] / 'splits.json')[tid]['E']
        labels = [c for c, members in enumerate(task['assignments']['support']) for _ in members]
        labels += [c for c, members in enumerate(task['assignments']['query']) for _ in members]
        truth = [labels[i] for i in ids]; native = [native_pred[i] for i in ids]
        row = {k:expected[k] for k in ['task_id', 'dataset', 'episode_id', 'scope', 'n']}; row['native'] = count(native, truth, native)
        row['states'] = {mode:{kind:count([pred[mode][kind][i] for i in ids], truth, native) for kind in pred[mode]} for mode in pred}
        for mode in pred:
            for kind in pred[mode]: assert row['states'][mode][kind] == expected['states'][mode][kind]; events += len(ids); checks += 1
        counters = {k:0 for k in ['truth_in_candidates', 'TT_rescues_inside_C', 'TT_rescues_outside_C', 'TN_misses_TT_rescues_inside_C', 'TN_misses_TT_rescues_outside_C', 'TN_rescues_when_TT_wrong']}
        both_candidate_flips = 0; both_candidate_net = 0; ties = 0
        for i in ids:
            pair = arrays[tid + '__pair'][i].tolist(); y = labels[i]; n = native_pred[i]; t = pred['TT']['fused'][i]; p = pred['TN']['fused'][i]
            inside = y in pair; rescue = t == y and n != y; miss = p != y
            counters['truth_in_candidates'] += int(inside)
            counters['TT_rescues_inside_C'] += int(rescue and inside); counters['TT_rescues_outside_C'] += int(rescue and not inside)
            counters['TN_misses_TT_rescues_inside_C'] += int(rescue and miss and inside); counters['TN_misses_TT_rescues_outside_C'] += int(rescue and miss and not inside)
            counters['TN_rescues_when_TT_wrong'] += int(p == y and t != y and n != y)
            if t != p and t in pair and p in pair:
                both_candidate_flips += 1; both_candidate_net += int(p == y) - int(t == y)
                a = margins['TT'][i][1]; b = margins['TN'][i][1]
                if min(abs(a), abs(b)) < 1e-12: ties += 1
                else: assert a * b < 0
            if expected['scope'] == 'primary60_Q75' and rescue and miss and inside:
                assert t == pair[1] and p == pair[0]
                assert margins['TT'][i][0] > 0 and norms['TN'][i] > norms['TT'][i]
                assert margins['TT'][i][1] > 0 and margins['TN'][i][1] <= 0
                missed_inside.append(dict(task_id=tid, dataset=task['dataset'], query_row=i, pair=pair, truth=y,
                                          same_teacher_log_odds_error=abs(margins['TT'][i][0] - margins['TN'][i][0]),
                                          TT_global_logit_norm=norms['TT'][i], TN_global_logit_norm=norms['TN'][i],
                                          TT_fused_pair_margin=margins['TT'][i][1], TN_fused_pair_margin=margins['TN'][i][1]))
        for k, v in counters.items(): assert v == expected[k]; row[k] = v; checks += 1
        assert row['native'] == expected['native']; episodes.append(row)
        changes.append(dict(task_id=tid, dataset=task['dataset'], scope=expected['scope'], TT_TN_fused_changes_both_winners_in_C=both_candidate_flips,
                            TN_minus_TT_correct_change_on_these_flips=both_candidate_net, near_tie_flips=ties))
    primary = [r for r in episodes if r['scope'] == 'primary60_Q75']
    assert scalar_rows == 25600 and events == 55680 and len(missed_inside) == result['scope_counts']['TN_misses_TT_rescues_inside_C']
    for mode in pred:
        for kind in pred[mode]:
            for key in ['correct', 'n', 'rescues', 'breaks']:
                assert sum(r['states'][mode][kind][key] for r in primary) == result['primary'][mode][kind][key]; checks += 1
    for name, target in result['primary_fused_contrasts'].items():
        def v(r, mode):return r['states'][mode]['fused']['correct']
        def effect(r):
            if name == '(TT-NT)-(TN-NN)':return v(r, 'TT') - v(r, 'NT') - v(r, 'TN') + v(r, 'NN')
            a, b = name.split('-'); return v(r, a) - v(r, b)
        diff = [[effect(r)/75 for r in primary if r['dataset'] == d] for d in cfg['datasets']]
        assert abs(sum(sum(x) for x in diff)/60*100 - target['mean_pp']) < 1e-12
        rng = np.random.default_rng(20261022); draws = rng.integers(0, 15, (8000, 4, 15)).tolist()
        samples = [sum(sum(diff[d][e] for e in draw[d])/15 for d in range(4))/4*100 for draw in draws]
        for field, tails in [('development_CI98_75_pp', [.00625, .99375]), ('descriptive_CI95_pp', [.025, .975])]:
            got = [quantile(samples, f) for f in tails]; assert max(abs(a-b) for a, b in zip(got, target[field])) < 1e-12; checks += 1
    answer = dict(status='passed', CPU_seconds=time.monotonic()-start, GPU_seconds=0, scalar_probability_rows=scalar_rows,
                  classification_events=events, independent_count_or_bootstrap_checks=checks, source_input_hashes_verified=len(reg['input_sha256']),
                  probability_max_error=error_max, fused_pair_margin_identity_max_error=margin_error_max,
                  primary_missing_TT_rescues_inside_C_norm_mechanism=missed_inside, all_TT_TN_both_candidate_flips=changes,
                  structural_candidate_bound_all6400rows=True, all4ep04_context_outputs_and_old64task_query_decisions_replayed=True,
                  no_new_prediction_rule=True, source_sha256=sha(src), audit_registration_sha256=sha(run/'audit_registration.json'))
    write(run / 'independent_audit.json', answer)
    result['status'] = 'completed_audited_pending_interpretation'; result['independent_audit_sha256'] = sha(run / 'independent_audit.json'); write(run / 'result.json', result)
    reg.update(status='completed_audited', result_sha256=sha(run / 'result.json'), independent_audit_sha256=sha(run / 'independent_audit.json')); write(run / 'registration.json', reg)
    print(json.dumps({k:v for k,v in answer.items() if k not in ['primary_missing_TT_rescues_inside_C_norm_mechanism', 'all_TT_TN_both_candidate_flips']}), flush=True)


if __name__ == '__main__': main(Path(sys.argv[1]).resolve())
