"""Cache-only exploratory accounting; no classifier fit or image forward."""
import argparse
import csv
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

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/source_context_cost_accounting.json'
R = 'raw_ce_kd_real'; O = 'raw_ce_kd_shuffle'
Q = 'raw_ce_kd_Qwen27'; S = Q + '_shuffle'; C = 'raw_ce_kd_CLIP27'
PAIRS = [(Q, R), (Q, S), (Q, C), (R, O), (S, O)]
GROUPS = ['both_wrong', 'old_wrong_rich_correct', 'old_correct_rich_wrong', 'both_correct']


def read(p): return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def save(p, d):
    with p.open('x') as f:
        json.dump(d, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')


def start_timer(seconds):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('registered CPU cap')))
    signal.setitimer(signal.ITIMER_REAL, seconds)


def logprob(z):
    top = z.max(-1, keepdims=True)
    return z - top - np.log(np.exp(z - top).sum(-1, keepdims=True))


def teacher_logits(raw):
    center = raw - raw.mean(-1, keepdims=True)
    norm = np.linalg.norm(center, axis=-1, keepdims=True)
    assert np.all(norm > 1e-12)
    return 4 * center / norm


def fidelity(t, s, y):
    lq, lp = logprob(t), logprob(8 * s)
    q = np.exp(lq); mask = np.arange(5)[None, :] != y[:, None]
    lt, ls = logprob(t[mask].reshape(-1, 4)), logprob((8 * s)[mask].reshape(-1, 4))
    return np.column_stack([(q * (lq - lp)).sum(1), (np.exp(lt) * (lt - ls)).sum(1)])


def load(cfg):
    nr, old, ev, ref = [ROOT / cfg[k] for k in ['new_run', 'old_run', 'evaluation_run', 'reference_run']]
    tasks = [t for t in read(ev / 'tasks.json') if t['mode'] == 'uniform']; assert len(tasks) == 192
    names = cfg['students']; banks = {n: [] for n in names}; teacher5 = []; y = []; ids = []
    with np.load(nr / 'scores.npz') as current, np.load(old / 'scores.npz') as previous, np.load(ev / 'scores.npz') as original:
        for t in tasks:
            f = t['focal_local']; sl = slice(224 * f, 224 * (f + 1)); prefix = t['task_id'] + '__uniform__'
            for n in names:
                z = current if n in [Q, S, C] else previous if n.startswith('raw_') else original
                banks[n].append(z[prefix + n][sl])
            teacher5.append(original[prefix + 'Qwen'][sl]); y.extend([f] * 224); ids.extend(t['query'][f])
    vs = np.array([np.concatenate(banks[n]) for n in names]); y = np.array(y); ids = np.array(ids)
    with np.load(ref / 'scores.npz') as z: vt = z['validation'][1].copy()
    np.testing.assert_allclose(vt[0], np.concatenate(teacher5), atol=1e-9, rtol=0)
    assert len(y) == 43008 and len(set(ids.tolist())) == 3584
    with np.load(nr / 'seen_comparison_scores.npz') as z: ss = np.array([z[n].reshape(-1, 5) for n in names])
    with np.load(nr / 'source_schedule.npz') as z:
        direction = z['teacher_directions'].copy(); source_ids = z['indices'][:, 25:].reshape(-1).copy()
    with np.load(nr / 'teacher_context_targets.npz') as z:
        st = np.array([direction, z['Qwen27'], z['CLIP27']], dtype=np.float64).reshape(3, -1, 5) * 4
    return dict(names=names, validation_scores=vs, validation_logits=teacher_logits(vt),
        validation_y=y, validation_ids=ids, validation_refs=['Qwen5', 'Qwen28_fixed_sum', 'Qwen28_fixed_mean'],
        source_scores=ss, source_logits=st, source_y=np.tile(np.arange(5).repeat(5), 512),
        source_ids=source_ids, source_refs=['Qwen5', 'Qwen27', 'CLIP27'])


def group_stats(good, teacher_pred, mask, y, ids, names):
    count = int(mask.sum()); index = {n: i for i, n in enumerate(names)}
    transitions = {}
    for a, b in PAIRS:
        aa, bb = good[index[a]], good[index[b]]
        transitions[a + '__minus__' + b] = dict(wins=int((mask & aa & ~bb).sum()),
            losses=int((mask & ~aa & bb).sum()), net=int(((aa.astype(int) - bb.astype(int)) * mask).sum()))
    return dict(n=count, unique_images=len(set(ids[mask].tolist())),
        correct={n: int((g & mask).sum()) for n, g in zip(names, good)}, transitions=transitions)


def main():
    cfg = read(CONFIG); begin = time.monotonic(); start_timer(cfg['budget']['CPU_main_seconds'])
    nr, old, ev, ref = [ROOT / cfg[k] for k in ['new_run', 'old_run', 'evaluation_run', 'reference_run']]
    for r in [nr, old, ref]: assert read(r / 'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    files = [CONFIG, Path(__file__).resolve(), ROOT / cfg['literature'], ROOT / 'docs/EXPERIMENT_RULES.md',
        nr / 'completed_research_unit_receipt.json', nr / 'analysis.json', nr / 'curation.json', nr / 'scores.npz',
        nr / 'seen_comparison_scores.npz', nr / 'source_schedule.npz', nr / 'teacher_context_targets.npz',
        old / 'scores.npz', old / 'analysis.json', old / 'completed_research_unit_receipt.json',
        ev / 'scores.npz', ev / 'tasks.json', ev / 'candidate_images.json',
        ref / 'scores.npz', ref / 'result.json', ref / 'completed_research_unit_receipt.json']
    if cfg.get('technical_recovery_record'): files.append(ROOT / cfg['technical_recovery_record'])
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_context_cost_accounting')
    run.mkdir()
    for p in [CONFIG, Path(__file__).resolve(), ROOT / cfg['literature']]: shutil.copy2(p, run / p.name)
    save(run / 'registration.json', dict(UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
        status='registered_before_new_posthoc_accounting', input_and_code_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
        environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        inherited_environment=str(nr / 'environment.json'), already_exposed_development=True, GPU_seconds=0))
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    print(json.dumps(dict(stage='registered', run=str(run.relative_to(ROOT)))), flush=True)
    rng = np.random.default_rng(20261118); a, b = rng.normal(size=(2, 19, 5)); sy = rng.integers(0, 5, 19)
    np.testing.assert_allclose(fidelity(a, b, sy), fidelity(a + 3.1, b - 2.4, sy), atol=1e-12, rtol=0)
    save(run / 'mathematical_smoke.json', dict(status='passed', independent_logit_shift_invariance=True, new_fits=0))
    data = load(cfg); names = data['names']; fnames = [n for n in names if n != 'ce_labels']; fi = [names.index(n) for n in fnames]
    arrays = {}; result = {}; legacy = read(nr / 'analysis.json'); checks = 0
    for split in ['validation', 'source']:
        scores, logits, y, ids, refs = [data[split + '_' + k] for k in ['scores', 'logits', 'y', 'ids', 'refs']]
        good = scores.argmax(2) == y; tp = logits.argmax(2); old_correct = tp[0] == y
        stats = np.array([[fidelity(t, s, y) for s in scores[fi]] for t in logits])
        assert np.isfinite(stats).all() and stats.min() > -1e-12
        for label, value in [('student_predictions', scores.argmax(2)), ('teacher_predictions', tp), ('y', y), ('ids', ids), ('fidelity', stats)]:
            arrays[split + '_' + label] = value
        entry = dict(n=len(y), unique_images=len(set(ids.tolist())), accuracy_correct={n: int(v.sum()) for n, v in zip(names, good)},
            all_queries=group_stats(good, tp, np.ones(len(y), bool), y, ids, names), groups={}, fixed_reference_fidelity={})
        for ri, reference in enumerate(refs):
            entry['fixed_reference_fidelity'][reference] = {n: dict(full_KL=float(v[:, 0].mean()), non_target_KL=float(v[:, 1].mean()),
                non_target_KL_on_fixed_Qwen5_errors=float(v[~old_correct, 1].mean())) for n, v in zip(fnames, stats[ri])}
        for ri, policy in enumerate(refs[1:], 1):
            code = 2 * old_correct.astype(int) + (tp[ri] == y)
            entry['groups'][policy] = {}
            for k, label in enumerate(GROUPS):
                mask = code == k; row = group_stats(good, tp, mask, y, ids, names)
                row['fixed_reference_fidelity'] = {reference: {n: dict(full_KL=float(v[mask, 0].mean()),
                    non_target_KL=float(v[mask, 1].mean())) if mask.any() else None for n, v in zip(fnames, stats[j])} for j, reference in enumerate(refs)}
                entry['groups'][policy][label] = row
        if split == 'validation':
            for n in names:
                assert entry['accuracy_correct'][n] == legacy['summary']['uniform']['focal']['correct'][n]; checks += 1
            old_right = good[names.index(R)]; new_right = good[names.index(Q)]
            for ri, reference in enumerate(refs[1:], 1):
                lost = old_right & ~new_right & old_correct
                rich_correct_lost = lost & (tp[ri] == y)
                both_teacher_margins = logits[ri, np.arange(len(y)), y] - logits[ri, np.arange(len(y)), scores[names.index(Q)].argmax(1)]
                entry.setdefault('old_teacher_correct_losses', {})[reference] = dict(total_losses=int(lost.sum()),
                    losses_with_rich_teacher_correct=int(rich_correct_lost.sum()), losses_with_rich_teacher_wrong=int((lost & (tp[ri] != y)).sum()),
                    truth_over_actual_wrong_class_positive=int((rich_correct_lost & (both_teacher_margins > 0)).sum()))
            correct_old = entry['all_queries']['correct']; new_diff = correct_old[Q] - correct_old[S]; old_diff = correct_old[R] - correct_old[O]
            entry['real_shuffle_contrast_change'] = dict(new_real_minus_new_shuffle=new_diff, old_real_minus_old_shuffle=old_diff,
                interaction=new_diff-old_diff, new_real_minus_old_real=correct_old[Q]-correct_old[R], new_shuffle_minus_old_shuffle=correct_old[S]-correct_old[O])
            assert new_diff-old_diff == (correct_old[Q]-correct_old[R])-(correct_old[S]-correct_old[O])
            assert entry['all_queries']['transitions'][Q+'__minus__'+R] == dict(wins=229, losses=219, net=10)
        else:
            assert (~old_correct).sum() == 382
            for reference in refs:
                for n in fnames:
                    for key, v in entry['fixed_reference_fidelity'][reference][n].items():
                        expected = legacy['source_acquisition'][n]['teacher_references'][reference][key]
                        assert abs(v - expected) < 2e-12, (reference, n, key, v, expected); checks += 1
        result[split] = entry
    np.savez_compressed(run / 'measurements.npz', **arrays)
    out = dict(status='posthoc_source_context_costs_accounted', UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)), summaries=result, student_order=names, fidelity_student_order=fnames,
        legacy_count_and_fidelity_replays=checks, measurements_sha256=sha(run / 'measurements.npz'),
        CPU_seconds=time.monotonic()-begin, peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_seconds=0, new_fits=0, source_test_used=False, target_inputs_opened=False,
        posthoc_development_analysis=True, independent_confirmation=False, new_method_claim=False, goal_complete=False)
    assert out['CPU_seconds'] < cfg['budget']['CPU_main_seconds']
    assert out['peak_host_RSS_bytes'] < cfg['budget']['host_RSS_GiB'] * 1024**3
    save(run / 'result.json', out); signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=out['status'], run=out['run'], CPU_seconds=out['CPU_seconds'],
        costs=out['summaries']['validation']['old_teacher_correct_losses'], interaction=out['summaries']['validation']['real_shuffle_contrast_change'])), flush=True)


def audit(run):
    reg = read(run / 'registration.json'); cfg = reg['config']; begin = time.monotonic(); start_timer(cfg['budget']['CPU_audit_seconds'])
    for p, h in reg['input_and_code_sha256'].items(): assert sha(ROOT / p) == h, p
    result = read(run / 'result.json'); assert sha(run / 'measurements.npz') == result['measurements_sha256']
    data = load(cfg); names = cfg['students']; fnames = result['fidelity_student_order']; scalar_rows = 0; maxerr = 0.; cells = 0
    with np.load(run / 'measurements.npz') as saved:
        for split in ['validation', 'source']:
            scores, logits, y, ids, refs = [data[split+'_'+k] for k in ['scores','logits','y','ids','refs']]
            pred = np.array([[max(range(5), key=lambda c: float(row[c])) for row in s] for s in scores]); scalar_rows += pred.size
            np.testing.assert_array_equal(pred, saved[split+'_student_predictions'])
            teacher = np.array([[max(range(5), key=lambda c: float(row[c])) for row in t] for t in logits]); scalar_rows += teacher.size
            np.testing.assert_array_equal(teacher, saved[split+'_teacher_predictions'])
            good = pred == y
            for ri, reference in enumerate(refs):
                t = logits[ri]; q = np.exp(t-t.max(1,keepdims=True)); q /= q.sum(1,keepdims=True)
                select = np.arange(5)[None,:] != y[:,None]
                qc = q[select].reshape(-1,4); qc /= qc.sum(1,keepdims=True)
                for j,n in enumerate(fnames):
                    s = 8*scores[names.index(n)]; p = np.exp(s-s.max(1,keepdims=True)); p /= p.sum(1,keepdims=True)
                    assert np.all(p>0)
                    pc = p[select].reshape(-1,4); pc /= pc.sum(1,keepdims=True)
                    independent = np.column_stack([(q*np.log(q/p)).sum(1), (qc*np.log(qc/pc)).sum(1)])
                    archived = saved[split+'_fidelity'][ri,j]
                    np.testing.assert_allclose(independent,archived,atol=2e-12,rtol=0)
                    maxerr=max(maxerr,float(abs(independent-archived).max()))
            expected = result['summaries'][split]
            for n,g in zip(names,good): assert expected['accuracy_correct'][n] == sum(bool(v) for v in g)
            for ri,policy in enumerate(refs[1:],1):
                for code,label in enumerate(GROUPS):
                    # Bucket membership independently from the two teacher decisions.
                    mask = ((teacher[0]==y)==bool(code//2)) & ((teacher[ri]==y)==bool(code%2))
                    row = expected['groups'][policy][label]
                    assert row['n']==sum(bool(v) for v in mask) and row['unique_images']==len(set(ids[mask].tolist()))
                    for n,g in zip(names,good):
                        assert row['correct'][n] == sum(bool(a) and bool(b) for a,b in zip(mask,g)); cells += 1
                    for a,b in PAIRS:
                        aa,bb=good[names.index(a)],good[names.index(b)]; e=row['transitions'][a+'__minus__'+b]
                        win=sum(bool(m) and bool(x) and not bool(z) for m,x,z in zip(mask,aa,bb))
                        loss=sum(bool(m) and not bool(x) and bool(z) for m,x,z in zip(mask,aa,bb))
                        assert e==dict(wins=win,losses=loss,net=win-loss); cells += 1
    table = ROOT/'experiments/results/source_context_cost_accounting_20261025.tsv'
    with table.open('x',newline='') as f:
        writer=csv.writer(f,delimiter='\t');writer.writerow(['split','rich_reference','group','n','unique_images',*names,'Qwen27_vs_old_wins','Qwen27_vs_old_losses','Qwen27_vs_old_net'])
        for split,entry in result['summaries'].items():
            for policy,groups in entry['groups'].items():
                for label,row in groups.items():
                    tr=row['transitions'][Q+'__minus__'+R]
                    writer.writerow([split,policy,label,row['n'],row['unique_images'],*[row['correct'][n] for n in names],tr['wins'],tr['losses'],tr['net']])
    out=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        scalar_classification_rows=scalar_rows,independent_group_count_transition_cells=cells,
        independent_probability_ratio_KL_max_error=maxerr,all_fidelity_rows_replayed=True,
        result_sha256=sha(run/'result.json'),table=str(table.relative_to(ROOT)),table_sha256=sha(table),
        CPU_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_seconds=0,new_fits=0,goal_complete=False)
    assert out['CPU_seconds']<cfg['budget']['CPU_audit_seconds']
    assert out['peak_host_RSS_bytes']<cfg['budget']['host_RSS_GiB']*1024**3
    save(run/'curation.json',out);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['compute','audit']);p.add_argument('--run');args=p.parse_args()
    if args.stage=='compute': main()
    else: audit((ROOT/args.run).resolve())
