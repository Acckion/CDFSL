"""Independent integer accounting and bootstrap audit of completed source arms."""
import argparse
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p): return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def audit_response(run, reg):
    response=read(run/'response.json');assert response['status']=='neutral_control_paired_responses_complete'
    assert response['independent_B_SVD_heads']==1408 and response['max_B_score_error']<1e-9
    assert sha(run/'paired_response_arrays.npz')==response['arrays_sha256']
    assert sha(run/'paired_response_contributions.npz')==response['contributions_sha256']
    names=response['names'];maximum=0.;values=0;counts=None
    with np.load(run/'paired_response_arrays.npz') as a,np.load(run/'paired_response_contributions.npz') as c:
        with np.load(ROOT/reg['config']['parent_run']/'paired_response_arrays.npz') as old:
            for split in ['source','validation']:
                for key in ['sA','sB']:np.testing.assert_array_equal(a[split+'_'+key][:3],old[split+'_'+key])
                for key in ['qA','qB','query_ids']:np.testing.assert_array_equal(a[split+'_'+key],old[split+'_'+key])
        for split in ['source','validation']:
            qa,qb,sa,sb=[a[split+'_'+k] for k in ['qA','qB','sA','sB']]
            pa=np.exp(8*sa-(8*sa).max(-1,keepdims=True));pa/=pa.sum(-1,keepdims=True)
            pb=np.exp(8*sb-(8*sb).max(-1,keepdims=True));pb/=pb.sum(-1,keepdims=True)
            assert (pa>0).all() and (pb>0).all()
            direct=.5*(qb[None]*np.log(qb[None]/pa)+qa[None]*np.log(qa[None]/pb)
                -qa[None]*np.log(qa[None]/pa)-qb[None]*np.log(qb[None]/pb)).sum(-1)
            raw=c[split+'_total'];np.testing.assert_allclose(direct,raw,atol=2e-12,rtol=0)
            dq=qa-qb;dl=np.log(pa)-np.log(pb)
            dq-=dq.sum(1,keepdims=True)/dq.shape[1];dl-=dl.sum(2,keepdims=True)/dl.shape[2]
            centered=.5*(dq[None]*dl).sum(-1)
            np.testing.assert_allclose(centered,c[split+'_image_specific'],atol=2e-12,rtol=0)
            values+=direct.size+centered.size;maximum=max(maximum,float(abs(direct-raw).max()))
            truth=np.tile(np.arange(5).repeat(5),(512,1)) if split=='source' else np.broadcast_to(a['validation_focal_local'][:,None],(192,224))
            for i,n in enumerate(names):
                expected=response['summaries'][split][n]
                assert expected['correct_A']==int((sa[i].argmax(-1)==truth).sum())
                assert expected['correct_B']==int((sb[i].argmax(-1)==truth).sum())
                assert abs(expected['cross_minus_matched_KL']-direct[i].mean())<2e-12
                assert abs(expected['image_specific_coupling']-centered[i].mean())<2e-12
            if split=='validation':
                counts=np.zeros((16,224,5));np.add.at(counts,a['validation_focal_class'],centered.transpose(1,2,0))
                np.testing.assert_allclose(counts,c['per_image_coupling'],atol=2e-12,rtol=0)
    with np.load(ROOT/reg['config']['evaluation_run']/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    boot=np.zeros((4000,5))
    for cl in range(16):
        frequency=np.zeros((4000,224),dtype=int);np.add.at(frequency,(np.arange(4000)[:,None],draws[cl]),1)
        boot+=frequency@counts[cl]/43008
    for i,j in [(3,0),(3,1),(3,4),(1,4)]:
        expected=response['novel_image_specific_contrasts'][names[i]+'__minus__'+names[j]]
        np.testing.assert_allclose(np.quantile(boot[:,i]-boot[:,j],[.025,.975]),expected['conditional_image_CI95'],atol=2e-12,rtol=0)
    assert values==558080
    return dict(all_response_values=values,independent_probability_ratio_KL_error=maximum,
        response_intervals_replayed=4,independent_B_SVD_heads=1408,response_sha256=sha(run/'response.json'))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True); args = p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''; begin = time.monotonic()
    run = (ROOT / args.run).resolve(); reg = read(run / 'registration.json'); cfg = reg['config']
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('registered CPU audit cap')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_seconds'])
    for paths in [reg['source_hashes'], reg['input_hashes']]:
        for path, expected in paths.items(): assert sha(Path(path)) == expected, path
    for path, h in reg['manifest_hashes'].items(): assert sha(run / path) == h
    analysis = read(run / 'analysis.json'); process = read(run / 'process.json')
    assert process['status'] == 'completed' and process['CPU_analysis_exit_code'] == 0
    assert process['GPU_process_seconds'] <= cfg['budget']['GPU_total_seconds'] == 3000
    assert process['peak_observed_GPU_MiB'] <= 2.75 * 1024
    assert read(run / 'gpu_smoke.json')['status'] == 'passed'
    assert all(r['two_update_losses_gradients_deltas_bitexact'] for r in read(run / 'gpu_smoke.json')['original_replays'])
    smoke=read(run/'gpu_smoke.json');assert smoke['GPU_encoded_mean_probability_max_error']<=5e-7
    assert sha(run/'mean_GPU_probabilities.npy')==smoke['actual_GPU_mean_probabilities_sha256']
    with np.load(run/'support_target_directions.npz') as z:
        actual=np.load(run/'mean_GPU_probabilities.npy');expected=z['expected_mean_probabilities']
        np.testing.assert_array_equal(actual[::2],actual[1::2])
        np.testing.assert_array_equal(actual[::2].argmax(-1),expected.argmax(-1))
        assert abs(actual[::2]-expected).max()<=5e-7
    conditions = cfg['source']['conditions']; parent, ev = ROOT / cfg['parent_run'], ROOT / cfg['evaluation_run']
    for condition in conditions:
        rec = read(run / f'source_{condition}_record.json')
        assert rec['steps'] == 1024 and rec['successful_optimizer_steps_range'] == [1024, 1024]
        assert len(rec['trainable_names']) == 72 and rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
        assert rec['teacher_reference_per_class'] == (10 if condition.endswith('mean') else 0)
        assert rec['teacher_reference_ridge'] == ([1.,1.] if condition.endswith('mean') else [])
        assert rec['teacher_loss_applied'] == condition.endswith('mean')
        if not condition.endswith('mean'): assert all(v == 0 for v in rec['teacher_losses'])
        assert rec['source_query_class_labels_used_for_control_permutation'] == condition.endswith('_shuffle')
        assert not rec['source_query_class_labels_used_for_target_repair'] and not rec['target_query_labels_used']
        assert sha(run / rec['original_fitter_record']) == rec['original_fitter_record_sha256']
        for path, h in rec['output_hashes'].items(): assert sha(run / path) == h
    for item in read(run / 'features_frozen_before_correctness.json')['banks']:
        assert sha(run / item['path']) == item['sha256'] and item['first10_source_features_bitexact']
    assert sha(run / 'scores.npz') == read(run / 'scores_frozen_before_correctness_join.json')['sha256']
    old = read(parent / 'analysis.json'); names = list(old['summary']['uniform']['focal']['correct']) + conditions
    tasks = read(ev / 'tasks.json'); truth = np.arange(5).repeat(224)
    counts = np.zeros((2, 16, 224, 22), dtype=np.int16); new_focal = {m: [] for m in ['uniform', 'similar']}
    scalar_rows = 0; expected_rows = {(r['task_id'], r['mode']): r for r in analysis['rows']}
    with np.load(parent / 'per_unique_query_image_counts.npz') as z: counts[:, :, :, :20] = z['correct']
    with np.load(run / 'scores.npz') as z:
        assert len(z.files) == 768
        for task in tasks:
            mi = ['uniform', 'similar'].index(task['mode']); f = task['focal_local']; sl = slice(224*f, 224*(f+1))
            expected = expected_rows[task['task_id'], task['mode']]
            rows = []
            for j, condition in enumerate(conditions):
                score = z[task['task_id'] + '__' + task['mode'] + '__' + condition]
                good = np.array([max(range(5), key=lambda c: float(v[c])) == int(y) for v, y in zip(score, truth)])
                scalar_rows += len(good)
                assert int(good.sum()) == expected['full']['correct'][condition]
                assert int(good[sl].sum()) == expected['focal']['correct'][condition]
                counts[mi, task['focal_class'], :, 20+j] += good[sl]
                rows.append(good[sl])
            new_focal[task['mode']].append(np.array(rows))
    assert scalar_rows == 860160
    with np.load(run / 'per_unique_query_image_counts.npz') as z:
        np.testing.assert_array_equal(counts, z['correct']); membership = z['cell_membership'].copy(); cells = z['cell_correct'].copy()
    assert np.all(counts >= 0) and np.all(counts <= 12)
    with np.load(ev / 'image_bootstrap_draws.npz') as z: draws = z['draws'].copy()
    sample = np.zeros((2, 4000, 22), dtype=np.float64)
    for c in range(16):
        frequency = np.zeros((4000, 224), dtype=np.int32)
        np.add.at(frequency, (np.arange(4000)[:, None], draws[c]), 1)
        for mode_i in range(2): sample[mode_i] += frequency @ counts[mode_i, c] * (100 / 43008)
    Q, S = conditions; R = 'raw_ce_kd_real'; M = 'raw_ce_kd_support_matched'; X = 'raw_ce_kd_support_crossed'; primaries = [(Q,M),(Q,X),(Q,S),(X,S)]
    intervals = 0
    for mi, mode in enumerate(['uniform', 'similar']):
        pooled = analysis['summary'][mode]['focal']
        assert pooled['n'] == 43008
        for j, name in enumerate(names):
            assert int(counts[mi, :, :, j].sum()) == pooled['correct'][name]
            assert abs(100 * counts[mi, :, :, j].sum() / 43008 - pooled['accuracy_percent'][name]) < 1e-11
        for pair, expected in analysis['summary'][mode]['comparisons'].items():
            left, right = pair.split('__minus__'); i, j = names.index(left), names.index(right)
            delta = sample[mi, :, i] - sample[mi, :, j]
            np.testing.assert_allclose(np.quantile(delta, [.025, .975]), expected['conditional_image_CI95'], atol=1e-10, rtol=0)
            intervals += 1
        if mi == 0:
            for left, right in primaries:
                i, j = names.index(left), names.index(right); expected = analysis['primary_uniform_focal'][left + '__minus__' + right]
                delta = sample[mi, :, i] - sample[mi, :, j]
                np.testing.assert_allclose(np.quantile(delta, [.00625, .99375]), expected['conditional_image_CI98_75'], atol=1e-10, rtol=0)
                intervals += 1
    with np.load(run / 'seen_comparison_scores.npz') as z:
        y = np.arange(5).repeat(5)
        for name in names:
            assert int((z[name].argmax(2) == y).sum()) == analysis['source_correct_counts'][name]
        with np.load(run/'source_original_schedule.npz') as schedule,np.load(run/'teacher_context_targets.npz') as reference:
            directions={'Qwen5':schedule['teacher_directions'],**{k:reference[k] for k in ['Qwen27','CLIP27','Qwen_mean']}}
        truth_source=np.tile(y,512);mask=np.eye(5,dtype=bool)[truth_source];rows_source=np.arange(12800)
        teacher_prob={}
        for key,d in directions.items():
            value=4*d.reshape(-1,5).astype(np.float64);value=np.exp(value-value.max(1,keepdims=True));value/=value.sum(1,keepdims=True);teacher_prob[key]=value
        fixed_wrong=teacher_prob['Qwen5'].argmax(1)!=truth_source;assert fixed_wrong.sum()==382
        for name,references in analysis['source_acquisition'].items():
            value=8*z[name].reshape(-1,5);p=np.exp(value-value.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
            for key,q in teacher_prob.items():
                full=(q*np.log(q/p)).sum(1)
                qr=q[~mask].reshape(-1,4);qr/=qr.sum(1,keepdims=True)
                pr=p[~mask].reshape(-1,4);pr/=pr.sum(1,keepdims=True)
                tail=(qr*np.log(qr/pr)).sum(1);expected=references['teacher_references'][key]
                assert abs(expected['full_KL']-full.mean())<2e-12
                assert abs(expected['non_target_KL']-tail.mean())<2e-12
                assert abs(expected['non_target_KL_on_fixed_Qwen5_errors']-tail[fixed_wrong].mean())<2e-12
                assert expected['same_wrong_teacher']==int(((p.argmax(1)==q.argmax(1))&(p.argmax(1)!=truth_source)).sum())
    core_names = ['baseline', 'raw_ce_labels', 'Qwen', R, M, X]
    raw_parent = ROOT / read(parent / 'registration.json')['config']['parent_run']
    core_good = {mode: [] for mode in ['uniform', 'similar']}
    with np.load(raw_parent / 'scores.npz') as raw, np.load(ev / 'scores.npz') as original, np.load(parent / 'scores.npz') as attachment:
        for task in tasks:
            f = task['focal_local']; sl = slice(224*f, 224*(f+1)); vals = []
            for name in core_names:
                bank = original if name in ['baseline', 'Qwen'] else attachment if name in [M,X] else raw
                vals.append(bank[task['task_id']+'__'+task['mode']+'__'+name][sl].argmax(1) == f)
            core_good[task['mode']].append(np.array(vals))
    for mode in ['uniform', 'similar']:
        base, labels, teacher, oldR, matched, crossed = np.concatenate(core_good[mode], axis=1)
        new = np.concatenate(new_focal[mode], axis=1)
        cohort = ~base & ~labels & teacher; useful = cohort & oldR
        ret = analysis['teacher_exclusive_retention'][mode]
        assert ret['cohort_n'] == int(cohort.sum()) and ret['original_R_correct'] == int(useful.sum())
        for j, name in enumerate(conditions):
            expected = ret['new_students'][name]
            assert expected == dict(correct=int((cohort & new[j]).sum()), retained_original=int((useful & new[j]).sum()),
                lost_original=int((useful & ~new[j]).sum()), new_in_cohort=int((cohort & ~useful & new[j]).sum()))
        if mode == 'uniform':
            assert cohort.sum() == 262 and useful.sum() == 74
            with np.load(ROOT/cfg['diagnostic_run']/'scores.npz') as z: rich = z['validation'][1].argmax(2)
            y = np.concatenate([np.full(224, t['focal_local']) for t in tasks if t['mode'] == mode])
            for pi, policy in enumerate(['rich_fixed_sum', 'rich_fixed_mean'], 1):
                groups = dict(old_teacher_wrong_rich_correct=~teacher & (rich[pi] == y),
                    old_teacher_wrong_rich_wrong=~teacher & (rich[pi] != y), teacher_correct=teacher)
                for label, mask in groups.items():
                    expected = analysis['fixed_teacher_error_partitions'][policy][label]
                    assert expected['n'] == int(mask.sum())
                    for j, name in enumerate(conditions): assert expected['correct'][name] == int((mask & new[j]).sum())
                    values = {Q:new[0],S:new[1],M:matched,X:crossed}
                    for left, right in primaries:
                        a,b=values[left],values[right]
                        assert expected['transitions'][left+'__minus__'+right] == dict(wins=int((mask & a & ~b).sum()), losses=int((mask & ~a & b).sum()))
    assert analysis['independent_primal_solutions'] == 1792 and analysis['legacy_event_replays'] == 46080
    response_audit=audit_response(run,reg)
    table = ROOT / 'experiments/results/source_support_mean_accuracy_20261025.tsv'
    with table.open('x', newline='') as f:
        writer = csv.writer(f, delimiter='\t'); writer.writerow(['mode', 'scope', 'method', 'correct', 'n', 'accuracy_percent'])
        for mode in ['uniform', 'similar']:
            for scope in ['focal', 'full']:
                row = analysis['summary'][mode][scope]
                for name in names: writer.writerow([mode, scope, name, row['correct'][name], row['n'], row['accuracy_percent'][name]])
    out = dict(status='independently_curated', UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
        primary_uniform_focal=analysis['primary_uniform_focal'], all_completed_two_source_fits_and_hashes_passed=True,response_audit=response_audit,
        scalar_new_query_classifications=scalar_rows, original20bank_image_counts_replayed=True,
        independent_frequency_bootstrap_intervals=intervals, draws_per_interval=4000,
        independent_primal_solutions=1792, CPU_seconds=time.monotonic()-begin,
        peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_seconds=0, new_neural_fits=0, new_target_fits=0,
        analysis_sha256=sha(run/'analysis.json'), curator_sha256=sha(Path(__file__).resolve()),
        table=str(table.relative_to(ROOT)), table_sha256=sha(table), goal_complete=False)
    assert out['CPU_seconds'] < cfg['budget']['CPU_audit_seconds']
    with (run/'curation.json').open('x') as f: json.dump(out,f,ensure_ascii=False,indent=2); f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0); print(json.dumps(out),flush=True)


if __name__ == '__main__': main()
