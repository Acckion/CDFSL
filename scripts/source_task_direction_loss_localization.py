"""Localize source fidelity gains; descriptive endpoint analysis,not a new fit."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer
from source_task_direction_kd import task_numpy
from run_observer_readout_match import unit


def summarize(a, mask, total):
    count = int(mask.sum())
    if not count:
        return dict(count=0)
    out = {k: float(v[mask].mean()) for k, v in a.items()
           if k not in ['correct', 'rival_excluded_still_wrong']}
    out.update(count=count, correct=int(a['correct'][mask].sum()),
               rival_excluded_still_wrong=int(a['rival_excluded_still_wrong'][mask].sum()),
               contribution_to_global_MSE_reduction=float(a['MSE_reduction'][mask].sum()/total))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['register', 'analyze'])
    p.add_argument('--run', required=True)
    args = p.parse_args()
    run = ROOT/args.run
    cfg = read(run/'registration.json')['config']
    parent = ROOT/cfg['parent_run']
    old = read(parent/'registration.json')['config']
    baseline_path = ROOT/old['source_run']/'source_features.npz'
    teacher_path = ROOT/cfg['source_teacher_run']/'source_qwen_features.npz'
    tasks_path = ROOT/cfg['source_teacher_run']/'tasks.json'
    regpath = run/'source_loss_localization_registration.json'
    timer(120)
    if args.stage == 'register':
        assert not regpath.exists()
        assert read(run/'state.json')['source_conditions_completed'] == cfg['source']['conditions']
        files = [Path(__file__), run/'registration.json', run/'source_stage_analysis.json',
                 baseline_path, teacher_path, tasks_path]
        files += [run/f'source_{c}_features.npz' for c in cfg['source']['conditions']]
        write(regpath, dict(status='registered_before_new_source_disaggregation',
            UTC=datetime.now(timezone.utc).isoformat(),
            input_hashes={str(f): sha(f) for f in files},
            question='Does real-teacher direction fidelity improve on teacher-only-correct '
                'cases as well as common successes,and does that improve the required '
                'class margins? Global32.5percent gain alone doesnot distinguish them.',
            competing_explanations=['Endpointfidelity gains may be confined to common '
                'successes rather than needed corrections.',
                'Teacher-only case fidelity may improve without crossing its decisive '
                'margin,including cases where another wrong competitor wins.'],
            design='All224fixed source tasks,train/validation separately;all5feature banks;'
                'all4fixed baseline/teacher correctness cells;each cell fully partitioned '
                'by current modelcorrect/wrong. Continuous metrics,not a stopping gate.',
            metrics='Commonteacher directionMSE;exact contributions to pooledMSEchange;'
                'projection of residual onto trueclass versus original strongest wrong '
                'rival and orthogonal residual;fixedrival and worstcompetitor margins;'
                'fixedrival excluded while another class still wins.',
            boundaries='Exploratory source development analysis after aggregate source '
                'outcomes. Endpoint-conditioned groups are descriptive. Labels only '
                'define diagnostics,not a deployment rule. Scalar endpoint loss '
                'contribution is not training-gradient attribution or causal mechanism.',
            target_outputs_opened=False, target_program_changed=False,
            new_neural_fits=0, new_GPU_seconds=0, CPU_seconds_cap=120,
            new_method_claim=False, independent_confirmation=False, goal_complete=False))
        print('Source fidelity disaggregation registered; original target fits unchanged.')
        return
    start = time.monotonic()
    reg = read(regpath)
    for f, h in reg['input_hashes'].items():
        assert sha(f) == h, f
    features = {}
    with np.load(baseline_path) as z:
        features['baseline'] = {sp: z[sp+'_X'].copy() for sp in ['train', 'validation']}
    with np.load(teacher_path) as z:
        features['Qwen'] = {sp: z[sp+'_V'].copy() for sp in ['train', 'validation']}
    for c in cfg['source']['conditions']:
        with np.load(run/f'source_{c}_features.npz') as z:
            features[c] = {sp: z[sp].copy() for sp in ['train', 'validation']}
    banks = {sp: {k: {} for k in features} for sp in ['train', 'validation']}
    cells = {sp: [] for sp in banks}
    identity_error = 0.
    truth = np.repeat(np.arange(5), 5)
    idx = np.arange(25)
    for task in read(tasks_path):
        sp = task['split']
        ids = task['assignments']['rows']
        z = {k: unit(task_numpy(v[sp][ids])) for k, v in features.items()}
        b, t = z['baseline'], z['Qwen']
        bc, tc = b.argmax(1) == truth, t.argmax(1) == truth
        cells[sp].append(np.stack([bc, tc], axis=1))
        competitors = b.copy()
        competitors[idx, truth] = -np.inf
        rival = competitors.argmax(1)
        axis = np.zeros_like(b)
        axis[idx, truth] = 1/np.sqrt(2)
        axis[idx, rival] = -1/np.sqrt(2)
        base_residual = b-t
        base_loss = np.mean(base_residual**2, axis=1)
        base_pair = np.sum(base_residual*axis, axis=1)**2/5
        base_fixed_margin = b[idx, truth]-b[idx, rival]
        for name, score in z.items():
            residual = score-t
            loss = np.mean(residual**2, axis=1)
            fixed_margin = score[idx, truth]-score[idx, rival]
            pair = ((fixed_margin-(t[idx, truth]-t[idx, rival]))**2)/10
            dot = np.sum(residual*axis, axis=1)
            orthogonal = np.mean((residual-dot[:, None]*axis)**2, axis=1)
            identity_error = max(identity_error, float(np.max(abs(pair+orthogonal-loss))))
            assert np.max(abs(pair-dot**2/5)) < 1e-12
            assert np.max(abs(pair+orthogonal-loss)) < 1e-12
            wrong = score.copy()
            wrong[idx, truth] = -np.inf
            worst_margin = score[idx, truth]-wrong.max(1)
            correct = score.argmax(1) == truth
            # Continuous ridge scores have no decision ties in these fixed tasks.
            assert np.array_equal(correct, worst_margin > 0)
            values = dict(MSE=loss, baseline_MSE=base_loss, MSE_reduction=base_loss-loss,
                pair_MSE=pair, orthogonal_MSE=orthogonal,
                pair_MSE_reduction=base_pair-pair,
                orthogonal_MSE_reduction=(base_loss-base_pair)-orthogonal,
                fixed_rival_margin=fixed_margin,
                fixed_rival_margin_change=fixed_margin-base_fixed_margin,
                worst_margin=worst_margin, correct=correct,
                rival_excluded_still_wrong=(fixed_margin > 0) & ~correct)
            for k, v in values.items():
                banks[sp][name].setdefault(k, []).append(v)
    reference = read(run/'source_stage_analysis.json')['source']
    results = {}
    for sp in banks:
        bt = np.concatenate(cells[sp])
        n = len(bt)
        data = {k: {m: np.concatenate(v) for m, v in a.items()}
                for k, a in banks[sp].items()}
        assert n == reference[sp]['nquery']
        masks = {'B'+str(b)+'_T'+str(t): (bt[:, 0] == b) & (bt[:, 1] == t)
                 for b in [0, 1] for t in [0, 1]}
        assert int(masks['B0_T1'].sum()) == reference[sp]['teacher_exclusive_count']
        out = {}
        for name, a in data.items():
            assert int(a['correct'].sum()) == reference[sp]['correct'][name]
            assert abs(float(a['MSE'].mean())-reference[sp]['mean_direction_MSE'][name]) < 1e-12
            assert int(a['correct'][masks['B0_T1']].sum()) == reference[sp]['teacher_exclusive_correct'][name]
            cohorts = {}
            for label, mask in masks.items():
                cohorts[label] = dict(all=summarize(a, mask, n),
                    current_correct=summarize(a, mask & a['correct'], n),
                    current_wrong=summarize(a, mask & ~a['correct'], n))
            contribution = sum(v['all'].get('contribution_to_global_MSE_reduction', 0.)
                               for v in cohorts.values())
            assert abs(contribution-a['MSE_reduction'].mean()) < 1e-12
            out[name] = dict(global_summary=summarize(a, np.ones(n, bool), n), cohorts=cohorts)
        results[sp] = out
    result = dict(status='completed_exhaustive_source_endpoint_disaggregation',
        results=results, projection_identity_max_error=identity_error,
        all_source_marginals_reconciled=True,
        registration_sha256=sha(regpath), script_sha256=sha(__file__),
        CPU_seconds=time.monotonic()-start, new_GPU_seconds=0, new_neural_fits=0,
        target_outputs_opened=False, target_program_changed=False,
        classification_ties=0, independent_confirmation=False,
        new_method_claim=False, goal_complete=False)
    write(run/'source_loss_localization.json', result)
    write(ROOT/'experiments/results/source_task_direction_loss_localization_20261023.json', result)
    print({'status': result['status'], 'validation_teacher': results['validation']['teacher'],
           'identity_error': identity_error, 'CPU_seconds': result['CPU_seconds']})


if __name__ == '__main__':
    main()
