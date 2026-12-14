"""Independent primal-SVD and scalar-coordinate audit of source endpoint cells."""
import argparse
import math
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer
from audit_source_task_direction_kd import primal


def direction(z):
    z = z-z.mean(1, keepdims=True)
    return z/np.sqrt(np.sum(z*z, axis=1, keepdims=True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    args = p.parse_args()
    run = ROOT/args.run
    timer(120)
    start = time.monotonic()
    reg = read(run/'source_loss_localization_registration.json')
    for f, h in reg['input_hashes'].items():
        assert sha(f) == h, f
    cfg = read(run/'registration.json')['config']
    old = read(ROOT/cfg['parent_run']/'registration.json')['config']
    result = read(run/'source_loss_localization.json')
    features = {}
    with np.load(ROOT/old['source_run']/'source_features.npz') as z:
        features['baseline'] = {sp: z[sp+'_X'].copy() for sp in ['train', 'validation']}
    with np.load(ROOT/cfg['source_teacher_run']/'source_qwen_features.npz') as z:
        features['Qwen'] = {sp: z[sp+'_V'].copy() for sp in ['train', 'validation']}
    for c in cfg['source']['conditions']:
        with np.load(run/f'source_{c}_features.npz') as z:
            features[c] = {sp: z[sp].copy() for sp in ['train', 'validation']}
    cells = {}
    solutions = 0
    for task in read(ROOT/cfg['source_teacher_run']/'tasks.json'):
        sp = task['split']
        rows = task['assignments']['rows']
        scores = {k: direction(primal(v[sp][rows])) for k, v in features.items()}
        solutions += len(scores)
        for i in range(25):
            y = i//5
            b, t = scores['baseline'][i], scores['Qwen'][i]
            bc, tc = int(np.argmax(b) == y), int(np.argmax(t) == y)
            rival = max((j for j in range(5) if j != y), key=lambda j: b[j])
            base_mse = math.fsum((float(b[j])-float(t[j]))**2 for j in range(5))/5
            base_pair = ((float(b[y]-b[rival])-float(t[y]-t[rival]))**2)/10
            for name, z in scores.items():
                z = z[i]
                correct = int(np.argmax(z) == y)
                mse = math.fsum((float(z[j])-float(t[j]))**2 for j in range(5))/5
                fm = float(z[y]-z[rival])
                pair = (fm-float(t[y]-t[rival]))**2/10
                vals = dict(MSE=mse, baseline_MSE=base_mse, MSE_reduction=base_mse-mse,
                    pair_MSE=pair, orthogonal_MSE=mse-pair,
                    pair_MSE_reduction=base_pair-pair,
                    orthogonal_MSE_reduction=(base_mse-base_pair)-(mse-pair),
                    fixed_rival_margin=fm,
                    fixed_rival_margin_change=fm-float(b[y]-b[rival]),
                    worst_margin=min(float(z[y]-z[j]) for j in range(5) if j != y),
                    correct=correct, rival_excluded_still_wrong=int(fm > 0 and not correct))
                for group in ['all', 'current_correct' if correct else 'current_wrong']:
                    key = (sp, name, f'B{bc}_T{tc}', group)
                    cells.setdefault(key, []).append(vals)
    maximum = 0.
    checked = 0
    for (sp, name, cohort, group), rows in cells.items():
        expected = result['results'][sp][name]['cohorts'][cohort][group]
        assert len(rows) == expected['count']
        for k in rows[0]:
            if k in ['correct', 'rival_excluded_still_wrong']:
                assert sum(r[k] for r in rows) == expected[k]
            else:
                measured = math.fsum(r[k] for r in rows)/len(rows)
                maximum = max(maximum, abs(measured-expected[k]))
                assert abs(measured-expected[k]) < 1e-11, (sp, name, cohort, group, k)
        total = 3200 if sp == 'train' else 2400
        contribution = math.fsum(r['MSE_reduction'] for r in rows)/total
        assert abs(contribution-expected['contribution_to_global_MSE_reduction']) < 1e-11
        checked += 1
    for sp, banks in result['results'].items():
        for name, values in banks.items():
            for cohort, groups in values['cohorts'].items():
                for group, value in groups.items():
                    if not value['count']:
                        assert (sp, name, cohort, group) not in cells
                    else:
                        assert (sp, name, cohort, group) in cells
    audit = dict(status='passed_primal_SVD_and_scalar_source_loss_margin_cohort_audit',
        primal_SVD_solutions=solutions, checked_nonempty_cells=checked,
        max_mean_metric_error=maximum, CPU_seconds=time.monotonic()-start,
        source_analysis_sha256=sha(run/'source_loss_localization.json'),
        script_sha256=sha(__file__), new_GPU_seconds=0, new_neural_fits=0,
        target_outputs_opened=False, goal_complete=False)
    write(run/'source_loss_localization_audit.json', audit)
    path = ROOT/'experiments/results/source_task_direction_loss_localization_20261023.json'
    curated = read(path)
    curated['independent_numeric_audit'] = audit
    write(path, curated)
    print(audit)


if __name__ == '__main__':
    main()
