"""Post-outcome arithmetic explanation of the already audited fused decisions."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer


ARMS = ['raw_teacher', 'raw_native_rank', 'standardized_teacher', 'standardized_native_rank', 'native']
GROUPS = ['native_wrong_ideal_fusion_correct', 'native_correct_ideal_fusion_wrong',
          'native_and_ideal_fusion_correct', 'native_and_ideal_fusion_wrong']


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()
    timer(30)
    m = read(run / 'metadata.json')
    assert m['status'] == 'completed_audited'
    summary = read(run / 'summary.json')
    assert sha(run / 'summary.json') == m['summary_sha256']
    assert read(run / 'independent_classification_audit.json')['status'] == 'passed'
    source = Path(__file__).resolve()
    dest = run / 'source_post_outcome' / source.name
    dest.parent.mkdir(exist_ok=True)
    shutil.copy2(source, dest)
    registration = dict(UTC=datetime.now(timezone.utc).isoformat(), source_sha256=sha(source),
        input_sha256={p: sha(run / p) for p in ['summary.json', 'predictions.npz', 'tasks.json', 'splits.json', 'independent_classification_audit.json']},
        scope='Post-outcome decomposition of prespecified audited counts; no new training, scoring rule or statistical test.',
        cohorts=GROUPS, teacher_reference='Fixed native plus ideal full-teacher unit-logit fusion, not teacher standalone.',
        CPU_cap_seconds=30, GPU_seconds=0, command=[sys.executable, *sys.argv])
    write(run / 'utility_accounting_registration.json', registration)
    predictions = dict(np.load(run / 'predictions.npz', allow_pickle=False))
    splits = read(run / 'splits.json')
    audited = {r['task_id']: r for r in summary['episodes'] if r['split'] == 'E'}
    episodes, cases, checks = [], [], 0
    for task in read(run / 'tasks.json'):
        tid = task['task_id']
        ids = splits[tid]['E']
        truth = [c for c, imgs in enumerate(task['assignments']['query']) for _ in imgs]
        rows = {name: dict(n=0, teacher_standalone_correct=0, states={a: 0 for a in ARMS}) for name in GROUPS}
        for i in ids:
            y = truth[i - 25]
            native = int(predictions[tid + '__native__standalone'][i])
            ideal = int(predictions[tid + '__teacher_fused'][i])
            teacher = int(predictions[tid + '__teacher_standalone'][i])
            if native != y and ideal == y:
                group = GROUPS[0]
            elif native == y and ideal != y:
                group = GROUPS[1]
            elif native == y and ideal == y:
                group = GROUPS[2]
            else:
                group = GROUPS[3]
            row = rows[group]
            row['n'] += 1
            row['teacher_standalone_correct'] += int(teacher == y)
            got = {arm: int(predictions[tid + '__' + arm + '__fused'][i]) for arm in ARMS}
            for arm in ARMS:
                row['states'][arm] += int(got[arm] == y)
            if group == GROUPS[3] and any(got[a] == y for a in ARMS[:-1]):
                cases.append(dict(task_id=tid, dataset=task['dataset'], image_row=i, truth=y,
                                  native=native, ideal_teacher_fusion=ideal, teacher_standalone=teacher,
                                  teacher_standalone_correct=teacher == y, student_predictions=got))
        old = audited[tid]
        assert sum(r['n'] for r in rows.values()) == old['n']
        assert rows[GROUPS[0]]['n'] == old['helpful_teacher_fusion_changes']
        assert rows[GROUPS[1]]['n'] == old['harmful_teacher_fusion_changes']
        for arm in ARMS:
            s = old['states'][arm]
            h, b, a, w = [rows[g]['states'][arm] for g in GROUPS]
            assert h == s['beneficial_teacher_fusion_changes_retained']
            assert b == rows[GROUPS[1]]['n'] - s['harmful_teacher_fusion_errors_reproduced']
            assert a == old['native']['correct'] - s['fused']['breaks'] - b
            assert w == s['fused']['rescues'] - h
            assert h + b + a + w == s['fused']['correct']
            checks += 5
        episodes.append(dict(task_id=tid, dataset=task['dataset'], groups=rows))
    aggregate = {g: dict(n=sum(r['groups'][g]['n'] for r in episodes),
                         teacher_standalone_correct=sum(r['groups'][g]['teacher_standalone_correct'] for r in episodes),
                         states={a: sum(r['groups'][g]['states'][a] for r in episodes) for a in ARMS}) for g in GROUPS}
    contrasts = {}
    for label, first, second in [('raw_teacher_minus_raw_rank', 'raw_teacher', 'raw_native_rank'),
                                  ('standardized_teacher_minus_standardized_rank', 'standardized_teacher', 'standardized_native_rank'),
                                  ('standardized_minus_raw_teacher', 'standardized_teacher', 'raw_teacher'),
                                  ('standardized_minus_raw_rank', 'standardized_native_rank', 'raw_native_rank')]:
        by_group = {g: aggregate[g]['states'][first] - aggregate[g]['states'][second] for g in GROUPS}
        total = summary['aggregates']['E'][first]['fused']['correct'] - summary['aggregates']['E'][second]['fused']['correct']
        assert sum(by_group.values()) == total
        contrasts[label] = dict(correct_difference=total, by_group=by_group)
    duration = time.monotonic() - started
    assert duration + summary['resources']['CPU_total_analysis_and_audits_seconds'] <= m['config']['budget']['CPU_analysis_seconds']
    result = dict(status='passed', UTC=datetime.now(timezone.utc).isoformat(), groups=aggregate, episodes=episodes, contrasts=contrasts,
        student_rescues_outside_ideal_fusion_cases=cases, exact_checks=checks,
        resources=dict(CPU_seconds=duration, GPU_seconds=0, new_forwards=0, new_fits=0),
        registration_sha256=sha(run / 'utility_accounting_registration.json'), source_sha256=sha(source),
        scope='Descriptive bookkeeping of the same four development tasks. No new generalization claim or identified neural cause.',
        query_labels_used_for_accounting_only=True, method_or_hyperparameter_selection=False, primary_analysis_changed=False)
    write(run / 'utility_accounting.json', result)
    timer(0)
    print(json.dumps(dict(groups=aggregate, contrasts=contrasts, cases=cases, resources=result['resources'])), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
