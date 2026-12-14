"""No new training: archived four-cell anchor effects on fixed reference groups."""
from datetime import datetime, timezone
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

from response_target_qualification import ROOT, npdata, read, sha, write

CONFIG = ROOT / 'experiments/configs/response_anchor_opportunity_control.json'


def main():
    begin = time.monotonic()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(signum, frame):
        raise TimeoutError('CPU-stagebudget exhausted;noautomaticextension.')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_total_seconds'])
    run, parent = ROOT / cfg['contract_run'], ROOT / cfg['factorial_run']
    meta, pm = read(run / 'metadata.json'), read(parent / 'metadata.json')
    assert meta['status'] == pm['status'] == 'completed_audited'
    assert sha(run / 'summary.json') == meta['summary_sha256'] and sha(parent / 'summary.json') == pm['summary_sha256']
    inputs = {i['task_id']: i for i in read(parent / 'inputs.json')}
    rows = [json.loads(line) for line in (parent / 'full_conditions.jsonl').read_text().splitlines()]
    contract = read(run / 'summary.json')
    sources = ['scripts/response_anchor_opportunity_control.py', 'scripts/response_target_qualification.py', str(CONFIG.relative_to(ROOT))]
    source_dir = run / 'opportunity_control_source'
    source_dir.mkdir()
    for name in sources:
        dest = source_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    paths, pins = {}, {str(run / f): sha(run / f) for f in ['metadata.json', 'summary.json']}
    for e in contract['episodes']:
        tid, item = e['task_id'], inputs[e['task_id']]
        paths[tid] = {c: Path(item['controls'][c]['path']) for c in ['point_only', 'real_response']}
        for c in ['point_only', 'real_response']:
            assert sha(paths[tid][c]) == item['controls'][c]['sha256']
        for c in ['anchor_only', 'real_response_anchor']:
            row = next(r for r in rows if r['task_id'] == tid and r['condition'] == c)
            paths[tid][c] = parent / row['output']
            assert sha(paths[tid][c]) == row['output_sha256']
        for path in paths[tid].values():
            pins[str(path)] = sha(path)
    reg = dict(status='registered_before_new_control_subgroup_counts', registered_UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
               input_hashes=pins, source_hashes={f: sha(ROOT / f) for f in sources},
               command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__, git_commit=meta['git_commit'],
               no_new_training=True, goal_complete=False)
    write(run / 'opportunity_control_registration.json', reg)
    episodes, checked = [], 0
    for e in contract['episodes']:
        tid = e['task_id']
        z = {c: npdata(path)['original'] for c, path in paths[tid].items()}
        rec = dict(task_id=tid, dataset=e['dataset'], episode_id=e['episode_id'], groups={})
        for role, group in e['groups'].items():
            indices = np.asarray(group['rows'])
            truth = np.asarray(group['truth'])
            native, teacher = np.asarray(group['native_predictions']), np.asarray(group['teacher_predictions'])
            masks = dict(all=np.ones(len(indices), bool), native_wrong_teacher_correct=(native != truth) & (teacher == truth),
                         native_correct_teacher_wrong=(native == truth) & (teacher != truth),
                         both_correct=(native == truth) & (teacher == truth), both_wrong=(native != truth) & (teacher != truth))
            values = {c: z[c][indices].argmax(1) for c in cfg['conditions']}
            assert values['real_response_anchor'].tolist() == group['student_predictions']
            report = {}
            for name, mask in masks.items():
                keep = np.flatnonzero(mask)
                counts = {c: int((v[mask] == truth[mask]).sum()) for c, v in values.items()}
                scalar = {c: sum(max(range(5), key=lambda k: float(z[c][indices[i], k])) == int(truth[i]) for i in keep) for c in values}
                assert counts == scalar
                checked += len(keep) * len(values)
                report[name] = dict(n=len(keep), correct=counts,
                    anchor_effect_with_response=counts['real_response_anchor'] - counts['real_response'],
                    anchor_effect_without_response=counts['anchor_only'] - counts['point_only'],
                    anchor_by_response_interaction=(counts['real_response_anchor'] - counts['real_response']) -
                                                  (counts['anchor_only'] - counts['point_only']))
            rec['groups'][role] = report
        episodes.append(rec)
    aggregate = {role: {group: {scope: {
        'n': sum(e['groups'][role][group]['n'] for e in episodes if scope == 'all16' or e['dataset'] == scope),
        'correct': {c: sum(e['groups'][role][group]['correct'][c] for e in episodes if scope == 'all16' or e['dataset'] == scope) for c in cfg['conditions']},
        **{k: sum(e['groups'][role][group][k] for e in episodes if scope == 'all16' or e['dataset'] == scope) for k in
           ['anchor_effect_with_response', 'anchor_effect_without_response', 'anchor_by_response_interaction']}}
        for scope in ['all16', 'CropDiseases', 'EuroSAT RGB', 'ISIC 2018 Task 3', 'ChestX']} for group in cfg['groups']} for role in ['U40', 'E35']}
    for p, h in pins.items():
        assert sha(p) == h
    elapsed = time.monotonic() - begin
    assert elapsed < cfg['budget']['CPU_total_seconds']
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert peak < cfg['budget']['host_memory_GiB'] * 2 ** 30
    result = dict(status='completed_audited_pending_interpretation', registration_sha256=sha(run / 'opportunity_control_registration.json'),
                  episodes=episodes, aggregate=aggregate, audit=dict(status='passed', scalar_classification_events_checked=checked,
                  unchanged_real_anchor_predictions_reproduced=32), resources=dict(CPU_stage_wall_seconds=elapsed, peak_host_RSS_bytes=peak,
                  GPU_seconds=0, new_fits=0, new_model_forwards=0), scope=cfg['scope'], new_method_claim=False, goal_complete=False)
    write(run / 'opportunity_control_summary.json', result)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=result['status'], aggregate={role: {g: v['all16'] for g, v in groups.items()} for role, groups in aggregate.items()},
                          resources=result['resources']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
