"""Prospective cached reference for the same four horizon-utility tasks."""
import argparse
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

from response_component_utility import scores
from run_kd_readout_replication import ROOT, read, write, sha, timer
from student_evidence_response import npdata

OLD = ROOT / 'experiments/runs/20261021T155434_914265Z_response_component_utility'


def register(run):
    begin = time.monotonic()
    timer(60)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    meta = read(run / 'metadata.json')
    assert not meta['new_E_forwards_opened'] and not meta['formal_outcomes_opened']
    assert meta['status'] in ['smoke_running', 'smoke_completed', 'full_running', 'full_completed']
    sources = ['scripts/response_horizon_teacher_reference.py', 'scripts/response_component_utility.py',
               'scripts/student_evidence_response.py', 'scripts/run_kd_readout_replication.py']
    target = run / 'teacher_reference_source'
    target.mkdir()
    for name in sources:
        dst = target / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dst)
    inputs = read(run / 'inputs.json')
    tasks, splits = read(run / 'tasks.json'), read(run / 'splits.json')
    assert len(tasks) == 4 and all(t['episode_id'] == 4 for t in tasks)
    pins = [run / f for f in ['registered_metadata.json', 'tasks.json', 'splits.json', 'inputs.json']]
    pins += [OLD / f for f in ['metadata.json', 'summary.json', 'audit.json']]
    for item in inputs:
        tp = run / item['teacher_path']
        assert sha(tp) == item['teacher_sha256']
        teacher = npdata(tp)
        assert teacher['original'].shape == (5, 100, 5) and teacher['changed'].shape == (5, 100, 2, 5)
        pins += [tp, Path(item['controls']['native']['output100'])]
    record = dict(status='registered_before_new_E_inference', registered_UTC=datetime.now(timezone.utc).isoformat(),
                  question='On the exact same E35images andnative100/200states,is fixed external-teacher fusion still useful,andwhich old score component retains that fixed-readout utility?',
                  run=str(run.relative_to(ROOT)), main_registration_sha256=sha(run / 'registered_metadata.json'),
                  primary_unchanged=True, training_unchanged=True, new_GPU_seconds=0, new_fits=0,
                  analysis_order='Execute only after the main utility pipeline completes all fits,frozenEforwards and its primary analysis. No pre-completion accuracy computation.',
                  reference='Reuse the exact existing class-centered/unit-norm native+teacher fusion with half weights. Report native,full,retained,change for each actual teacher function;average their outcomes,not their logits.',
                  scales='All component scores retain the original teacher score norm. No component renormalization,weight fit,query gate,checkpoint choice or task selection.',
                  scopes=['Allfourfixedolddevelopmenttasks,100and200horizons;descriptive counts only,no populationCI.',
                          'This tests one fixed decoder and teacher family,not an optimality upper bound.',
                          'The logit-score decomposition does not exactly equal the mean-softmax relative-response training target. Positive fusion utility does not prove that the prescribed response alone is useful.',
                          'Component arms retain the original teacher norm,so they are not pure information-isolation experiments.',
                          'Five cached teacher functions are not independent episodes;teacher query inference is an external diagnostic resource.',
                          'No advantage on these four tasks is insufficient evidence of absence. Do not reject the transfer route or expand methods from this sidecar alone.'],
                  CPU_prepare_seconds=time.monotonic() - begin, CPU_analysis_cap_seconds=120, CPU_threads=1,
                  source_hashes={name: sha(ROOT / name) for name in sources}, inputs={str(p): sha(p) for p in pins},
                  observed_main_status=meta['status'], observed_completed_fits=meta['stages'].get('full', {}).get('completed_cases', 0),
                  E_inference_opened_at_registration=False, git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  python=sys.version, numpy=np.__version__, command=[sys.executable, *sys.argv], goal_complete=False)
    path = run / 'teacher_reference_registration.json'
    assert not path.exists()
    write(path, record)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=record['status'], registration=str(path.relative_to(ROOT)), CPU_seconds=record['CPU_prepare_seconds'], main_status=meta['status'], new_GPU=0)), flush=True)


def analyze(run):
    begin = time.monotonic()
    reg_path = run / 'teacher_reference_registration.json'
    reg = read(reg_path)
    timer(reg['CPU_analysis_cap_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    meta, main = read(run / 'metadata.json'), read(run / 'summary.json')
    assert meta['status'] == 'completed_audited' and main['audit']['status'] == 'passed'
    for path, h in reg['inputs'].items():
        assert sha(path) == h
    for name, h in reg['source_hashes'].items():
        assert sha(ROOT / name) == sha(run / 'teacher_reference_source' / name) == h
    evaluated = [json.loads(x) for x in (run / 'evaluate_conditions.jsonl').read_text().splitlines()]
    tasks, splits = read(run / 'tasks.json'), read(run / 'splits.json')
    inputs = {i['task_id']: i for i in read(run / 'inputs.json')}
    old = {e['task_id']: e for e in read(OLD / 'summary.json')['same_student_episodes']}
    records, maximum = [], 0.
    for task in tasks:
        tid, E = task['task_id'], np.asarray(splits[task['task_id']]['E'])
        truth = (E - 25) // 15
        teacher = npdata(run / inputs[tid]['teacher_path'])
        original = teacher['original'][:, E].astype(float)
        high, low = teacher['changed'][:, E, 0].astype(float), teacher['changed'][:, E, 1].astype(float)
        for horizon in [100, 200]:
            row = next(r for r in evaluated if r['task_id'] == tid and r['condition'] == 'native' and r['horizon'] == horizon)
            path = run / row['output']
            assert sha(path) == row['output_sha256']
            native = npdata(path)['original'][E].astype(float)
            values, error = scores(native, original, high, low)
            maximum = max(maximum, error)
            correct = {k: v.argmax(-1) == truth[None] for k, v in values.items()}
            assert all(v.shape == (5, 35) for v in correct.values())
            accuracy = {k: float(v.mean() * 100) for k, v in correct.items()}
            if horizon == 100:
                for key in ['native', 'full', 'retained', 'change']:
                    assert abs(accuracy[key] - old[tid]['accuracy_pp'][key]) < 1e-12
            scalar = {k: sum(bool(v[f, i]) for f in range(5) for i in range(35)) * 100 / 175 for k, v in correct.items()}
            assert all(abs(scalar[k] - accuracy[k]) < 1e-12 for k in scalar)
            records.append(dict(task_id=tid, dataset=task['dataset'], horizon=horizon, E_rows=E.tolist(), teacher_functions=5,
                                accuracy_pp=accuracy, full_minus_native_pp=accuracy['full'] - accuracy['native'],
                                full_minus_retained_pp=accuracy['full'] - accuracy['retained'],
                                change_minus_native_pp=accuracy['change'] - accuracy['native'],
                                counts={k: dict(correct_function_events=int(v.sum()), native_breaks_function_events=int((correct['native'] & ~v).sum()),
                                                native_rescues_function_events=int((~correct['native'] & v).sum())) for k, v in correct.items()},
                                native_output=str(path.relative_to(ROOT)), native_output_sha256=sha(path)))
    result = dict(status='completed_audited_pending_interpretation', registration_sha256=sha(reg_path), records=records,
                  macro_by_horizon={str(h): {key: float(np.mean([r[key] for r in records if r['horizon'] == h]))
                                             for key in ['full_minus_native_pp', 'full_minus_retained_pp', 'change_minus_native_pp']} for h in [100, 200]},
                  audit=dict(status='passed', original100_same_cohort_references_reproduced=4, function_image_predictions_recounted=5600,
                             max_recombination_error=maximum), primary_summary_sha256=sha(run / 'summary.json'), scopes=reg['scopes'],
                  resources=dict(CPU_analysis_seconds=time.monotonic() - begin, GPU_seconds=0, new_fits=0,
                                 peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024), goal_complete=False)
    write(run / 'teacher_reference_summary.json', result)
    write(ROOT / 'experiments/results/response_horizon_teacher_reference_20261022.json', result)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=result['status'], macro=result['macro_by_horizon'], GPU_seconds=0)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['register', 'analyze'])
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    {'register': register, 'analyze': analyze}[args.stage](args.run.resolve())
