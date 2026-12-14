"""Curate completed source-only arithmetic and close its finite research unit."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'experiments/results/source_teacher_fidelity_components_20261024.json'


def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, v):
    assert not p.exists(), p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def main():
    start=time.monotonic()
    d=read(RESULT);run=ROOT/d['run'];a=read(run/'analysis.json')
    assert a['archived_correctness_and_MSE_replays']==1568
    assert a['scalar_max_error'] < 1e-13
    assert a['peak_RSS_bytes'] < 512*1024**2 and a['CPU_seconds'] < 120
    parent=ROOT/'experiments/runs/20261024T060733_351499Z_source_shared_label_kd'
    meta=read(parent/'registration.json')
    tasks_path=ROOT/meta['config']['source_teacher_run']/'tasks.json'
    tasks={t['task_id']:t for t in read(tasks_path)}
    inputs=[RESULT,run/'analysis.json',run/'registration.json',parent/'source_scores.npz',
            parent/'source_analysis.json',tasks_path,Path(__file__)]
    pins={str(p):sha(p) for p in inputs}
    save(run/'derived_curation_registration.json',dict(
        UTC=datetime.now(timezone.utc).isoformat(),
        purpose='Posthoc derived normalized correlations and complete validation groups; no new inference, model fit, selection or scientific primary change.',
        groups='Both focal-class task groups and actual query-class groups, all16held source classes. These are different estimands and are reported separately.',
        input_hashes=pins,command=[sys.executable,*sys.argv],new_GPU_seconds=0,new_fits=0))
    methods=list(d['summary']['validation']['pooled'])
    corr={s:{m:v['within_covariance']/math.sqrt(v['student_within_variance']*v['teacher_within_variance'])
             for m,v in z['pooled'].items()} for s,z in d['summary'].items()}
    groups={}
    focal={}
    for r in a['rows']:
        if r['split']!='validation':continue
        c=tasks[r['task_id']]['focal_class']
        focal.setdefault(c,[]).append(r)
    focal_changes={str(c):{ref:float(np.mean([r['metrics']['shared_label_teacher']['within_covariance']-
                                              r['metrics'][ref]['within_covariance'] for r in rr]))
                           for ref in ['baseline','labels','shared_label_shuffle']} for c,rr in sorted(focal.items())}
    def unit(z):
        z=z-z.mean(1,keepdims=True)
        return z/np.linalg.norm(z,axis=1,keepdims=True)
    with np.load(parent/'source_scores.npz') as b:
        for r in a['rows']:
            if r['split']!='validation':continue
            tid=r['task_id'];t=unit(b[tid+'__Qwen'])
            for c,global_class in enumerate(tasks[tid]['assignments']['classes']):
                teacher=t[5*c:5*c+5];teacher=teacher-teacher.mean(0,keepdims=True)
                group=groups.setdefault(global_class,{'task_class_cells':0,'methods':{m:[] for m in methods}})
                group['task_class_cells']+=1
                for m in methods:
                    x=unit(b[tid+'__'+m])[5*c:5*c+5];x=x-x.mean(0,keepdims=True)
                    group['methods'][m].append(dict(covariance=float(np.mean(x*teacher)),
                                                   student_variance=float(np.mean(x*x)),
                                                   teacher_variance=float(np.mean(teacher*teacher))))
    class_groups={}
    for c,g in sorted(groups.items()):
        means={m:{k:float(np.mean([x[k] for x in vv])) for k in vv[0]} for m,vv in g['methods'].items()}
        deltas={ref:means['shared_label_teacher']['covariance']-means[ref]['covariance']
                for ref in ['baseline','labels','shared_label_shuffle']}
        class_groups[str(c)]=dict(task_class_cells=g['task_class_cells'],query_allocations=5*g['task_class_cells'],
                                 moments=means,shared_real_covariance_change=deltas)
    assert len(class_groups)==len(focal_changes)==16
    assert sum(g['query_allocations'] for g in class_groups.values())==2400
    positive={ref:sum(v['shared_real_covariance_change'][ref]>0 for v in class_groups.values())
              for ref in ['baseline','labels','shared_label_shuffle']}
    summary_source=read(parent/'source_analysis.json')['summary']['validation']
    interpretation=dict(
        UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
        status='completed_source_fidelity_components_no_new_method_selected',
        correlations_are_posthoc_derived_from_registered_moments=True,
        within_class_response_correlation=corr,
        source_validation_correct=summary_source['correct'],
        source_validation_teacher_only_correct=summary_source['teacher_only_correct'],
        pooled_registered_components=d['summary'],
        validation_query_class_groups=class_groups,
        validation_focal_class_task_groups_covariance_change=focal_changes,
        positive_covariance_change_actual_query_classes=positive,
        findings=[
            'Held-source-class within-response correlation is0.658935(sharedreal),0.435743(labels),0.510385(sharedshuffle),0.612072(native). It is a centered score-array correlation,not conditional mutual information or classification accuracy.',
            'The real-bound teacher changes within-class responses beyond both matched controls on held source classes. A strict template-only/no-within-response-learning account is insufficient for these observed outputs.',
            'Relative to native, sharedreal totalMSE reduction0.00490321635 consists of0.00201023293classmean reduction plus0.00327281234student-variance reduction minus0.00037982892from lower raw covariance. These are exact signed arithmetic terms,not causal explained fractions.',
            'Covariance is lower than native while normalized correlation is higher; neither scalar supports a blanket claim that teacher knowledge was newly acquired or not acquired. Novel usable information beyond the native model is not established.',
            'Teacher-only correlation0.722659exceeds sharedreal, yet source validation correct2315versus labels2316; sharedreal2312. Among50native-wrong/teacher-correct assignments sharedreal27versus labels35. Better response fidelity and usable correction remain separate links.',
        ],
        scientific_update='Continue the same acquisition-to-usefulness chain. The next unresolved distinction is whether learned within-class agreement improves the actual discriminating candidate-pair margins,or mostly other score differences. No new loss, teacher mask or target hyperparameter is selected.',
        limits=[
            'Both train128tasks and validation96tasks are previously exposed development data; validation classes are disjoint from the source training classes,not a fresh research holdout.',
            'Query true classes define retrospective diagnostic grouping only. No class-mean oracle classifier, query-label training or target-domain scoring was performed.',
            'Actual query-class groups differ from task focal-class groups; all16ofeach are explicitly exported. Repeated images/task contexts preclude independent evidence counts.',
            'Source-only function similarity cannot prove four-domain usefulness, semantic invariance, student capacity limits or a causal optimization mechanism.',
        ],
        literature='docs/literature/teacher_error_and_fidelity_components_scope_20261024.json',
        new_GPU_seconds=0,new_fits=0,new_method_claim=False,major_progress_claim=False,
        independent_confirmation=False,goal_complete=False)
    for p,h in pins.items():assert sha(Path(p))==h,p
    out=ROOT/'experiments/results/source_teacher_fidelity_components_interpretation_20261024.json'
    save(out,interpretation)
    failed=ROOT/'experiments/runs/20261024T093335_617946Z_source_teacher_fidelity_components'
    assert not (failed/'analysis.json').exists()
    save(failed/'technical_failure.json',dict(
        status='technical_failure_before_result_write',reason='Final ru_maxrss-based512MiB assertion failed; exact first-attempt peak was not recorded and its cause is unresolved.',
        outputs_claimed=False,scientific_rejection=False,
        successful_replay=str(run.relative_to(ROOT)),
        scientific_settings_unchanged=True,resource_cap_increased=False,
        replay_process_VmHWM_kB=42080,replay_resource_peak_bytes=a['peak_RSS_bytes'],
        replay_scalar_max_error=a['scalar_max_error'],new_GPU_seconds=0,new_fits=0))
    save(run/'execution_wrapper_receipt.json',dict(
        program_argv_note='registration.command records script argv. Actual successful launch was inlinePython using runpy.run_path(script,run_name=__main__) plus sys.settrace printing memory only at observed lines80/94/114/137/155/156.',
        scientific_code_same_as_failed_attempt=sha(run/'source_teacher_fidelity_components.py')==sha(failed/'source_teacher_fidelity_components.py'),
        observed_memory_profile_kB=[35716,38336,38336,40784,42080],
        completed_tool_session=89074,closed_failed_tool_session=38492,
        source_data_predictions_and_arithmetic_unchanged=True,
        actual_replay_peak_RSS_bytes=a['peak_RSS_bytes'],resource_cap_bytes=512*1024**2,
        new_GPU_seconds=0,new_fits=0))
    save(run/'curation.json',dict(status='completed_and_all_actual_query_classes_exported',
        interpretation=str(out.relative_to(ROOT)),input_hashes=pins,
        CPU_seconds=time.monotonic()-start,new_GPU_seconds=0,new_fits=0,
        positive_covariance_change_actual_query_classes=positive))
    print(json.dumps(dict(interpretation=str(out.relative_to(ROOT)),
                         positive_covariance_change_actual_query_classes=positive,
                         held_source_correct=summary_source['correct'],
                         held_teacher_only_correct=summary_source['teacher_only_correct']),ensure_ascii=False))


if __name__=='__main__':main()
