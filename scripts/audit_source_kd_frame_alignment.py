"""Independent algebra/aggregate audit; no text/image forward or readout fitting."""
import time
import numpy as np
from source_visual_relation_kd import ROOT, read, write, sha, timer


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.sqrt(np.einsum('ij,ij->i',x,x))[:,None]


def main():
    timer(120)
    start = time.monotonic()
    run = ROOT/'experiments/runs/20261023T045809_125768Z_source_visual_relation_kd'
    result = read(run/'frame_alignment.json')
    cfg = read(run/'registration.json')['config']
    with np.load(ROOT/cfg['source_run']/'source_features.npz') as z:
        native = {s:unit(z[s+'_X']) for s in ['train','validation']}
    with np.load(run/'source_frame_rotations.npz') as z:
        rotations = {arm:z[arm] for arm in ['real','shuffle']}
    source = {}
    for arm,rotation in rotations.items():
        with np.load(run/f'source_{arm}_features.npz') as z:
            original = unit(z['train'])
            residual = original@rotation-native['train']
        correlation = original.T@native['train']
        stationary = rotation.T@correlation
        assert np.max(np.abs(stationary-stationary.T)) < 1e-9
        minimum_eigenvalue = float(np.linalg.eigvalsh((stationary+stationary.T)/2)[0])
        assert minimum_eigenvalue > -1e-8
        actual = float(np.einsum('ij,ij->',residual,residual)/len(residual))
        trace_form = float(2-2*np.trace(stationary)/len(residual))
        assert abs(actual-trace_form)<1e-12
        assert abs(actual-result['source_metrics'][arm]['splits']['train']['mean_squared_distance_after'])<1e-12
        source[arm] = dict(orthogonal_Procrustes_stationary_PSD=True,
                           stationarity_min_eigenvalue=minimum_eigenvalue,
                           trace_objective_difference=abs(actual-trace_form))
    tasks = read(run/'tasks.json')
    records = {(r['task_id'],r['condition']):r for r in read(run/'target_records.json')}
    result_by = {r['task_id']:r for r in result['per_task_rows']}
    maximum_raw_gram,maximum_centered_gram = 0.0,0.0
    for task in tasks:
        with np.load(task['cached']['output']) as z:
            native_target=unit(z['frozen_F'])
        for arm,rotation in rotations.items():
            record = records[task['task_id'],arm]
            path = run/record['output']
            assert sha(path)==record['output_sha256']
            with np.load(path) as z:
                x=unit(z['frozen_features'])
            y=x@rotation
            raw_error=float(np.max(np.abs(x@x.T-y@y.T)))
            cx=x-x[:25].mean(0);cy=y-y[:25].mean(0)
            # Normalized support-centered kernels determine the existing ridge readout.
            cx/=np.sqrt(np.square(cx[:25]).sum()/25)
            cy/=np.sqrt(np.square(cy[:25]).sum()/25)
            center_error=float(np.max(np.abs(cx@cx.T-cy@cy.T)))
            assert raw_error<1e-10 and center_error<1e-10
            maximum_raw_gram=max(maximum_raw_gram,raw_error)
            maximum_centered_gram=max(maximum_centered_gram,center_error)
            difference=x-native_target
            mse_before=float(np.einsum('ij,ij->',difference,difference)/100)
            assert abs(mse_before-result_by[task['task_id']]['geometry'][arm]['mean_squared_distance_before'])<1e-12
    for name,aggregate in result['approximate_CPU_text_accuracy'].items():
        total=sum(int(row['query_correct'][name]) for row in result['per_task_rows'])
        assert abs(aggregate['mean_pp']-total/60)<1e-12
        for dataset,value in aggregate['by_dataset_pp'].items():
            count=sum(int(row['query_correct'][name]) for row in result['per_task_rows'] if row['dataset']==dataset)
            assert abs(value-count/15)<1e-12
    audit=dict(status='passed_algebra_and_aggregate_audit',source_optimality=source,
               target_task_conditions=160,target_raw_Gram_max_abs=maximum_raw_gram,
               target_support_centered_normalized_Gram_max_abs=maximum_centered_gram,
               all_classification_count_aggregates_reconciled=True,
               target_geometry_aggregation='Every displayed field is mean of per-task fields;mean removed fractions need not equal1-ratioofmean squared distances.',
               pooled_distance_removed_fraction={arm:1-result['target_geometry'][arm]['all']['mean_squared_distance_after']/result['target_geometry'][arm]['all']['mean_squared_distance_before'] for arm in rotations},
               scope='Independent Procrustes optimality and kernel invariance checks plus aggregate accounting. No independent text-forward reproduction or postrotation adaptation audit claimed.',
               result_sha256=sha(run/'frame_alignment.json'),script_sha256=sha(__file__),
               CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_fits=0,new_classifier_fits=0,goal_complete=False)
    write(run/'frame_alignment_audit.json',audit)
    print(audit)


if __name__=='__main__':
    main()
