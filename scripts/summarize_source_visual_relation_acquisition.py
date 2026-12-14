"""Finish the prespecified source-acquisition evidence unit while target fits run."""
import argparse
from datetime import datetime, timezone
import json
import sys
import time
import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer
from analyze_source_visual_relation_kd import feature_metrics
from audit_source_visual_relation_kd_aggregate import source_stats
from audit_source_visual_relation_kd import ridge as independent_ridge
from run_observer_readout_match import ridge, processed


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    reg=read(run/'registration.json');cfg=reg['config'];start=time.monotonic();timer(180)
    state=read(run/'state.json');assert state['source_conditions_completed']==['real','shuffle']
    analysis_registration=read(run/'analysis_registration.json')
    assert sha(ROOT/'scripts/analyze_source_visual_relation_kd.py')==analysis_registration['analysis_source_sha256']
    assert sha(analysis_registration['source_task_path'])==analysis_registration['source_task_sha256']
    aggregate_reg=read(run/'aggregate_audit_registration.json');assert sha(ROOT/aggregate_reg['source'])==aggregate_reg['sha256']
    with np.load(ROOT/cfg['source_run']/'source_features.npz') as z:features={'baseline':{s:z[s+'_X'].copy() for s in ['train','validation']}}
    with np.load(ROOT/cfg['qwen_run']/'source_qwen_features.npz') as z:teacher={s:z[s+'_V'].copy() for s in ['train','validation']}
    records={}
    for condition in ['real','shuffle']:
        record=read(run/f'source_{condition}_record.json');records[condition]=record
        assert record['steps']==1024 and record['frozen_parameters_exact'] and record['merged_feature_bitexact']
        assert len(record['trainable_names'])==72 and not record['source_labels_passed'] and not record['target_images_passed']
        assert len(record['losses'])==len(record['gradient_norms'])==1024
        assert np.isfinite(record['losses']).all() and np.isfinite(record['gradient_norms']).all() and min(record['gradient_norms'])>0
        for file,h in record['output_hashes'].items():assert sha(run/file)==h
        with np.load(run/f'source_{condition}_features.npz') as z:features[condition]={s:z[s].copy() for s in ['train','validation']}
    metrics={};max_metric_error=0
    for split,n in [('train',2048),('validation',256)]:
        batches=np.random.default_rng(20261026).permutation(n).reshape(-1,16);metrics[split]={}
        for condition in ['baseline','real','shuffle']:
            m=feature_metrics(features[condition][split],teacher[split],batches)
            independent=source_stats(features[condition][split],teacher[split])
            for k,v in m.items():
                max_metric_error=max(max_metric_error,abs(v-independent[k]));np.testing.assert_allclose(v,independent[k],atol=1e-12,rtol=1e-10)
            metrics[split][condition]=m
    tasks=[t for t in read(analysis_registration['source_task_path']) if t['split']=='validation'];assert len(tasks)==96
    truth=np.repeat(np.arange(5),5);rows=[]
    for t in tasks:
        ids=t['uniform']['rows'];counts={}
        for condition in ['baseline','real','shuffle','teacher']:
            f=teacher['validation'] if condition=='teacher' else features[condition]['validation']
            s=ridge(processed(f[ids]));independent=independent_ridge(f[ids])
            np.testing.assert_allclose(s,independent,atol=1e-10,rtol=0)
            np.testing.assert_array_equal(s.argmax(1),independent.argmax(1))
            counts[condition]=int((s[25:].argmax(1)==truth).sum())
        rows.append(dict(task_id=t['task_id'],focal_class=t['focal_class'],query_count=25,correct=counts))
    counts={k:sum(r['correct'][k] for r in rows) for k in rows[0]['correct']}
    output=dict(status='completed_independently_recomputed_source_unit',date='2026-10-23',run=args.run,
                source_protocol=cfg['source'],source_feature_metrics=metrics,source_validation_query_assignments=2400,
                source_validation_correct=counts,source_validation_accuracy_pct={k:v/24 for k,v in counts.items()},
                source_validation_rows=rows,source_neural_fits=2,source_neural_seconds=sum(r['runtime_seconds'] for r in records.values()),
                four_domain_native_replays=read(run/'gpu_smoke.json')['baseline_replays'],
                maximum_metric_recompute_error=max_metric_error,CPU_seconds=time.monotonic()-start,
                target_query_outcomes_read=False,target_classification_pending=True,
                scope='Source class-disjoint acquisition diagnostic only. Same-domain source tasks reuse256images. No target-domain improvement, knowledge retention, new-method or independent-confirmation claim.',
                artifacts={f:sha(run/f) for f in ['registration.json','analysis_registration.json','gpu_smoke.json','source_real_record.json','source_shuffle_record.json']},
                goal_complete=False)
    write(run/'source_acquisition.json',output)
    write(ROOT/'experiments/results/source_visual_relation_acquisition_20261023.json',output)
    lines=['dataset_or_split\tcondition\trelation_MSE\tcentered_CKA\tcentered_energy\tsource_validation_correct\tsource_validation_total']
    for split in ['train','validation']:
        for condition in ['baseline','real','shuffle']:
            m=metrics[split][condition]
            lines.append('\t'.join(map(str,[split,condition,m['mean_batch_relation_MSE'],m['centered_linear_CKA'],m['centered_feature_energy'],counts[condition] if split=='validation' else '',2400 if split=='validation' else ''])))
    (ROOT/'experiments/results/source_visual_relation_acquisition_20261023.tsv').write_text('\n'.join(lines)+'\n')
    import signal
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:output[k] for k in ['source_feature_metrics','source_validation_correct','source_validation_accuracy_pct','source_neural_seconds','maximum_metric_recompute_error','CPU_seconds']},ensure_ascii=False))


if __name__=='__main__':main()
