"""Verify and curate the completed, fixed-model new-image diagnostic."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import signal
import time

from source_new_image_recovery import ROOT,read,sha,create,check


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args()
    run=(ROOT/args.run).resolve();start=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60s CPU curation cap')))
    signal.alarm(60);reg=check(run,full=True)
    a=read(run/'analysis.json');p=read(run/'process.json');recovery=read(run/'recovery_registration.json')
    assert p['status']=='completed' and p['CPU_analysis_exit_code']==0
    total=p['GPU_process_seconds']+recovery['original_GPU_seconds'];assert total<=1500
    original_process=read(ROOT/recovery['original_run']/'process.json')
    assert p['peak_observed_GPU_MiB']<=2.75*1024 and p['peak_child_RSS_bytes']<=6*1024**3
    assert not Path('/proc',str(p['supervisor_pid'])).exists()
    assert all(not Path('/proc',str(s['pid'])).exists() for s in p['stages'])
    assert a['independent_primal_solutions']==2304 and a['primary_image_bootstrap_integer_scalar_replayed']
    assert a['CPU_seconds']<=300 and len(a['rows'])==384
    models=read(run/'frozen_models.json');smoke=read(run/'qwen-smoke_receipt.json');actual=read(run/'qwen-extract_receipt.json')
    assert smoke['before_parameter_hash']==smoke['after_parameter_hash']==actual['before_parameter_hash']==actual['after_parameter_hash']==models['Qwen']['parameter_hash']
    for item in read(run/'features_frozen_before_correctness.json')['banks'].values():
        assert sha(run/item['path'])==item['sha256']
    names=reg['config']['banks'];table=[]
    for mode,summary in a['summary'].items():
        for scope in ['focal','full']:
            value=summary[scope]
            for method in names:
                ci=summary['focal_image_block_descriptive_CI95_percent'][method] if scope=='focal' else [None,None]
                table.append(dict(dataset='miniImageNet',split='validation_new_images_same_classes',competitors=mode,
                    query_scope=scope,method=method,accuracy_percent=value['accuracy_percent'][method],
                    correct=value['correct'][method],query_allocations=value['query_allocations'],unique_query_images=3584,
                    conditional_image_CI95_low=ci[0],conditional_image_CI95_high=ci[1],
                    rescued_native_errors=value['rescues'][method],damaged_native_successes=value['damage'][method]))
            for reference in ['ce_kd_self','ce_labels','ce_kd_shuffle']:
                pair=value['pairs']['ce_kd_real_minus_'+reference]
                assert pair['wins']-pair['losses']==value['correct']['ce_kd_real']-value['correct'][reference]
    assert len(table)==24
    path=ROOT/'experiments/results/source_new_image_evaluation_accuracy_20261024.tsv';assert not path.exists()
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(table[0]),delimiter='\t');writer.writeheader();writer.writerows(table)
    out=dict(status='completed_and_curated_new_image_source_diagnostic',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),primary_uniform_focal=a['primary_uniform_focal'],summary=a['summary'],
        context_interactions=a['secondary_context_interactions'],unique_new_query_images=3584,
        dataset_classes=16,classes_previously_exposed=True,
        resources=dict(original_failed_GPU_seconds=recovery['original_GPU_seconds'],recovery_GPU_seconds=p['GPU_process_seconds'],
            cumulative_GPU_seconds=total,registered_total_GPU_cap_seconds=1500,
            first_attempt_resource_violation=original_process['resource_violation'],
            first_attempt_peak_child_RSS_bytes=original_process['peak_child_RSS_bytes'],
            recovery_peak_observed_GPU_MiB=p['peak_observed_GPU_MiB'],recovery_peak_child_RSS_bytes=p['peak_child_RSS_bytes'],
            CPU_analysis_seconds=a['CPU_seconds']),
        frozen_model_and_readout_contract=reg['config']['model_contract'],
        interpretation_limits=['Primary intervals resample unique query identities within fixed classes, retaining all12support contexts. They condition on the chosen16classes,supports,and checkpoint;not training-seed or new-class confidence.',
            'The4096-image pool avoids the audited recorded identities. Class categories were exposed,and pretraining or unrecorded external exposure is not ruled out.',
            'Teacher matching,classification utility and teacher-exclusive acquisition remain different claims. Report all8cells and rescue/damage costs,including shuffle and self controls.',
            'Source frozen-visual-ridge outcomes are not final targetjointCoOp+LoRA results or four-domain improvements. No new method,checkpoint selection or training followed these outcomes.',
            'The first attempt failed during Qwen loading before new-image features;streamed loading retained the complete model parameter hash and old feature parity. Its time is included in the original budget.'],
        table=str(path.relative_to(ROOT)),table_sha256=sha(path),curator_sha256=sha(Path(__file__)),
        curation_CPU_seconds=time.monotonic()-start,new_target_fits=0,new_neural_fits=0,
        new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(run/'curation.json',out)
    create(ROOT/'experiments/results/source_new_image_evaluation_interpretation_20261024.json',out)
    print(json.dumps(dict(status=out['status'],primary=out['primary_uniform_focal'],
        focal_accuracy={mode:out['summary'][mode]['focal']['accuracy_percent'] for mode in out['summary']},
        cumulative_GPU_minutes=total/60),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
