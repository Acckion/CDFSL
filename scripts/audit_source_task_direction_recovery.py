"""Verify the numerical-only recovery after the original independent score audit."""
import argparse
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    reg=read(run/'recovery_registration.json');assert read(run/'audit.json')['status'].startswith('passed_')
    for f,h in reg['input_hashes'].items():assert sha(f)==h,f
    process=read(run/'process.json');assert process['status']=='completed'
    old=read(run/'attempt01_process.json');cfg=read(run/'registration.json')['config']
    assert abs(process['wall_seconds']-old['wall_seconds']-process['recovery_wall_seconds'])<.01
    assert process['wall_seconds']<=cfg['budget']['GPU_total_seconds']
    smoke=read(run/'gpu_smoke.json');assert smoke['baseline_replays_reused_from']=='attempt01_gpu_smoke.json' and smoke['new_baseline_training_fits']==0
    stress=smoke['source_smokes'][0]['overflow_stress']
    assert stress['status']=='passed' and stress['AMP_retry_count']>0 and stress['all_retries_same_forward_loss'] and stress['all_retries_parameter_optimizer_unchanged']
    assert stress['max_adapter_error']<=stress['adapter_atol']
    counts={}
    for c in cfg['source']['conditions']:
        r=read(run/f'source_{c}_record.json');assert r['successful_optimizer_steps_range']==[512,512] and r['steps']==512
        assert r['AMP_retry_count']==len(r['AMP_retries']) and np.isfinite(r['gradient_norms']).all()
        for retry in r['AMP_retries']:
            assert retry['scale_after']==retry['scale_before']/2 and retry['nonfinite_names'] and not retry['missing_gradients']
            assert retry['parameters_unchanged'] and retry['optimizer_steps_unchanged'] and retry['same_forward_loss']
        counts[c]=r['AMP_retry_count']
    result=dict(status='passed_same_batch_RNG_optimizer_and_total_budget_recovery_audit',formal_AMP_retry_counts=counts,
                forced_overflow_smoke=stress,original_failed_process_seconds=old['wall_seconds'],
                recovery_process_seconds=process['recovery_wall_seconds'],total_process_seconds=process['wall_seconds'],
                new_baseline_replay_fits=0,original_baseline_replay_fits=4,skipped_prescribed_source_updates=0,
                failed_partial_update_count='Not recorded in the interrupted original attempt;not fabricated.',
                registration_sha256=sha(run/'recovery_registration.json'),main_audit_sha256=sha(run/'audit.json'),script_sha256=sha(__file__),goal_complete=False)
    write(run/'recovery_audit.json',result)
    path=ROOT/'experiments/results/source_task_direction_kd_20261023.json';cur=read(path)
    cur['numerical_recovery']=result;cur['recovery_audit_sha256']=sha(run/'recovery_audit.json');write(path,cur);print(result)


if __name__=='__main__':main()
