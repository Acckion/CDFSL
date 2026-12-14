"""Audit FP32 source training,original deployment dtypes,and cumulative resources."""
import argparse
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    reg=read(run/'canonical_recovery_registration.json');assert read(run/'audit.json')['status'].startswith('passed_')
    for f,h in reg['input_hashes'].items():assert sha(f)==h,f
    process=read(run/'process.json');old=read(run/'attempt04_process.json');cfg=read(run/'registration.json')['config'];assert process['status']=='completed'
    assert abs(process['wall_seconds']-old['wall_seconds']-process['canonical_recovery_wall_seconds'])<.01 and process['wall_seconds']<=cfg['budget']['GPU_total_seconds']
    smoke=read(run/'gpu_smoke.json');assert smoke['actual_source_precision']=='FP32train/originalCLIPmixeddeployment' and smoke['new_baseline_training_fits']==0
    assert smoke['checkpoint']['source_precision']=='FP32' and smoke['checkpoint']['status']=='passed'
    hom=smoke['source_smokes'][0]['FP32_scale_homogeneity'];assert hom['status']=='passed'
    for c in cfg['source']['conditions']:
        r=read(run/f'source_{c}_record.json');assert r['successful_optimizer_steps_range']==[512,512] and r['steps']==512
        assert r['canonical_storage_quantization'] is True
        assert r['source_forward_precision']=='FP32' and r['source_deployment_precision']=='original_CLIP_mixed_precision' and r['source_AMP_enabled'] is False and r['source_loss_scale']==1
        assert np.isfinite(r['gradient_norms']).all() and r['merged_feature_bitexact'] and r['deployment_base_parameters_bitexact']
    result=dict(status='passed_FP32_source_canonical_deployment_and_total_budget_audit',source_precision='FP32train/originalCLIPmixeddeploy',target_precision='Original unchanged mixed precision',
          total_process_seconds=process['wall_seconds'],prior_four_attempt_seconds=old['wall_seconds'],FP32_attempt_seconds=process['canonical_recovery_wall_seconds'],
          FP32_scale_homogeneity=hom,new_baseline_replay_fits=0,original_baseline_replay_fits=4,
          incomplete_first_attempt_updates='Unknown;not fabricated.',discarded_numerical_attempts=4,
          registration_sha256=sha(run/'canonical_recovery_registration.json'),main_audit_sha256=sha(run/'audit.json'),script_sha256=sha(__file__),goal_complete=False)
    write(run/'canonical_recovery_audit.json',result);path=ROOT/'experiments/results/source_task_direction_kd_20261023.json';cur=read(path)
    cur['actual_source_precision']='FP32train/originalCLIPmixeddeploy';cur['numerical_amendment']=result;cur['canonical_recovery_audit_sha256']=sha(run/'canonical_recovery_audit.json');write(path,cur);print(result)


if __name__=='__main__':main()
