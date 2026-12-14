"""Original endpoint audit with an explicitly approved time cap,plus full lineage."""
import argparse
import copy
import numpy as np

import audit_source_task_direction_kd as endpoint
from source_visual_relation_kd import ROOT, read, write, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    args = p.parse_args()
    run = ROOT/args.run
    reg = read(run/'budget_resume_registration.json')
    for f, h in reg['input_hashes'].items():
        assert sha(f) == h, f
    approval = read(run/'budget_extension_user_approval.json')
    assert approval['approved_by'] == 'user' and approval['explicit_reply']
    assert approval['approved_total_seconds'] == reg['approved_total_seconds']
    assert 9000 < reg['approved_total_seconds'] <= 12600
    original_check = endpoint.check

    def check_with_approved_resource_cap(path, full=False):
        original = original_check(path, full)
        amended = copy.deepcopy(original)
        amended['config']['budget']['GPU_total_seconds'] = reg['approved_total_seconds']
        return amended

    endpoint.check = check_with_approved_resource_cap
    endpoint.main()
    process = read(run/'process.json')
    old = read(run/'budget_parent_process.json')
    attempt04 = read(run/'attempt04_process.json')
    assert old['status'] == 'failed' and old.get('resource_violation') == 'total_wall_time'
    assert abs(old['wall_seconds']-attempt04['wall_seconds']-old['canonical_recovery_wall_seconds']) < .01
    assert abs(process['wall_seconds']-old['wall_seconds']-process['budget_resume_wall_seconds']) < .01
    assert process['wall_seconds'] <= reg['approved_total_seconds']
    assert reg['prior_total_process_seconds'] == old['wall_seconds']
    prefix = read(run/'pre_resume_target_records.json')
    records = read(run/'target_records.json')
    assert len(prefix) == reg['completed_target_prefix']
    assert records[:len(prefix)] == prefix and len(records) == 240
    smoke = read(run/'budget_resume_gpu_smoke.json')
    assert smoke['status'] == 'passed' and smoke['all_four_outputs_bitexact']
    assert smoke['initial_adapters_bitexact'] and smoke['steps'] == 100
    numerical = read(run/'canonical_recovery_registration.json')
    for f, h in numerical['input_hashes'].items():
        assert sha(f) == h, f
    g = read(run/'gpu_smoke.json')
    assert g['actual_source_precision'] == 'FP32train/originalCLIPmixeddeployment'
    assert g['checkpoint']['source_precision'] == 'FP32'
    assert g['source_smokes'][0]['FP32_scale_homogeneity']['status'] == 'passed'
    cfg = read(run/'registration.json')['config']
    for c in cfg['source']['conditions']:
        r = read(run/f'source_{c}_record.json')
        assert r['steps'] == 512 and r['successful_optimizer_steps_range'] == [512, 512]
        assert r['source_forward_precision'] == 'FP32' and r['source_AMP_enabled'] is False
        assert r['source_loss_scale'] == 1 and r['canonical_storage_quantization']
        assert r['merged_feature_bitexact'] and r['deployment_base_parameters_bitexact']
        assert np.isfinite(r['gradient_norms']).all()
    result = dict(status='passed_FP32_numerical_lineage_and_explicit_budget_resume_audit',
        original_total_budget_seconds=9000, approved_total_budget_seconds=reg['approved_total_seconds'],
        actual_total_process_seconds=process['wall_seconds'],
        prior_four_numerical_attempt_seconds=attempt04['wall_seconds'],
        first_formal_process_seconds=old['canonical_recovery_wall_seconds'],
        continuation_process_seconds=process['budget_resume_wall_seconds'],
        original_cap_monitor_latency_seconds=reg['cap_monitor_latency_seconds'],
        completed_prefix_preserved=len(prefix), final_target_fits=240,
        source_fits_repeated=0, extra_target_parity_replay_fits=1,
        original_baseline_parity_fits=4, abandoned_numerical_attempts=4,
        endpoint_audit='Original pinned endpoint audit executed;only its resource-cap check '
            'uses the explicit approved amendment. Scientific checks/contrasts unchanged.',
        numerical_audit='This combined auditor replaces the original numerical budget identity '
            'with two documented process segments;no original inputs falsified.',
        approval_sha256=sha(run/'budget_extension_user_approval.json'),
        budget_registration_sha256=sha(run/'budget_resume_registration.json'),
        canonical_registration_sha256=sha(run/'canonical_recovery_registration.json'),
        endpoint_audit_sha256=sha(run/'audit.json'), script_sha256=sha(__file__), goal_complete=False)
    write(run/'budget_resume_audit.json', result)
    # Existing fixed addenda require this numerical-audit location.
    assert not (run/'canonical_recovery_audit.json').exists()
    write(run/'canonical_recovery_audit.json', result)
    cur_path = ROOT/'experiments/results/source_task_direction_kd_20261023.json'
    cur = read(cur_path)
    cur['actual_source_precision'] = 'FP32train/originalCLIPmixeddeploy'
    cur['resource_and_numerical_amendment'] = result
    cur['canonical_recovery_audit_sha256'] = sha(run/'canonical_recovery_audit.json')
    write(cur_path, cur)
    print(result)


if __name__ == '__main__':
    main()
