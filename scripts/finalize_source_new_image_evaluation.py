"""Verify and curate the completed fixed-model source image diagnostic.

No model forward, training, new readout, or statistical test is performed here.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261024T125943_476491Z_source_new_image_recovery'
ORIGINAL = ROOT / 'experiments/runs/20261024T122628_273813Z_source_new_image_evaluation'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    for name in ['registration.json', 'execution_registration.json', 'clip-smoke_receipt.json']:
        assert (RUN / name).read_bytes() == (ORIGINAL / name).read_bytes(), name
    for name in ['execution_registration.json', 'recovery_registration.json']:
        for path, expected in read(RUN / name)['code_hashes'].items():
            assert sha(Path(path)) == expected, path
    smoke = read(RUN / 'all_model_smokes.json')
    assert smoke['status'] == 'passed' and smoke['all_six_banks']
    for rec in read(RUN / 'features_frozen_before_correctness.json')['banks'].values():
        assert sha(RUN / rec['path']) == rec['sha256'], rec['path']
    frozen = read(RUN / 'scores_frozen_before_correctness_join.json')
    assert frozen['score_arrays'] == 2304
    assert sha(RUN / 'scores.npz') == frozen['sha256']
    a = read(RUN / 'analysis.json')
    assert a['independent_primal_solutions'] == 2304
    assert a['max_primal_dual_error'] < 1e-10
    assert a['primary_image_bootstrap_integer_scalar_replayed']
    assert max(a['scalar_replay_max_errors'].values()) < 1e-10
    process = read(RUN / 'process.json')
    failed = read(ORIGINAL / 'process.json')
    assert process['status'] == 'completed' and process['CPU_analysis_exit_code'] == 0
    pids = [process['supervisor_pid']] + [s['pid'] for s in process['stages']]
    alive = {}
    for pid in pids:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            alive[str(pid)] = False
        else:
            alive[str(pid)] = True
    assert not any(alive.values()), alive
    c = read(RUN / 'curation.json')
    page = read(RUN / 'page_receipt.json')
    assert page['readback_exact']
    assert sha(ROOT / c['table']) == c['table_sha256']
    assert sha(ROOT / 'scripts/curate_source_new_image_evaluation.py') == c['curator_sha256']
    cumulative = failed['GPU_process_seconds'] + process['GPU_process_seconds']
    assert cumulative <= 1500
    assert process['peak_child_RSS_bytes'] <= 6 * 1024**3
    assert process['peak_observed_GPU_MiB'] <= 2.75 * 1024
    names = [
        'registration.json', 'execution_registration.json', 'recovery_registration.json',
        'process.json', 'all_model_smokes.json', 'features_frozen_before_correctness.json',
        'scores_frozen_before_correctness_join.json', 'analysis.json', 'curation.json',
        'all_cell_contribution_registration.json', 'all_cell_contributions.json', 'page_receipt.json',
    ]
    artifacts = {str((RUN / n).relative_to(ROOT)): sha(RUN / n) for n in names}
    for n in [
        'source_new_image_evaluation_20261024.json',
        'source_new_image_evaluation_interpretation_20261024.json',
        'source_new_image_evaluation_accuracy_20261024.tsv',
        'source_new_image_all_cell_contributions_20261024.json',
    ]:
        p = ROOT / 'experiments/results' / n
        artifacts[str(p.relative_to(ROOT))] = sha(p)
    artifacts[str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    utc = datetime.now(timezone.utc).isoformat()
    receipt = dict(
        UTC=utc, status='completed_and_curated', run=str(RUN.relative_to(ROOT)),
        original_failed_attempt=str(ORIGINAL.relative_to(ROOT)),
        scientific_registration_preserved_exactly=True,
        pinned_code_hashes_verified=True, six_feature_bank_hashes_verified=True,
        all_2304_score_arrays_hash_verified=True,
        all_2304_primal_readouts_verified=True, primary_bootstrap_scalar_replayed=True,
        unique_new_query_images=3584, previously_exposed_validation_classes=16,
        original_GPU_seconds=failed['GPU_process_seconds'],
        recovery_GPU_seconds=process['GPU_process_seconds'],
        cumulative_GPU_seconds=cumulative, registered_GPU_cap_seconds=1500,
        cumulative_GPU_time_cap_met=True, recovery_memory_caps_met=True,
        original_attempt_host_RSS_violation_preserved=True,
        recovery_peak_GPU_MiB=process['peak_observed_GPU_MiB'],
        recovery_peak_host_RSS_bytes=process['peak_child_RSS_bytes'],
        CPU_analysis_seconds=a['CPU_seconds'], live_workers=alive,
        primary_uniform_focal=c['primary_uniform_focal'], page_record=page,
        artifact_sha256=artifacts, new_neural_fits=0, new_target_fits=0,
        new_method_claim=False, major_progress_claim=False, goal_complete=False,
    )
    write(RUN / 'completed_research_unit_receipt.json', receipt)
    chain_path = ROOT / 'experiments/results/kd_evidence_chain_20261020.json'
    chain = read(chain_path)
    question_keys = ['single_main_question', 'active_question', 'single_active_question',
                     'single_active_mechanism_question']
    questions = {k: chain[k] for k in question_keys}
    chain['source_new_image_precompletion_state_20261024'] = chain['active_research_unit']
    chain['source_new_image_previous_goal_turn_audit_20261024'] = chain['latest_goal_turn_audit']
    unit = dict(name='source_new_image_evaluation', status='completed_and_curated',
                run=str(RUN.relative_to(ROOT)), completion_receipt=str(
                    (RUN / 'completed_research_unit_receipt.json').relative_to(ROOT)),
                no_live_workers=True, GPU_session_id=None, CPU_session_id=None,
                actual_GPU_seconds=cumulative, registered_GPU_seconds=1500,
                new_neural_fits=0, new_target_fits=0, goal_complete=False)
    chain['active_research_unit'] = unit
    chain['last_completed_research_unit'] = unit
    chain['source_new_image_evaluation_completed_20261024'] = receipt
    chain['latest_page_record'] = page
    chain['latest_interpretation'] = 'experiments/results/source_new_image_evaluation_interpretation_20261024.json'
    chain['goal_execution_status'] = dict(status='active_research_new_image_evidence_curated',
        UTC=utc, objective_unchanged=True, new_method_selected=False,
        no_live_workers=True, goal_complete=False)
    chain['latest_goal_turn_audit'] = dict(UTC=utc, classification='progress',
        previous_goal_turn_classification='progress',
        new_evidence='Completed six fixed models on3584new unique source-validation query images;'
        'all2304readouts and both primary bootstrap intervals independently replayed. '
        'Real-self +0.146pp and real-labels +0.093pp remain inconclusive. '
        'Teacher-exclusive cases now210uniform/505similar allocations,117/212unique images;'
        'some extra corrections coexist with loss of label-only successes. '
        'All8cells exported without selecting a new primary or method. '
        'Original host-RSS failure and exact loading recovery preserved. Page310 verified.',
        no_live_workers=True, active_GPU_session=None,
        new_method_or_intervention_selected=None, major_progress_claim=False, goal_complete=False)
    chain['as_of_UTC'] = utc
    assert questions == {k: chain[k] for k in question_keys}
    write(chain_path, chain)
    print(json.dumps(dict(status=receipt['status'], cumulative_GPU_seconds=cumulative,
        no_live_workers=True, artifacts_verified=len(artifacts), page=page,
        goal_complete=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
