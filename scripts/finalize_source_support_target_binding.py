"""Archive the fixed three-arm study after independent numerical curation.

This does not launch fitting, select another condition, or change the live
supervisor. Its source-only algebra accounting completes the registered
deployment-objective report; it is not a replay of dropout training losses.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def logp(value):
    value = value - value.max(-1, keepdims=True)
    return value - np.log(np.exp(value).sum(-1, keepdims=True))


def source_objectives(run, names, analysis):
    """Common A-context endpoints, using two independent probability formulas."""
    with np.load(run / "source_original_schedule.npz") as data:
        old = data["teacher_directions"].reshape(-1, 5).astype(np.float64)
    with np.load(run / "teacher_context_targets.npz") as data:
        directions = {"Qwen5": old, **{key: data[key].reshape(-1, 5).astype(np.float64)
                                      for key in ["Qwen27", "CLIP27"]}}
    truth = np.tile(np.arange(5).repeat(5), 512)
    onehot = np.eye(5)[truth]
    rows = np.arange(len(truth))
    summaries, maximum, scalar_checks = {}, 0., 0
    with np.load(run / "seen_comparison_scores.npz") as data:
        for reference, direction in directions.items():
            lq = logp(4 * direction)
            q = np.exp(lq)
            mixed = (onehot + q) / 2
            assert np.array_equal(mixed.argmax(1), truth)
            lm = np.log(mixed)
            constant = (q * lq).sum(1) - 2 * (mixed * lm).sum(1)
            summaries[reference] = {}
            for name in names:
                score = data[name].reshape(-1, 5)
                lp = logp(8 * score)
                ce = -lp[rows, truth]
                kl = (q * (lq - lp)).sum(1)
                joint = ce + kl
                mixed_kl = (mixed * (lm - lp)).sum(1)
                residual = joint - 2 * mixed_kl - constant
                probability = np.exp(8 * score - (8 * score).max(1, keepdims=True))
                probability /= probability.sum(1, keepdims=True)
                alternate = -np.log(probability[rows, truth]) + (q * np.log(q / probability)).sum(1)
                np.testing.assert_allclose(joint, alternate, atol=2e-12, rtol=0)
                expected = analysis["source_acquisition"][name]["teacher_references"][reference]["full_KL"]
                assert abs(kl.mean() - expected) < 2e-12
                maximum = max(maximum, float(abs(residual).max()), float(abs(joint - alternate).max()))
                scalar_checks += len(truth)
                summaries[reference][name] = dict(mean_CE=float(ce.mean()), mean_teacher_KL=float(kl.mean()),
                    mean_CE_plus_teacher_KL=float(joint.mean()), mean_KL_to_mixed_target=float(mixed_kl.mean()),
                    correct=int((score.argmax(1) == truth).sum()))
    assert maximum < 2e-12
    return dict(summaries=summaries, max_identity_error=maximum, scalar_probability_checks=scalar_checks,
                source_A_contexts=512, query_allocations=12800,
                scope="Common original A contexts only; not the complete1024context training objective.",
                identity="CE(y,p)+KL(q||p)=2KL((onehot(y)+q)/2||p)+C(q,y)",
                mixed_target_top1_always_source_truth=True,
                boundary="Canonical merged deployment features and FP64 ridge scores. Training used FP32 and dropout; these are not exact training losses or evidence of optimizer convergence/failure.")


def main(run):
    begin = time.monotonic()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    reg, analysis, response, audit, process, state, page = [read(run / key) for key in [
        "registration.json", "analysis.json", "response.json", "curation.json", "process.json", "state.json", "page_receipt.json"]]
    remaining = min(10., reg["config"]["budget"]["CPU_analysis_seconds"] - process["CPU_analysis_total_seconds"])
    assert remaining > 0
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("remaining registered CPU analysis cap")))
    signal.setitimer(signal.ITIMER_REAL, remaining)
    conditions = reg["config"]["source"]["conditions"]
    assert conditions == ["raw_ce_kd_support_matched", "raw_ce_kd_support_crossed", "raw_ce_kd_support_rich27"]
    assert analysis["status"] == "completed_balanced_support_target_attachment"
    assert response["status"] == "paired_reference_responses_complete"
    assert process["status"] == "completed" and process["CPU_analysis_exit_code"] == 0
    assert state["source_conditions_completed"] == conditions and state["status"] == "features_complete"
    assert state["no_active_GPU_job"] and not state["failures"]
    assert process["GPU_process_seconds"] <= 4500 and process["peak_observed_GPU_MiB"] <= 2816
    assert audit["status"] == "independently_curated"
    assert audit["analysis_sha256"] == sha(run / "analysis.json")
    assert audit["curator_sha256"] == sha(ROOT / "scripts/curate_source_support_target_binding.py")
    assert audit["response_audit"]["response_sha256"] == sha(run / "response.json")
    assert audit["scalar_new_query_classifications"] == 1290240
    assert audit["response_audit"]["all_response_values"] == 334848
    assert audit["independent_frequency_bootstrap_intervals"] == 42
    assert sha(ROOT / audit["table"]) == audit["table_sha256"]
    assert page["page_id"] == "page_6ac3de6c4d6481918242dc9b30133dbe" and page["readback_exact"]
    assert page["kind"] == "completed_support_target_binding_results"
    watched = {"source_support_target_binding.py", "source_support_target_binding_analysis.py",
               "source_support_target_binding_response.py", "curate_source_support_target_binding.py"}
    live = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            args = (path / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if any(Path(value).name in watched for value in args):
                live.append(path.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    assert not live, live
    receipt_path = run / "completed_research_unit_receipt.json"
    result_path = RESULTS / "source_support_target_binding_20261025.json"
    note_path = RESULTS / "source_support_target_binding_mechanism_note_20261025.json"
    assert not any(path.exists() for path in [receipt_path, result_path, note_path])
    M, X, R = conditions
    focal = analysis["summary"]["uniform"]["focal"]
    comparisons = analysis["summary"]["uniform"]["comparisons"]
    primary = analysis["primary_uniform_focal"]
    assert set(primary) == {M + "__minus__" + X, M + "__minus__" + R}
    # Complete the predeclared deployment CE+KL accounting on a common source reference.
    acquisition_names = ["baseline", "raw_ce_labels", "raw_ce_kd_real", *conditions]
    objectives = source_objectives(run, acquisition_names, analysis)
    now = datetime.now(timezone.utc).isoformat()
    resources = dict(GPU_seconds_including_smoke_and_extraction=process["GPU_process_seconds"],
        GPU_seconds_cap=4500, peak_observed_GPU_MiB=process["peak_observed_GPU_MiB"],
        peak_child_RSS_bytes=process["peak_child_RSS_bytes"], CPU_prepare_seconds=reg["CPU_prepare_seconds"],
        CPU_base_analysis_seconds=analysis["CPU_seconds"], CPU_response_analysis_seconds=response["CPU_seconds"],
        CPU_supervised_analysis_wall_seconds=process["CPU_analysis_total_seconds"],
        CPU_independent_audit_seconds=audit["CPU_seconds"], CPU_final_accounting_cap_seconds=remaining,
        new_source_fits=3, updates_per_fit=1024, new_target_fits=0, no_live_workers=True)
    boundaries = [
        "Single source seed and exposed16-class validation;3584unique focalqueryimages each reused across12contexts. Conditional bootstrap intervals do not include seed or class variation. No independent confirmation.",
        "Matched/crossed preserve the full per-query teacher target multiset and quality; both use valid teachers for the same classes. Their difference isolates attachment consequences in this finite program, not one unique internal mechanism.",
        "Matched minus crossed does not establish matched minus trained probability mean. Crossing may itself be harmful. Rich27 is not the mean of the two5reference teachers.",
        "Support identities change while the true class set and label order remain fixed. Ideal full-knowledge invariance can be appropriate; retained responses may be uncertainty or regularization rather than new semantic rules.",
        "Coupling includes confidence/weight and class-response effects; it is scale sensitive. Report centered coupling, cosine, amplitude, accuracy, oldteacher error costs and correction retention separately. No causal mediation claim.",
        "Allthree new arms use1024updates. Old512update students, including the stronger normalizedCE model, are descriptive anchors and not budget-matched superiority baselines.",
        "Source acquisition on originalAcontexts is a deployed fixed-readout measurement; it does not establish the exact training trajectory or complete paired-context fitting.",
        "Only visualqkvLoRA was trained, with CoOp/text/base frozen and SDR off. This is not the joint target CoOp+LoRA baseline; no four-target gain is established.",
        "No new teacher family, mean-target control, projection, seed, coefficient, checkpoint, horizon or target adaptation is selected automatically. Inconclusive intervals do not reject the broad teacher route."
    ]
    keys = ["summary", "source_acquisition", "source_correct_counts", "fixed_teacher_error_partitions",
            "teacher_exclusive_retention", "independent_primal_solutions", "max_primal_dual_error", "legacy_event_replays"]
    payload = dict(UTC=now, run=str(run.relative_to(ROOT)), status="completed_and_independently_curated",
        primary_uniform_focal=primary, **{key: analysis[key] for key in keys},
        paired_reference_response=response, source_deployment_joint_objectives=objectives,
        resources=resources, independent_curation=audit, page_record=page,
        boundaries=boundaries, independent_confirmation=False, new_method_claim=False,
        major_progress_claim=False, goal_complete=False)
    priority = primary[M + "__minus__" + X]
    note = dict(UTC=now, status="completed_three_arm_finite_source_attachment_control",
        run=str(run.relative_to(ROOT)), result=str(result_path.relative_to(ROOT)),
        new_image_accuracy_percent=focal["accuracy_percent"], paired_primary_contrasts=primary,
        matched_control_wins_losses={key: comparisons[key] for key in primary},
        teacher_error_partitions=analysis["fixed_teacher_error_partitions"],
        teacher_exclusive_retention=analysis["teacher_exclusive_retention"],
        reference_response=response["summaries"],
        response_contrasts_secondary=response["novel_image_specific_contrasts"],
        source_deployment_joint_objectives=objectives,
        priority_reference=dict(point_and_interval_rule="matched-crossed>=0.2pp with positive97.5percent conditional interval",
            met=priority["mean_pp"] >= .2 and priority["conditional_image_CI97_5"][0] > 0,
            meaning="Resource reference only; neither sufficient evidence of a method nor a broad stop rule."),
        boundaries=boundaries, resources=resources, page_record=page,
        interpretation_addendum=str((run / "pre_outcome_interpretation_addendum.json").relative_to(ROOT)),
        literature=["docs/literature/source_support_target_binding_scope_20261025.json",
                    "docs/literature/reference_family_geometry_scope_20261025.json"],
        independent_confirmation=False, new_method_claim=False, major_progress_claim=False, goal_complete=False)
    # All guards and numerical checks precede the first durable output.
    resources["CPU_final_accounting_seconds_before_write"] = time.monotonic() - begin
    save(result_path, payload)
    save(note_path, note)
    artifacts = [run / key for key in ["registration.json", "target_contract.json", "gpu_smoke.json", "process.json",
        "state.json", "features_frozen_before_correctness.json", "scores_frozen_before_correctness_join.json",
        "analysis.json", "response.json", "curation.json", "page_receipt.json", "interpretation_math_proof.json",
        "pre_outcome_interpretation_addendum.json"]]
    artifacts += [run / ("source_" + name + "_record.json") for name in conditions]
    artifacts += [result_path, note_path, ROOT / audit["table"], Path(__file__).resolve()]
    receipt = dict(UTC=now, status="completed_and_curated", run=str(run.relative_to(ROOT)),
        evidence=str(note_path.relative_to(ROOT)), resources=resources, no_live_workers=True,
        closed_GPU_supervisor_session=read(run / "launch_receipt.json")["supervisor_session"],
        command=[sys.executable, *sys.argv], source_fits=3, new_target_fits=0,
        artifact_sha256={str(path.relative_to(ROOT)): sha(path) for path in artifacts}, page_record=page,
        independent_confirmation=False, new_method_claim=False, major_progress_claim=False, goal_complete=False)
    save(receipt_path, receipt)
    ledger_path = RESULTS / "kd_evidence_chain_20261020.json"
    ledger = read(ledger_path)
    aliases = {key: ledger[key] for key in ["single_main_question", "active_question", "single_active_question", "single_active_mechanism_question"]}
    assert len(set(aliases.values())) == 1
    ledger["support_target_binding_precompletion_state_20261025"] = ledger["active_research_unit"]
    ledger["support_target_binding_precompletion_goal_audit_20261025"] = ledger["latest_goal_turn_audit"]
    unit = dict(name="source_support_target_binding", status="completed_and_curated", run=str(run.relative_to(ROOT)),
        no_live_workers=True, GPU_session_id=None, CPU_session_id=None, resources=resources, goal_complete=False)
    ledger["active_research_unit"] = unit
    ledger["last_completed_research_unit"] = {**unit, "completion_receipt": str(receipt_path.relative_to(ROOT))}
    ledger["latest_interpretation"] = str(note_path.relative_to(ROOT))
    ledger["source_support_target_binding_completed_20261025"] = dict(result=str(result_path.relative_to(ROOT)),
        mechanism_note=str(note_path.relative_to(ROOT)), receipt=str(receipt_path.relative_to(ROOT)),
        primary_contrasts=primary, page_record=page, goal_complete=False)
    ledger["latest_goal_turn_audit"] = dict(UTC=now, classification="progress", previous_goal_turn_classification="progress",
        new_evidence="Completed allthree frozen1024update fits, three4096image banks and independent integer/response/interval audits. Classification, teacher-error costs, retention, source joint objectives and paired response correspondence recorded separately. No new method selected.",
        evidence=str(note_path.relative_to(ROOT)), no_live_workers=True, new_target_fits=0,
        major_progress_claim=False, goal_complete=False)
    ledger["page_record"] = page
    ledger["latest_page_record"] = page
    ledger["pending_page_sync"] = None
    ledger["as_of_UTC"] = now
    assert {key: ledger[key] for key in aliases} == aliases
    temp = ledger_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(ledger, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(ledger_path)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=receipt["status"], primary=primary, resources=resources, goal_complete=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    main((ROOT / parser.parse_args().run).resolve())
