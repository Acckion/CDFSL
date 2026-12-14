"""Audit existing evidence before permitting an observation-rule intervention.

Only reads old observations. Independent legacy replay writes to a symlinked
inspection directory, leaving the original experiment and its audit immutable.
No fitted classifier, image transformation, annotation or model forward.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/observation_counterevidence_reuse.json"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def analyze(cfg, selected_rows=None):
    source = ROOT / cfg["source_run"]
    observation = ROOT / cfg["observation_run"]
    meta, rows = read(source / "metadata.json"), read(source / "panel.json")
    scores, images = read(source / "candidate_scores.json"), read(source / "per_image.json")
    assert meta["status"] == "completed" and meta["query_images_loaded"] == 0
    assert meta["training"] is False
    assert read(source / "visual_review.json")["independent_annotation"] is False
    assert all(r["support_position"] in (0, 1) for r in rows)
    assert len({(r["dataset"], r["class_slot"], r["support_position"]) for r in rows}) == len(rows)
    if selected_rows is not None:
        rows = [r for r in rows if r["row"] in selected_rows]
    stats, traces = {}, []
    for domain in cfg["primary_datasets"] + cfg["context_datasets"]:
        dr = [r for r in rows if r["dataset"] == domain]
        if not dr:
            continue
        eligible_gen = sum(bool(scores[f'{r["row"]:03d}_original']["accepted_candidates"])
                           for r in dr if r["support_position"] == 0)
        entry = {"images": len(dr), "eligible_generation_images": eligible_gen, "methods": {}}
        for method in meta["config"]["methods"]:
            covered, class_positions, self_comparisons = [], {}, []
            flips, sign_changes = [], []
            for row in dr:
                rid = row["row"]
                rec = images[str(rid)][method]
                original = rec["selected"].get("original")
                flip = rec["selected"].get("flip")
                if original is not None:
                    covered.append(rid)
                    class_positions.setdefault(row["class_slot"], set()).add(row["support_position"])
                    chosen = original.get("chosen_roles")
                    if chosen is not None and chosen[0] == chosen[1]:
                        assert original["attributes"][:2] == [0.0, 0.0]
                        self_comparisons.append(rid)
                if original is None or flip is None:
                    continue
                flips.append(rid)
                if original["attributes"][0] * flip["attributes"][0] < 0:
                    sign_changes.append(rid)
                selected_margins = [scores[f'{rid:03d}_{view}']["margin"][value["candidate"]]
                                    for view, value in [("original", original), ("flip", flip)]]
                trace = {"row": rid, "dataset": domain, "method": method,
                         "original_attributes": original["attributes"], "flip_attributes": flip["attributes"],
                         "mapped_back_carrier_iou": rec["flip_iou"],
                         "selected_semantic_margins": selected_margins,
                         "both_selected_candidates_pass_semantic_gate": all(x > 0 for x in selected_margins),
                         "original_roles": original.get("chosen_roles"), "flip_roles": flip.get("chosen_roles")}
                traces.append(trace)
            complete = sorted(c for c, positions in class_positions.items() if positions == {0, 1})
            expected_pairs = list(itertools.combinations(complete, 2))
            stored_pairs = read(source / "pair_directions.json")[domain][method]
            counts = [sum(p["agreement"][j] is not None for p in stored_pairs) for j in range(3)]
            if selected_rows is None:
                assert len(expected_pairs) >= max(counts)
                assert counts == read(source / "summary.json")[domain][method]["pair_direction_covered"]
            entry["methods"][method] = {
                "original_rows": covered, "original_coverage": len(covered),
                "classes_with_both_existing_support_positions": complete,
                "structurally_complete_class_pairs": len(expected_pairs),
                "evaluable_attribute_direction_pairs": counts if selected_rows is None else None,
                "paired_flip_rows": flips, "luminance_sign_change_rows": sign_changes,
                "same_role_self_comparison_rows": self_comparisons,
                "classification_accuracy": None}
        stats[domain] = entry
    known = read(source / "known_candidate_gate.json")
    historical = {name: {"count": len(records), "accepted": sum(r["accepted"] for r in records),
                         "rejected": sum(not r["accepted"] for r in records)}
                  for name, records in known.items()}
    # These notes label the OLD all-image selections; never transfer them to
    # the new generation-only medoid as fresh semantic accuracy annotations.
    review = read(observation / "visual_review.json")
    review_counts = dict(Counter(r["review"] for r in review["rows"]))
    measurement_failure = any(t["original_roles"] and len(set(t["original_roles"])) == 1
                              for t in traces)
    measurement_failure |= any(t["row"] == 26 and t["mapped_back_carrier_iou"] < 0.01
                               and t["original_attributes"][0] * t["flip_attributes"][0] < 0
                               for t in traces)
    return {"domains": stats, "paired_traces": traces,
            "historical_candidate_gate": historical, "historical_visual_note_counts": review_counts,
            "evidence_available": {"original_support_images": len(rows),
                                   "support_positions_per_class": sorted({r["support_position"] for r in rows}),
                                   "query_images": 0, "independent_reference_masks": False,
                                   "same_measurement_rule_query_predictions": False},
            "gate": {"decision": "insufficient_evidence_do_not_intervene",
                     "measurement_failure_observed": measurement_failure,
                     "wrong_class_counterevidence_demonstrated": False,
                     "five_pp_reference_classification_gain": None,
                     "task_paired_interval": None,
                     "intervention_launched": False,
                     "reason": "Only two support positions/class and no query classification or independent reference measurements. Measured sign changes do not establish wrong class evidence. This does not falsify the general hypothesis."}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    start = time.monotonic()
    cfg = read(CONFIG)
    source = ROOT / cfg["source_run"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run = ROOT / "experiments/runs" / (stamp + "_observation_counterevidence_reuse" + ("_smoke" if args.smoke else ""))
    run.mkdir(parents=True, exist_ok=False)
    inputs = [p for p in source.iterdir() if p.suffix in (".json", ".npz", ".py")]
    original_hashes = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    baseline_files = [ROOT / "clip_baseline" / p for p in ["coop_lora_trainer.py", "clip/model.py", "loralib/layers.py", "loralib/utils.py"]]
    baseline_hashes = {str(p.relative_to(ROOT)): digest(p) for p in baseline_files}
    shutil.copy2(Path(__file__), run / Path(__file__).name)
    shutil.copy2(CONFIG, run / CONFIG.name)
    (run / "git-status.txt").write_text(git("status", "--short"))
    (run / "git.diff").write_text(git("diff", "--no-ext-diff"))
    legacy_report = None
    if not args.smoke:
        mirror = run / "legacy_audit_view"
        mirror.mkdir()
        # A fresh audit file is written inside the new directory, never over
        # the previously archived independent_audit.json.
        for p in source.iterdir():
            if p.is_file() and p.name != "independent_audit.json":
                (mirror / p.name).symlink_to(p)
        auditor = ROOT / "scripts/audit_carrier_role_pilot.py"
        archived = source / auditor.name
        assert digest(auditor) == digest(archived), "Use the exact previously executed independent auditor."
        result = subprocess.run([sys.executable, str(auditor), str(mirror)], cwd=ROOT,
                                capture_output=True, text=True, timeout=cfg["budget"]["legacy_audit_seconds"])
        (run / "legacy_audit.stdout.txt").write_text(result.stdout)
        (run / "legacy_audit.stderr.txt").write_text(result.stderr)
        assert result.returncode == 0, result.stderr
        legacy_report = read(mirror / "independent_audit.json")
        assert legacy_report["status"] == "passed"
    result = analyze(cfg, {0, 26} if args.smoke else None)
    assert original_hashes == {p: digest(ROOT / p) for p in original_hashes}, "An archived input was modified."
    assert baseline_hashes == {p: digest(ROOT / p) for p in baseline_hashes}
    elapsed = time.monotonic() - start
    assert elapsed <= cfg["budget"]["smoke_seconds" if args.smoke else "analysis_seconds"]
    metadata = {"status": "completed", "config": cfg, "smoke": args.smoke,
                "command": [sys.executable, *sys.argv], "python": platform.python_version(),
                "platform": platform.platform(), "git_commit": git("rev-parse", "HEAD").strip(),
                "runner_sha256": digest(Path(__file__)), "config_sha256": digest(CONFIG),
                "input_sha256": original_hashes, "baseline_sha256": baseline_hashes,
                "original_inputs_unchanged": True, "baseline_unchanged": True,
                "environment": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"]},
                "elapsed_seconds": elapsed, "legacy_independent_audit": legacy_report,
                "new_model_forward": False, "training": False, "query_images_loaded": 0}
    write(run / "analysis.json", result)
    write(run / "metadata.json", metadata)
    if not args.smoke:
        curated = {"study": cfg["study"], "client_date": cfg["client_date"], "run": str(run.relative_to(ROOT)),
                   "provenance": {k: metadata[k] for k in ["git_commit", "runner_sha256", "config_sha256", "baseline_unchanged", "original_inputs_unchanged", "legacy_independent_audit", "elapsed_seconds"]},
                   "data_sources": read(source / "metadata.json")["data_sources"], **result}
        # Full per-row traces stay in the raw run; retain only the documented
        # carrier-switch case in the small curated result.
        curated["paired_traces"] = [t for t in curated["paired_traces"] if t["row"] == 26]
        write(ROOT / "experiments/results/observation_counterevidence_reuse_20261015.json", curated)
    print(json.dumps({"run": str(run.relative_to(ROOT)), "smoke": args.smoke,
                      "elapsed_seconds": elapsed, "gate": result["gate"],
                      "legacy_audit": legacy_report}, ensure_ascii=False))


if __name__ == "__main__":
    main()
