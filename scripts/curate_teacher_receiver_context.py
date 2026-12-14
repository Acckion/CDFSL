"""Curate completed cached-feature studies; never fit or evaluate a model."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    "source_shot_factorial": "20261022T205619_412722Z_source_shot_factorial",
    "source_coupling_refit": "20261022T210654_405982Z_source_coupling_refit",
    "source_population_coupling": "20261022T211344_795960Z_source_population_coupling",
    "source_population_target_transfer": "20261022T211907_145961Z_source_population_target_transfer",
    "native_receiver_context": "20261022T214002_167869Z_native_receiver_context",
}


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def main():
    results = ROOT / "experiments/results"
    parents = {}
    for name, dirname in STUDIES.items():
        run = ROOT / "experiments/runs" / dirname
        s, a, reg = (read(run / f) for f in ("summary.json", "audit.json", "registration.json"))
        assert s["status"] == "completed_checked" and a["status"] == "passed"
        rows = []
        for e in s.get("episodes",s.get("source_episodes",[])+s.get("target_episodes",[])):
            common = {k: e[k] for k in ("task_id", "dataset", "episode_id", "mode", "split", "focal_class", "cohort") if k in e}
            if name == "source_shot_factorial":
                for cell, counts in e["full"].items():
                    rows.append(dict(**common, cell=cell, **counts))
            else:
                base = {k: e[k] for k in ("cell", "n", "changes", "base_correct", "point_correct") if k in e}
                for method, counts in e["methods"].items():
                    rows.append(dict(**common, **base, method=method, **counts))
        fields = list(dict.fromkeys(k for r in rows for k in r))
        table = results / f"{name}_episodes_20261023.tsv"
        with table.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        files = [run / f for f in ("summary.json", "audit.json", "registration.json", "descriptors.json") if (run / f).exists()]
        files.extend(p for p in run.iterdir() if p.name.startswith("posthoc_") and p.suffix == ".json")
        files.extend(p for p in (run / "technical_retry_audit.json", run / "technical_recovery.json", run / "page_receipt.json") if p.exists())
        out = {k: v for k, v in s.items() if k not in ["episodes","source_episodes","target_episodes"]}
        out.update(date="2026-10-23", run=str(run.relative_to(ROOT)), audit=a,
                   provenance=reg, artifact_hashes={str(p.relative_to(ROOT)): sha(p) for p in files},
                   per_episode_table=str(table.relative_to(ROOT)), per_episode_table_sha256=sha(table),
                   record_rows=len(rows), independent_confirmation=False,
                   caveats=["Repeated old source/target tasks are development data.",
                            "Five heads score the same query images: query-fold assignments are not independent images.",
                            "A support-size intervention changes a fitted program, not an isolated scalar competence variable.",
                            "Source frozen readouts and target joint adaptation/ensemble readouts differ.",
                            "Teacher remains available at query time; no new single-student KD improvement."])
        if name == "source_coupling_refit":
            out["population_limitation"] = "Requiring changes in all four states selects a mostly beneficial cohort and excludes many harmful T1R4 actions. Its negative generalization result does not reject coupling-aware risk learning."
        if name == "source_population_coupling":
            out["matching_scope"] = "Raw case and state marginals match before change eligibility. Eligible-event marginals do not match; neither coupling alone nor the old RCC coefficient cause is identified."
        if name == "source_population_target_transfer":
            out["technical_retry"] = read(run / "technical_retry_audit.json")
            out["honest_native_cache_inventory"] = read(run / "posthoc_accounting_audit.json")
        if name == "native_receiver_context":
            out["technical_recovery"] = read(run / "technical_recovery.json")
            out["additional_accounting_audit"] = read(run / "posthoc_accounting_audit.json")
            if (run / "page_receipt.json").exists():
                receipt=read(run / "page_receipt.json")
                out["page_record"]=dict(page_id=receipt["page_id"],sequence=receipt["sequence"],receipt=str((run / "page_receipt.json").relative_to(ROOT)),receipt_sha256=sha(run / "page_receipt.json"),markdown_readback_exact=receipt["markdown_readback_exact"])
        p = results / f"{name}_20261023.json"
        write(p, out)
        parents[name] = dict(result=str(p.relative_to(ROOT)), sha256=sha(p), table=str(table.relative_to(ROOT)), table_sha256=sha(table))

    p = results / "teacher_receiver_context_20261023.json"
    index=dict(date="2026-10-23", studies=parents, summary_document="experiments/results/teacher_receiver_context_20261023.md",
               summary_document_sha256=sha(results / "teacher_receiver_context_20261023.md"),curation_source_sha256=sha(Path(__file__)),
               new_training_in_curation=False, GPU_seconds=0, goal_complete=False)
    native=read(results / "native_receiver_context_20261023.json")
    if "page_record" in native:index["page_record"]=native["page_record"]
    write(p,index)
    print(json.dumps(parents, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
