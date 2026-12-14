"""Freeze a source-only aspect/overall conflict cohort; no image or model use."""

from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
REVISION = "7cb263583a36a39a473c8fcf1482153050c1965f"
SOURCE = ROOT / "experiments/runtime/conditional_teacher_annotations_20261026" / REVISION / "val_split.jsonl"
SOURCE_SHA = "d05c391e6ffa425547335eed8874c9be6dd0ae7bd57adfd1d6e788649488dad2"
SEED = "conditional-override-source-v1-20261026"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def winner(factor):
    """Uncertain and tied human answers are not deterministic labels."""
    if factor["label"] == "uncertain":
        assert factor["probs"] == [0, 0, 0]
        return None
    p = [Fraction(str(v)) for v in factor["probs"]]
    assert len(p) == 3 and all(0 <= v <= 1 for v in p)
    assert abs(sum(p) - 1) <= Fraction(1, 1_000_000)
    top = [i for i in range(3) if p[i] == max(p)]
    return top[0] if len(top) == 1 else None


def priority(*parts):
    return hashlib.sha256(json.dumps([SEED, *parts], ensure_ascii=False).encode()).hexdigest()


def main():
    started = time.monotonic()
    cpu_started = time.process_time()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("30-second CPU limit")))
    signal.setitimer(signal.ITIMER_REAL, 30)
    assert sha(SOURCE) == SOURCE_SHA
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_conditional_override_manifest")
    run.mkdir()
    shutil.copy2(__file__, run / "source.py")
    # Register selection and analysis before opening the already-used source labels.
    write_new(run / "registration.json", {
        "UTC": datetime.now(timezone.utc).isoformat(),
        "purpose": "Prepare one fixed source measurement qualification, not a CDFSL intervention.",
        "source": str(SOURCE.relative_to(ROOT)), "source_sha256": SOURCE_SHA,
        "source_revision": REVISION, "script_sha256": sha(__file__),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_tracked_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)).hexdigest(),
        "command": "CUDA_VISIBLE_DEVICES= python scripts/prepare_conditional_override_manifest.py",
        "CPU_seconds_cap": 30, "host_RSS_MiB_cap": 128, "GPU_seconds": 0,
        "RSS_measurement": "Use Linux /proc/self/status VmHWM for this executable. Record getrusage separately: earlier attempts showed getrusage718MiB versus executable VmHWM17MiB.",
        "prior_attempts": "Two preserved attempts failed the getrusage memory validator, without any model work. Do not classify the cohort as scientifically rejected.",
        "selection": {
            "human_top_vote_minimum": 0.75,
            "eligibility": "Unique overall answer and >=1 non-overall agreeing and >=1 non-overall disagreeing factor; all three selected factors have >=0.75 top vote.",
            "maximum_triplets": 32,
            "order": "SHA256 of seed and ordered image paths; independently hash factor names within each agreement stratum. Never order by model outcome.",
            "seed": SEED,
            "missing_or_insufficient": "Keep all eligible when <32; report count and precision limitation. Never replace unavailable images silently.",
        },
        "predeclared_analysis": {
            "raw_scores": "For each factor store [s01,s02,s12]. Odd-one-out logits are [s12,s02,s01], not [-s01,-s02,-s12].",
            "primary": "On human aspect-vs-overall conflicts, triplet-macro human vote agreement: condition-specific prediction minus same-model overall prediction evaluated against that aspect's votes.",
            "competing_condition_control": "Evaluate the agreement-aspect prediction against the conflict-aspect votes on identical images; this is a specified wrong-question control, not random noise.",
            "secondary": "Correct answer switch rate, preservation on agreement aspects, and fraction of wrong conflict predictions choosing the human overall winner. None establishes causal object-identity entanglement.",
            "ties": "Keep zero/near margins and report tie count; exactly tied model winners get expected vote agreement over tied choices. Abstention is not silently changed to first-index argmax.",
            "uncertainty": "Bootstrap triplets as clusters, paired across all conditions and models, seed0,10000 resamples,95percent intervals. Do not treat factors from the same images as independent.",
            "scope": "Development qualification only; known source validation labels and frozen source cohort. No target outcomes or classification gain inference.",
        },
        "CDFSL_bridge_guard": "Qualifying an aspect measurement does not show support can identify class-relevant questions or that the adapted CoOp+LoRA baseline lacks the measured information. Those require separate matched classification evidence.",
    })
    rows = [json.loads(line) for line in SOURCE.read_text().splitlines() if line.strip()]
    pool, counts = [], Counter()
    for index, row in enumerate(rows):
        overall = [f for f in row["factors"] if f["name"].strip().lower() == "overall"]
        assert len(overall) == 1
        overall = overall[0]
        ow = winner(overall)
        if ow is None:
            counts["overall_tied_or_uncertain"] += 1
            continue
        if max(overall["probs"]) < 0.75:
            counts["overall_below_vote_threshold"] += 1
            continue
        agree, conflict = [], []
        for factor in row["factors"]:
            if factor["name"].strip().lower() == "overall":
                continue
            fw = winner(factor)
            if fw is None or max(factor["probs"]) < 0.75:
                continue
            (agree if fw == ow else conflict).append(factor)
        counts["all_high_vote_agreement_factors"] += len(agree)
        counts["all_high_vote_conflict_factors"] += len(conflict)
        if not agree or not conflict:
            counts["no_matched_agreement_conflict_pair"] += 1
            continue
        paths = [row[k] for k in ("p0_path", "p1_path", "p2_path")]
        pool.append({
            "source_row_index": index, "image_paths": paths,
            "overall": overall,
            "agreement_aspect": min(agree, key=lambda f: priority(paths, "agreement", f["name"])),
            "conflict_aspect": min(conflict, key=lambda f: priority(paths, "conflict", f["name"])),
            "ordering_hash": priority(paths),
        })
    selected = sorted(pool, key=lambda row: row["ordering_hash"])[:32]
    for row in selected:
        assert winner(row["overall"]) == winner(row["agreement_aspect"])
        assert winner(row["overall"]) != winner(row["conflict_aspect"])
    paths = [path for row in selected for path in row["image_paths"]]
    assert len(set(paths)) == len(paths)
    manifest = {
        "status": "frozen_source_cohort_no_model_predictions", "source_revision": REVISION,
        "source_sha256": SOURCE_SHA, "selection_seed": SEED, "counts": dict(counts),
        "source_triplets": len(rows), "eligible_triplets": len(pool), "selected_triplets": len(selected),
        "selected_unique_image_paths": len(set(paths)),
        "conditions_per_triplet": 3, "maximum_image_condition_embeddings_per_model": 9 * len(selected),
        "image_pixels_checked": False, "source_test_opened": False,
        "new_model_forwards": 0, "new_GPU_seconds": 0, "new_target_outcomes": 0,
        "items": selected,
    }
    write_new(run / "manifest.json", manifest)
    # Independently check counts/selection using direct max/tie logic, not winner().
    eligible_check = []
    for i, row in enumerate(rows):
        good = [f for f in row["factors"] if f["label"] != "uncertain"
                and sorted(f["probs"])[-1] > sorted(f["probs"])[-2] and max(f["probs"]) >= 0.75]
        o = next((f for f in good if f["name"].strip().lower() == "overall"), None)
        if o is None:
            continue
        oi = o["probs"].index(max(o["probs"]))
        bits = [f["probs"].index(max(f["probs"])) == oi for f in good if f is not o]
        if True in bits and False in bits:
            eligible_check.append(i)
    assert set(eligible_check) == {row["source_row_index"] for row in pool}
    proc_memory = Path("/proc/self/status").read_text().splitlines()
    rss = int(next(line for line in proc_memory if line.startswith("VmHWM:")).split()[1]) / 1024
    rusage_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if rss > 128:
        failure = {"status": "resource_validation_failure_no_model_or_GPU",
                   "peak_host_RSS_MiB": rss, "registered_cap_MiB": 128,
                   "proc_memory": [line for line in proc_memory
                                   if line.startswith(("VmHWM", "VmRSS"))],
                   "not_scientific_rejection": True}
        write_new(run / "failure.json", failure)
        raise RuntimeError(json.dumps(failure))
    write_new(run / "curation.json", {
        "independent_eligibility_check": True, "independent_eligible_count": len(eligible_check),
        "manifest_sha256": sha(run / "manifest.json"),
        "elapsed_seconds": time.monotonic() - started, "CPU_seconds": time.process_time() - cpu_started,
        "peak_host_RSS_MiB": rss, "getrusage_lifetime_max_RSS_MiB": rusage_rss,
        "python": subprocess.check_output(["python", "--version"], text=True).strip(),
    })
    result = {k: v for k, v in manifest.items() if k != "items"}
    result.update({"run": str(run.relative_to(ROOT)), "manifest_sha256": sha(run / "manifest.json"),
                   "script_sha256": sha(__file__), "independent_eligibility_check": True,
                   "elapsed_seconds": time.monotonic() - started, "CPU_seconds": time.process_time() - cpu_started,
                   "peak_host_RSS_MiB": rss, "getrusage_lifetime_max_RSS_MiB": rusage_rss,
                   "goal_complete": False})
    write_new(ROOT / "experiments/results/conditional_override_manifest_20261026.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
