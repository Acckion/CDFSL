"""Score fixed source triplets from cached pair similarities; no neural imports.

Prediction JSON: {"manifest_sha256": ..., "model": ..., "score_type":
 "pair_similarity_01_02_12" or "odd_one_out_probabilities_0_1_2", "items": [
 {"source_row_index": ..., "scores": {"overall": [s01,s02,s12],
  "agreement_aspect": [...], "conflict_aspect": [...]}}]}.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random


def unique_top(values):
    winners = [i for i, value in enumerate(values) if value == max(values)]
    return winners[0] if len(winners) == 1 else None


def odd_logits(pair_scores):
    if len(pair_scores) != 3 or not all(math.isfinite(x) for x in pair_scores):
        raise ValueError("Need finite [s01,s02,s12] similarities, with higher=more similar")
    return [pair_scores[2], pair_scores[1], pair_scores[0]]


def vote_agreement(logits, human_probs):
    top = [i for i, value in enumerate(logits) if value == max(logits)]
    return sum(human_probs[i] for i in top) / len(top)


def triplet_result(item, prediction, score_type="pair_similarity_01_02_12"):
    keys = ("overall", "agreement_aspect", "conflict_aspect")
    assert set(prediction["scores"]) == set(keys)
    if score_type == "pair_similarity_01_02_12":
        logits = {key: odd_logits(prediction["scores"][key]) for key in keys}
    elif score_type == "odd_one_out_probabilities_0_1_2":
        logits = prediction["scores"]
        for values in logits.values():
            if (len(values) != 3 or not all(math.isfinite(x) and 0 <= x <= 1 for x in values)
                    or abs(sum(values) - 1) > 1e-5):
                raise ValueError("Need a normalized finite odd-one-out probability vector")
    else:
        raise ValueError("Unknown score_type")
    pred = {key: unique_top(logits[key]) for key in keys}
    human = {key: unique_top(item[key]["probs"]) for key in keys}
    assert all(v is not None for v in human.values())
    assert human["overall"] == human["agreement_aspect"] != human["conflict_aspect"]
    conflict_probs = item["conflict_aspect"]["probs"]
    conditioned = vote_agreement(logits["conflict_aspect"], conflict_probs)
    overall_on_conflict = vote_agreement(logits["overall"], conflict_probs)
    other_on_conflict = vote_agreement(logits["agreement_aspect"], conflict_probs)
    overall_ok = pred["overall"] == human["overall"]
    conflict_ok = pred["conflict_aspect"] == human["conflict_aspect"]
    return {
        "source_row_index": item["source_row_index"],
        "conflict_vote_agreement": conditioned,
        "overall_vote_agreement_on_conflict": overall_on_conflict,
        "wrong_question_vote_agreement_on_conflict": other_on_conflict,
        "conditioned_minus_overall": conditioned - overall_on_conflict,
        "conditioned_minus_wrong_question": conditioned - other_on_conflict,
        "agreement_vote_agreement": vote_agreement(logits["agreement_aspect"], item["agreement_aspect"]["probs"]),
        "overall_vote_agreement": vote_agreement(logits["overall"], item["overall"]["probs"]),
        "correct_human_answer_switch": overall_ok and conflict_ok,
        "overall_correct_but_still_global_on_conflict": overall_ok and pred["conflict_aspect"] == pred["overall"],
        "wrong_conflict_picks_human_overall": not conflict_ok and pred["conflict_aspect"] == human["overall"],
        "conflict_unique_wrong": pred["conflict_aspect"] is not None and not conflict_ok,
        "conflict_majority_correct": conflict_ok,
        "any_exact_prediction_tie": any(p is None for p in pred.values()),
        "any_top_margin_le_1e_6": any(sorted(v)[-1] - sorted(v)[-2] <= 1e-6 for v in logits.values()),
    }


def quantile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (position - lo) * (values[hi] - values[lo])


def summarize(rows, resamples=10_000):
    if not rows:
        raise ValueError("No triplets")
    keys = [key for key in rows[0] if key != "source_row_index"]
    mean = {key: sum(row[key] for row in rows) / len(rows) for key in keys}
    primary = [row["conditioned_minus_overall"] for row in rows]
    rng = random.Random(0)
    bootstrap = [sum(rng.choices(primary, k=len(rows))) / len(rows) for _ in range(resamples)]
    return {
        "independent_sampling_units": "source image triplets; three conditions are paired within each triplet",
        "n_triplets": len(rows), "triplet_macro_mean": mean,
        "primary_paired_bootstrap_95_CI": [quantile(bootstrap, 0.025), quantile(bootstrap, 0.975)] if len(rows) > 1 else None,
        "bootstrap_seed": 0, "bootstrap_resamples": resamples,
        "interpretation": "Source measurement qualification, not CDFSL classification accuracy or causal attribution to object identity.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_bytes = args.manifest.read_bytes()
    manifest, predictions = json.loads(manifest_bytes), json.loads(args.predictions.read_text())
    assert predictions["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()
    expected = {row["source_row_index"]: row for row in manifest["items"]}
    actual = {row["source_row_index"]: row for row in predictions["items"]}
    assert len(actual) == len(predictions["items"]), "Duplicate prediction triplets"
    assert set(expected) == set(actual), "No missing, extra or substituted triplets"
    rows = [triplet_result(expected[index], actual[index], predictions["score_type"]) for index in sorted(expected)]
    result = {"model": predictions["model"], "score_type": predictions["score_type"],
              "manifest_sha256": predictions["manifest_sha256"],
              "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
              "summary": summarize(rows), "per_triplet": rows}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
