"""Independent primal fits and manifest/image/observer checks for PACO pilot."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fit_predict(s, labels, q):
    # Primal parameter solve, independently of the runner's support-kernel solve.
    centered = s - s.mean(axis=0)
    w = np.linalg.solve(centered.T @ centered + np.eye(s.shape[1]), centered.T @ (labels-labels.mean()))
    intercept = labels.mean() - s.mean(axis=0) @ w
    return q @ w + intercept


def main():
    start = time.monotonic()
    cfg = read(ROOT / "experiments/configs/paco_switch_execution.json")
    panel = ROOT / cfg["panel_directory"]
    run = ROOT / read(panel / "pilot_run.json")["run_directory"]
    objects, episodes = read(ROOT / cfg["objects"]), read(ROOT / cfg["episodes"])
    assert sha(ROOT / cfg["objects"]) == cfg["objects_sha256"]
    assert sha(ROOT / cfg["episodes"]) == cfg["episodes_sha256"]
    assert sha(ROOT / cfg["weights"]) == cfg["clip_sha256"]
    assert sha(run / "execution_config.json") == sha(ROOT / "experiments/configs/paco_switch_execution.json")
    for stage in ("oracle", "smoke", "features", "observer"):
        meta = read(run / (stage + "_metadata.json"))
        assert meta["status"] == "completed" and not meta["failures"]
        for name, expected in meta["code_snapshots"].items():
            assert sha(run / "code" / name) == expected
            assert sha(ROOT / "scripts" / name) == expected
    index = read(panel / "image_index.json")
    assert index["status"] == "passed" and not index["failures"]
    images = index["records"]
    assert len(images) == len(objects) == 768
    pixel_hashes = []
    for r in images:
        assert sha(ROOT / r["path"]) == r["sha256"]
        with Image.open(ROOT / r["path"]) as im:
            rgb = im.convert("RGB")
            assert rgb.size == (r["width"], r["height"])
            h = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
            assert h == r["pixel_sha256"]
            pixel_hashes.append(h)
    assert len(set(pixel_hashes)) == len(pixel_hashes)
    image_ids = [r["image_id"] for r in objects.values()]
    assert len(image_ids) == len(set(image_ids))
    sglobal = {k for e in episodes for k in e["support_keys"]}
    qglobal = {k for e in episodes for k in e["query_keys"]}
    assert not sglobal & qglobal
    assert all(objects[k]["split"] == "test" for k in sglobal | qglobal)
    for e in episodes:
        assert len(set(e["support_keys"] + e["query_keys"])) == 30
        for j in range(2):
            y = e["support_labels"][j]
            assert y == [objects[k]["attribute_targets"][j] ^ e["label_coding_xor"][j] for k in e["support_keys"]]
            assert sorted(y) == sorted(e["shuffled_support_labels"][j]) == [0]*5 + [1]*5
            for role in ("support", "query"):
                counts = Counter((objects[k]["category_id"], objects[k]["attribute_targets"][j]) for k in e[role+"_keys"])
                assert all(counts[c, 0] == counts[c, 1] for c, y in counts)
    features = np.load(run / "features.npz")
    probability = np.load(run / "observer_probabilities.npz")
    assert features["keys"].tolist() == probability["keys"].tolist() == list(objects)
    assert np.max(abs(np.linalg.norm(features["features"], axis=1)-1)) < 1e-5
    ckpt = torch.load(run / "attribute_observer.pt", map_location="cpu", weights_only=False)
    w = ckpt["state_dict"]["weight"].numpy().astype(float)
    b = ckpt["state_dict"]["bias"].numpy().astype(float)
    logits = features["features"].astype(float) @ w.T + b
    manual_p = 1 / (1 + np.exp(-logits))
    observer_error = float(np.max(abs(manual_p - probability["probabilities"])))
    assert observer_error < 1e-6
    pmap = dict(zip(probability["keys"].tolist(), probability["probabilities"]))
    checked_scores, max_error, summaries = 0, 0., {}
    observer_predictions = None
    for stage in ("oracle", "observer"):
        stored = read(run / (stage + "_predictions_before_scoring.json"))
        summary = read(run / (stage + "_summary.json"))
        vectors = {}
        for k, obj in objects.items():
            p = np.array(obj["attribute_targets"], dtype=float) if stage == "oracle" else pmap[k]
            vectors[k] = np.array([1-p[0], p[0], 1-p[1], p[1]], dtype=np.float32 if stage == "observer" else float).astype(float)
        totals = {c: Counter() for c in ("true_support", "shuffled_support")}
        switches = {c: Counter() for c in totals}
        total_decisions = total_switches = 0
        for e, record in zip(episodes, stored):
            assert e["episode_id"] == record["episode_id"] and e["query_keys"] == record["query_keys"]
            s = np.array([vectors[k] for k in e["support_keys"]])
            q = np.array([vectors[k] for k in e["query_keys"]])
            truth = np.array([objects[k]["attribute_targets"] for k in e["query_keys"]]).T
            labels = truth ^ np.array(e["label_coding_xor"])[:, None]
            switch = truth[0] != truth[1]
            total_decisions += labels.size
            total_switches += int(switch.sum())
            for condition, rows in record["conditions"].items():
                all_predictions = {}
                for j, methods in enumerate(rows):
                    y = np.array(e["shuffled_support_labels" if condition == "shuffled_support" else "support_labels"][j], dtype=float)
                    if condition == "swapped_support":
                        y = 1-y
                    c0, c1 = s[y == 0].mean(0), s[y == 1].mean(0)
                    scores = {"ridge": fit_predict(s, y, q),
                              "prototype": .5 + q @ (c1-c0) + .5*(c0@c0-c1@c1)}
                    errs = []
                    for group in range(2):
                        z = s[:, 2*group:2*group+2]
                        held_out = np.array([fit_predict(np.delete(z, n, 0), np.delete(y, n), z[n:n+1])[0] for n in range(10)])
                        errs.append(float(np.mean((held_out-y)**2)))
                    chosen = [n for n in range(2) if errs[n] <= min(errs)+1e-12]
                    scores["support_selected_ridge"] = np.mean([fit_predict(s[:, 2*n:2*n+2], y, q[:, 2*n:2*n+2]) for n in chosen], axis=0)
                    assert chosen == methods["support_selected_ridge"]["rule"]["selected_groups"]
                    for method, score in scores.items():
                        expected = np.array(methods[method]["scores"])
                        max_error = max(max_error, float(np.max(abs(score-expected))))
                        assert np.max(abs(score-expected)) < 1e-9
                        # A recorded half-score is a true mathematical tie; allow
                        # different floating-point roundoff, not arbitrary label substitution.
                        valid = np.abs(expected-.5) > 1e-10
                        assert np.array_equal(score[valid] > .5, np.array(methods[method]["predictions"])[valid].astype(bool))
                        checked_scores += len(score)
                        all_predictions.setdefault(method, []).append(np.array(methods[method]["predictions"]))
                if condition in totals:
                    for method, pred in all_predictions.items():
                        correct = np.array(pred) == labels
                        totals[condition][method] += int(correct.sum())
                        switches[condition][method] += int(correct.all(0)[switch].sum())
        for condition in totals:
            for method in totals[condition]:
                assert abs(100*totals[condition][method]/total_decisions - summary[condition][method]["accuracy_percent"]["mean"]) < 1e-10
                assert abs(100*switches[condition][method]/total_switches - summary[condition][method]["correct_switch_percent"]["mean"]) < 1e-10
        summaries[stage] = {"all_predictions_and_aggregate_metrics_reproduced": True, "query_decisions": total_decisions, "changed_label_query_pairs": total_switches}
        if stage == "observer":
            observer_predictions = stored
    # Extra dependence check: queries are sampled as category-balanced four-image
    # tuples. Keep these coupled draws together as a more conservative cluster.
    tuple_groups = read(panel / "split_tuples.json")["test"]
    qtuples = [t for t in tuple_groups if set(t["keys"]) <= qglobal]
    assert len(qtuples) == 23
    tindex = {k: i for i, t in enumerate(qtuples) for k in t["keys"]}
    delta = np.zeros((80, len(qtuples)))
    count = np.zeros_like(delta)
    for i, (record, e) in enumerate(zip(observer_predictions, episodes)):
        for j in range(2):
            truth = np.array([objects[k]["attribute_targets"][j] ^ e["label_coding_xor"][j] for k in e["query_keys"]])
            row = record["conditions"]["true_support"][j]
            d = (np.array(row["support_selected_ridge"]["predictions"]) == truth).astype(int) - (np.array(row["ridge"]["predictions"]) == truth).astype(int)
            for k, v in zip(e["query_keys"], d):
                delta[i, tindex[k]] += v
                count[i, tindex[k]] += 1
    rng = np.random.default_rng(0)
    ew = rng.multinomial(80, np.full(80, 1/80), size=2000)
    tw = rng.multinomial(len(qtuples), np.full(len(qtuples), 1/len(qtuples)), size=2000)
    differences = np.sum((ew @ delta)*tw, axis=1) / np.sum((ew @ count)*tw, axis=1)*100
    tuple_check = {"grouping": "paired episode and four-original-image query tuple", "query_tuple_clusters": len(qtuples),
                   "resamples": 2000, "seed": 0, "difference_pp": float(delta.sum()/count.sum()*100),
                   "ci95": np.quantile(differences, [.025, .975]).tolist()}
    result = {"status": "passed", "images_verified": len(images), "unique_test_support_images": len(sglobal), "unique_test_query_images": len(qglobal),
              "independent_primal_score_checks": checked_scores, "max_primal_dual_score_error": max_error,
              "manual_numpy_attribute_probability_max_error": observer_error, "stages": summaries,
              "query_tuple_cluster_sensitivity": tuple_check,
              "audit_code_sha256": sha(Path(__file__)),
              "elapsed_seconds": time.monotonic()-start,
              "limits": "Fixed known attribute pair, one observer seed, reused image pools; no four-domain or unseen-attribute transfer claim."}
    (run / "independent_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    shutil.copyfile(Path(__file__), run / "code" / Path(__file__).name)
    out = read(ROOT / "experiments/results/paco_criterion_switch_20261015.json")
    out["independent_audit"] = result
    out["result_hashes"] = {f: sha(run / f) for f in ("oracle_summary.json", "observer_summary.json", "observer_predictions_before_scoring.json", "attribute_observer.pt", "features.npz")}
    (ROOT / "experiments/results/paco_criterion_switch_20261015.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
