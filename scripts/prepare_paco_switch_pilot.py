"""Freeze balanced source pools and paired tasks before image/model access."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parents[1]


def write(p, x):
    p.write_text(json.dumps(x, indent=2) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    coverage_path = ROOT / "experiments/results/paco_coverage_20261015.json"
    coverage = json.loads(coverage_path.read_text())
    cfg = coverage["config"]
    gate = ROOT / coverage["run_directory"]
    audit = gate / "independent_selection_audit.json"
    assert json.loads(audit.read_text())["status"] == "passed"
    selected = coverage["selected"]
    rng = random.Random(cfg["seed"])
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_paco_switch_panel")
    run.mkdir(parents=True, exist_ok=False)
    rows, tuples = {}, {}
    for split in ("train", "val", "test"):
        pool = json.loads((gate / (split + "_selected_object_pool.json")).read_text())
        grouped = defaultdict(list)
        for r in pool:
            y = [selected["values"][j].index(r["states"][g]) for j, g in enumerate(selected["group_pair"])]
            r = {**r, "attribute_targets": y, "key": split + ":" + str(r["annotation_id"]), "split": split}
            grouped[r["category_id"], y[0]*2+y[1]].append(r)
        rows[split], tuples[split] = [], []
        for cat, n in sorted(selected["per_split"][split]["balanced_per_category_capacity"].items(), key=lambda x: int(x[0])):
            cells = [sorted(grouped[int(cat), cell], key=lambda x: x["order"])[:n] for cell in range(4)]
            for j in range(n):
                group = [cells[cell][j] for cell in range(4)]
                tuples[split].append({"category_id": int(cat), "keys": [r["key"] for r in group], "tuple_index_within_category": j})
                rows[split].extend(group)
    assert sum(map(len, rows.values())) <= cfg["pilot_budget_if_gate_passes"]["max_object_crops"]
    all_rows = {r["key"]: r for group in rows.values() for r in group}
    assert len({r["image_id"] for r in all_rows.values()}) == len(all_rows)
    support_tuples, query_tuples = [], []
    capacity = selected["per_split"]["test"]["balanced_per_category_capacity"]
    for group in tuples["test"]:
        # Disjoint original-image roles; one third of balanced tuples reserved
        # for support, two thirds for query. All four cells stay balanced.
        n_support = capacity[str(group["category_id"])] // 3
        (support_tuples if group["tuple_index_within_category"] < n_support else query_tuples).append(group)
    assert len(support_tuples) >= 3 and len(query_tuples) >= 5
    support_keys = {k for t in support_tuples for k in t["keys"]}
    query_keys = {k for t in query_tuples for k in t["keys"]}
    assert not support_keys & query_keys
    episodes = []
    for i in range(cfg["pilot_budget_if_gate_passes"]["paired_test_episodes"]):
        s = rng.sample(support_tuples, 3)
        # Two complete four-cell tuples plus diagonal examples from a third
        # category-matched tuple: 3/2/2/3, and object identity balanced for both criteria.
        skeys = [k for t in s[:2] for k in t["keys"]] + [s[2]["keys"][0], s[2]["keys"][3]]
        q = rng.sample(query_tuples, 5)
        qkeys = [k for t in q for k in t["keys"]]
        coding = [rng.randrange(2), rng.randrange(2)]
        y = [[all_rows[k]["attribute_targets"][j] ^ coding[j] for k in skeys] for j in range(2)]
        shuffled = [rng.sample(labels, len(labels)) for labels in y]
        assert all(sum(v) == 5 for v in y)
        for j in range(2):
            for cat in {all_rows[k]["category_id"] for k in skeys}:
                assert sum(v == 0 for k, v in zip(skeys, y[j]) if all_rows[k]["category_id"] == cat) == sum(v == 1 for k, v in zip(skeys, y[j]) if all_rows[k]["category_id"] == cat)
        episodes.append({"episode_id": i, "support_keys": skeys, "query_keys": qkeys,
                         "label_coding_xor": coding, "support_labels": y,
                         "shuffled_support_labels": shuffled})
    write(run / "objects.json", all_rows)
    write(run / "episodes.json", episodes)
    write(run / "split_tuples.json", tuples)
    full_cfg = {
        "seed": 0, "source": "PACO-LVIS v1", "coverage_result": str(coverage_path.relative_to(ROOT)),
        "coverage_sha256": sha(coverage_path), "selection_audit_sha256": sha(audit),
        "selected_groups": selected["group_pair"], "selected_values": selected["values"],
        "selected_names": selected["attribute_names"], "objects": str((run / "objects.json").relative_to(ROOT)),
        "objects_sha256": sha(run / "objects.json"), "episodes": str((run / "episodes.json").relative_to(ROOT)),
        "episodes_sha256": sha(run / "episodes.json"), "weights": "experiments/weights/ViT-B-16.pt",
        "clip_sha256": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
        "preprocessing": "RGB; object bbox floor(left,top),ceil(right,bottom),clipped to image; square bilinear Resize257, CenterCrop224; CLIP normalization; no augmentation",
        "observer": {"backbone": "official frozen CLIP ViT-B/16 standard attention bypassing adaptation", "head": "Linear512to2, BCEWithLogits, full batch",
                     "optimizer": "Adam", "learning_rate": 0.01, "weight_decay": 0.0001, "steps": 500,
                     "checkpoint": "fixed final step; validation is report-only", "input": "L2-normalized CLS", "shared_between_all_methods": True},
        "classifier": {"ridge_lambda": 1.0, "intercept": "centered support only", "prototype": "squared Euclidean",
                       "rule_selection": "minimum mean support leave-one-out squared prediction error of group-specific ridge; exact ties averaged",
                       "rule_tie_tolerance": 1e-12, "attribute_vector": "two [1-p,p] blocks, identical for all methods"},
        "budget": {"cpu_threads": 2, "max_cpu_seconds": 1800, "max_gpu_seconds": 3600, "feature_batch_size": 8, "training_seeds": [0], "configurations": 1},
        "decision": cfg["pilot_budget_if_gate_passes"], "query_labels": "derived after predictions for reporting only; criterion IDs never passed to classifiers",
        "split_counts": {s: len(r) for s, r in rows.items()}, "test_support_pool_objects": len(support_keys), "test_query_pool_objects": len(query_keys),
        "panel_directory": str(run.relative_to(ROOT)), "max_image_bytes": 10485760,
        "max_total_image_bytes": 536870912, "image_download_seconds_cap": 1200,
        "source_scope": "known attribute criteria, new original images; no claim of unseen-criterion or four-target-domain transfer"
    }
    write(ROOT / "experiments/configs/paco_switch_execution.json", full_cfg)
    shutil.copyfile(ROOT / "experiments/configs/paco_switch_execution.json", run / "execution_config.json")
    write(run / "pre_model_panel.json", {"status": "frozen_before_image_download_or_features", "split_counts": full_cfg["split_counts"],
          "support_pool": len(support_keys), "query_pool": len(query_keys), "paired_episodes": len(episodes),
          "objects_sha256": full_cfg["objects_sha256"], "episodes_sha256": full_cfg["episodes_sha256"]})
    print(json.dumps({"panel": str(run.relative_to(ROOT)), "split_counts": full_cfg["split_counts"],
                      "test_support_objects": len(support_keys), "test_query_objects": len(query_keys), "paired_episodes": len(episodes)}))


if __name__ == "__main__":
    main()
