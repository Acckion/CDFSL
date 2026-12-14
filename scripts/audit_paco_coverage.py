"""Annotation-only feasibility screen, before images, features, or accuracy.

The four-way crossed counts are exact-category balanced. Missing labels are never
negatives. Only an explicitly known, non-background singleton group is usable.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "experiments/configs/paco_criterion_switch_pilot.json"
ARCHIVE = ROOT / "datasets/raw/PACO-LVIS/paco_lvis_v1.zip"
GROUPS = ("color", "pattern_marking", "material", "transparency")
# Exact object names from the official PACO_DATASET.md (parts use a separate
# category namespace in the release). No target-domain class mapping is changed.
OBJECT_NAMES = set("""trash_can handbag ball basket bicycle book bottle bowl can
car_(automobile) carton cellular_telephone chair cup dog drill drum_(musical_instrument)
glass_(drink_container) guitar hat helmet jar knife laptop_computer mug pan_(for_cooking)
plate remote_control scissors shoe slipper_(footwear) stool table towel wallet watch
wrench belt bench blender box broom bucket calculator clock crate earphone fan hammer
kettle ladder lamp microwave_oven mirror mouse_(computer_equipment) napkin newspaper
pen pencil pillow pipe pliers plastic_bag scarf screwdriver soap sponge spoon sweater
tape_(sticky_cloth_or_paper) telephone television_set tissue_paper tray vase""".split())
assert len(OBJECT_NAMES) == 75


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable(*parts):
    return hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()


def summarize_split(data, split, seed):
    categories = {c["id"]: c["name"] for c in data["categories"] if c["name"] in OBJECT_NAMES}
    attrs = {a["id"]: a["name"] for a in data["attributes"]}
    groups = {k: set(v) for k, v in data["attr_type_to_attr_idxs"].items()}
    assert set(groups) == set(GROUPS), groups.keys()
    assert set(categories.values()) == OBJECT_NAMES, "Inspect object/part schema rather than guess category ranges"
    images = {im["id"]: im for im in data["images"]}
    assert len(images) == len(data["images"])
    rows = []
    counts = Counter()
    states = {g: Counter() for g in GROUPS}
    ids = set()
    for a in data["annotations"]:
        assert a["id"] not in ids
        ids.add(a["id"])
        if a["category_id"] not in categories:
            counts["part_annotations_excluded"] += 1
            continue
        counts["object_annotations"] += 1
        assert a["image_id"] in images
        attributes = set(a.get("attribute_ids", []))
        assert attributes <= set(attrs)
        group_states = {}
        for g in GROUPS:
            flag = a.get("unknown_" + g)
            selected = sorted(attributes & groups[g])
            if flag is None:
                status = "missing_unknown_flag"
            elif flag not in (0, 1):
                raise ValueError("Unknown flag is not binary")
            elif flag == 1:
                status = "explicit_unknown"
            elif not selected:
                status = "known_flag_but_empty"
            elif any(attrs[i].startswith("other") for i in selected):
                status = "background_or_other"
            elif len(selected) != 1:
                status = "multiple_states"
            else:
                status = "usable_known_single_state"
                group_states[g] = selected[0]
            states[g][status] += 1
        bbox = a["bbox"]
        assert len(bbox) == 4 and bbox[2] > 0 and bbox[3] > 0
        im = images[a["image_id"]]
        rows.append({"annotation_id": a["id"], "image_id": a["image_id"],
                     "category_id": a["category_id"], "bbox": bbox,
                     "file_name": im.get("file_name"), "coco_url": im.get("coco_url"),
                     "image_width": im["width"], "image_height": im["height"],
                     "states": group_states,
                     "order": stable(seed, split, a["image_id"], a["id"])})
    counts["original_images"] = len(images)
    counts["object_images"] = len({r["image_id"] for r in rows})
    return rows, {"counts": dict(counts), "per_group_status": {g: dict(c) for g, c in states.items()}}, categories, attrs, set(images)


def representatives(rows, groups, values):
    selected = {}
    allowed = dict(zip(groups, values))
    for r in rows:
        if all(r["states"].get(g) in allowed[g] for g in groups):
            old = selected.get(r["image_id"])
            if old is None or r["order"] < old["order"]:
                selected[r["image_id"]] = r
    return list(selected.values())


def four_counts(rows, group_pair, values):
    g, h = group_pair
    cells = [(a, b) for a in values[0] for b in values[1]]
    counts = defaultdict(lambda: [0, 0, 0, 0])
    positions = {v: j for j, v in enumerate(cells)}
    for r in rows:
        counts[r["category_id"]][positions[(r["states"][g], r["states"][h])]] += 1
    balanced = {k: min(v) for k, v in counts.items() if min(v) > 0}
    return {"cell_image_counts": [sum(c[j] for c in counts.values()) for j in range(4)],
            "per_category_cell_counts": {str(k): v for k, v in counts.items()},
            "balanced_per_category_capacity": {str(k): v for k, v in balanced.items()},
            "category_balanced_images_per_cell": sum(balanced.values()),
            "best_single_category_images_per_cell": max(balanced.values(), default=0)}


def find_candidates(rows, group_pair, threshold):
    g, h = group_pair
    eligible = [r for r in rows if g in r["states"] and h in r["states"]]
    # Cheap upper bound using per-cell unique original-image counts. Only exact
    # representative counts, below, can pass the gate.
    by_cell = defaultdict(lambda: defaultdict(set))
    for r in eligible:
        by_cell[(r["states"][g], r["states"][h])][r["category_id"]].add(r["image_id"])
    left = sorted({a for a, b in by_cell})
    right = sorted({b for a, b in by_cell})
    candidates, upper_bound_candidates = [], 0
    best_upper_bound = {"count": 0}
    for a0, a1 in combinations(left, 2):
        for b0, b1 in combinations(right, 2):
            values = [[a0, a1], [b0, b1]]
            keys = [(a0, b0), (a0, b1), (a1, b0), (a1, b1)]
            cat_sets = [set(by_cell[k]) for k in keys]
            common = set.intersection(*cat_sets)
            upper = sum(min(len(by_cell[k][c]) for k in keys) for c in common)
            if upper > best_upper_bound["count"]:
                best_upper_bound = {"count": upper, "values": values,
                                    "cell_image_counts": [len(set().union(*by_cell[k].values())) if by_cell[k] else 0 for k in keys]}
            if upper < threshold:
                continue
            upper_bound_candidates += 1
            unique = representatives(eligible, group_pair, values)
            exact = four_counts(unique, group_pair, values)
            if exact["category_balanced_images_per_cell"] >= threshold:
                candidates.append({"group_pair": group_pair, "values": values, **exact})
    candidates.sort(key=lambda c: (
        -int(c["best_single_category_images_per_cell"] >= threshold),
        -c["category_balanced_images_per_cell"], c["values"]))
    return candidates, {"group_pair": group_pair,
                        "joint_known_singleton_object_count": len(eligible),
                        "joint_known_singleton_image_count": len({r["image_id"] for r in eligible}),
                        "value_pair_rectangles_checked": len(list(combinations(left, 2))) * len(list(combinations(right, 2))),
                        "best_category_balanced_upper_bound": best_upper_bound,
                        "upper_bound_passing_candidates": upper_bound_candidates,
                        "exact_passing_candidates": len(candidates),
                        "top_exact_candidates": candidates[:10]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CFG))
    args = parser.parse_args()
    start = time.monotonic()
    cfg = json.loads(Path(args.config).read_text())
    assert sha(ARCHIVE) == cfg["annotation_sha256"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run = ROOT / "experiments/runs" / (stamp + "_paco_coverage")
    run.mkdir(parents=True, exist_ok=False)
    (run / "code").mkdir()
    for p in [Path(__file__), ROOT / "scripts/download_paco_annotations.py", Path(args.config)]:
        shutil.copyfile(p, run / "code" / p.name)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    diff = subprocess.run(["git", "diff", "--binary"], cwd=ROOT, capture_output=True, check=True).stdout
    (run / "tracked_worktree.diff").write_bytes(diff)
    write(run / "runtime.json", {"command": sys.argv, "python": sys.version, "platform": platform.platform(),
          "git_commit": git, "code_snapshot_sha256": {p.name: sha(p) for p in (run / "code").iterdir()},
          "config_sha256": sha(Path(args.config)), "seed": cfg["seed"], "images_or_models_accessed": False})
    all_rows, summaries, image_sets = {}, {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        json_members = [n for n in archive.namelist() if n.endswith(".json") and not n.startswith("__MACOSX/")]
        member_info = []
        for split in ("train", "val", "test"):
            members = [n for n in json_members if Path(n).stem.endswith("_" + split)]
            assert len(members) == 1, (split, json_members)
            raw = archive.read(members[0])
            member_info.append({"split": split, "member": members[0], "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
            data = json.loads(raw)
            del raw
            all_rows[split], summaries[split], categories, attrs, image_sets[split] = summarize_split(data, split, cfg["seed"])
            del data
    overlaps = {a + "_" + b: len(image_sets[a] & image_sets[b]) for a, b in combinations(image_sets, 2)}
    assert all(v == 0 for v in overlaps.values()), "Official split image overlap needs explicit repair before use"
    threshold = cfg["gate"]["min_test_independent_original_images_per_cell"]
    screens, selected = [], None
    for group_pair in cfg["gate"]["group_pair_priority"]:
        candidates, screen = find_candidates(all_rows["test"], group_pair, threshold)
        screens.append(screen)
        if selected is None and candidates:
            selected = candidates[0]
    if selected:
        selected["attribute_names"] = [[attrs[i] for i in v] for v in selected["values"]]
        per_split = {}
        for split, rows in all_rows.items():
            selected_rows = representatives(rows, selected["group_pair"], selected["values"])
            per_split[split] = four_counts(selected_rows, selected["group_pair"], selected["values"])
            write(run / (split + "_selected_object_pool.json"), selected_rows)
        selected["per_split"] = per_split
    result = {
        "status": "annotation_gate_passed" if selected else "annotation_gate_failed_stop_before_images_or_models",
        "run_directory": str(run.relative_to(ROOT)),
        "config": cfg, "config_sha256": sha(Path(args.config)),
        "annotation_archive_sha256": sha(ARCHIVE), "annotation_members": member_info,
        "coverage": summaries, "official_split_image_overlap": overlaps,
        "categories": categories, "attributes": attrs, "group_pair_screens": screens,
        "selected": selected, "elapsed_seconds": time.monotonic() - start,
        "no_images_downloaded": True, "no_features_extracted": True,
        "no_model_run": True, "no_accuracy_result": True
    }
    write(run / "coverage.json", result)
    write(ROOT / "experiments/results/paco_coverage_20261015.json", result)
    print(json.dumps({k: result[k] for k in ("status", "run_directory", "coverage", "official_split_image_overlap", "selected", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
