"""Cross-check a shared reference panel against the separately prepared panel.

Reads raw images and author masks; imports no feature/measurement runner. The
separate frozen CLIP cache supplies an additional baseline replication.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("own_panel", type=Path)
    parser.add_argument("shared_panel", type=Path)
    parser.add_argument("support_replay", type=Path)
    args = parser.parse_args()
    own, shared, replay = (p.resolve() for p in
                           (args.own_panel, args.shared_panel, args.support_replay))
    started = time.monotonic()
    rows, own_tasks = read(own / "blinded_mapping_private.json"), read(own / "tasks.json")
    tasks = read(shared / "tasks.json")
    images, mapping = read(shared / "images.json"), read(shared / "reference_mapping.json")
    measured = read(shared / "reference_measurements.json")
    results = read(shared / "reference_classification_tasks.json")
    support_rows = read(replay / "all_support_rows.json")
    with np.load(replay / "all_support_features.npz") as z:
        support_features = z["features"].astype(float)
    with np.load(own / "clip_features.npz") as z:
        features = {f"{r['disk']}:{r['image_id']}": z[r["blind_id"]].astype(float)
                    for r in rows}
    assert len(tasks) == len(own_tasks) == 8 and len(rows) == 240 and len(images) == 239
    for n, (task, old) in enumerate(zip(tasks, own_tasks)):
        assert (task["disk"], task["episode"], task["class_slots"]) == (
            old["disk"], old["episode"], old["pair_slots"])
        for split in ("support", "query"):
            expected = [[f"{r['disk']}:{r['image_id']}" for r in sorted(
                (r for r in rows if r["task_id"] == n and r["split"] == split
                 and r["pair_label"] == label), key=lambda r: r["position"])]
                for label in (0, 1)]
            assert task[split] == expected
        group = [(r, f) for r, f in zip(support_rows, support_features)
                 if r["disk"] == task["disk"] and r["episode"] == task["episode"]]
        prototypes = np.array([np.mean([f for r, f in group if r["class_slot"] == s], 0)
                               for s in range(5)])
        prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
        ranked = sorted(itertools.combinations(range(5), 2),
                        key=lambda p: (-float(prototypes[p[0]] @ prototypes[p[1]]), p))
        assert tuple(task["class_slots"]) == ranked[0]

    provenance = read(ROOT / "datasets/raw/reference_annotations/"
                      "HAM10000_segmentations_lesion_tschandl_kaggle_v1.provenance.json")
    archive_path = ROOT / provenance["archive"]
    assert sha(archive_path) == provenance["sha256"]
    values, palette = {}, 0
    with zipfile.ZipFile(archive_path) as archive:
        for key, image in images.items():
            assert sha(Path(image["path"])) == image["file_sha256"]
            ref = mapping[key]
            if ref["reference_status"] != "external_dermatologist_reviewed":
                assert measured[key] is None
                continue
            mask_path = shared / ref["reference_mask"]
            assert mask_path.read_bytes() == archive.read(ref["source_member"])
            assert Path(image["path"]).stem in Path(ref["source_member"]).name
            with Image.open(image["path"]) as original:
                scale = min(1., 256. / max(original.size))
                size = tuple(max(2, round(v * scale)) for v in original.size)
                rgb = np.asarray(original.convert("RGB").resize(
                    size, Image.Resampling.LANCZOS), dtype=float) / 255.
            with Image.open(mask_path) as mask:
                assert list(mask.size) == image["native_size"]
                palette += mask.mode == "P"
                region = np.asarray(mask.convert("L").resize(
                    size, Image.Resampling.NEAREST)) > 0
            core = np.asarray(Image.fromarray(region.astype("uint8") * 255).filter(
                ImageFilter.MinFilter(11))) > 0
            rim = region & ~core
            assert core.sum() >= 8 and rim.sum() >= 8
            luminance = rgb @ np.array([.299, .587, .114])
            dy, dx = np.gradient(luminance)
            gradient = np.hypot(dx, dy)
            value = np.array([luminance[core].mean() - luminance[rim].mean(),
                              gradient[core].mean() - gradient[rim].mean(), region.mean()])
            np.testing.assert_allclose(value, measured[key], atol=1e-10, rtol=1e-9)
            values[key] = value
    assert len(values) == 119 and palette == 6
    task_results = []
    for task, result in zip(tasks, results):
        support = [key for group in task["support"] for key in group]
        query = [key for group in task["query"] for key in group]
        assert result["task_id"] == task["task_id"]
        prototypes = np.array([np.mean([features[k] for k in group], 0)
                               for group in task["support"]])
        prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
        baseline = (np.array([features[k] for k in query]) @ prototypes.T).argmax(1)
        assert baseline.tolist() == result["baseline_predictions"]
        if not all(k in values for k in support + query):
            assert result["reference_accuracy_pct"] is None
            continue
        x, q = np.array([values[k] for k in support]), np.array([values[k] for k in query])
        mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
        design = np.column_stack([(x - mean) / std, np.ones(10)])
        penalty = np.column_stack([np.eye(3), np.zeros(3)])
        targets = np.r_[np.full(5, -1.), np.ones(5), np.zeros(3)]
        coef = np.linalg.lstsq(np.vstack([design, penalty]), targets, rcond=None)[0]
        score = np.column_stack([(q - mean) / std, np.ones(20)]) @ coef
        predicted = (score > 0).astype(int)
        np.testing.assert_allclose(score, result["reference_scores"], atol=1e-8, rtol=1e-8)
        assert predicted.tolist() == result["reference_predictions"]
        labels = np.repeat([0, 1], 10)
        attribute_accuracy = float(np.mean(predicted == labels) * 100)
        assert attribute_accuracy == result["reference_accuracy_pct"]
        task_results.append({"task_id": task["task_id"], "attribute_accuracy_percent": attribute_accuracy,
                             "own_cache_clip_accuracy_percent": float(np.mean(baseline == labels) * 100)})
    assert len(task_results) == 4
    report = {"status": "passed", "same_tasks_and_assignments": True,
              "support_only_pair_selection_verified": True,
              "author_mask_archive_sha256": provenance["sha256"],
              "raw_images_verified": len(images), "reference_measurements_reconstructed": len(values),
              "palette_masks_decoded_as_luminance": palette,
              "ridge_solver": "augmented least squares; lambda=1; unpenalized intercept",
              "baseline_reproduced_from_separate_feature_cache": True,
              "per_task": task_results, "GPU_work": False, "target_query_tuning": False,
              "shared_panel": str(shared.relative_to(ROOT)),
              "script_sha256": sha(Path(__file__)), "elapsed_seconds": time.monotonic() - started}
    output = own / "author_reference_crosscheck.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
