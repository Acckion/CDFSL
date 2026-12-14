"""Independent reconstruction from immutable image/annotation and feature caches."""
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


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel")
    panel = Path(parser.parse_args().panel).resolve()
    started = time.monotonic()
    metadata, tasks = read(panel / "metadata.json"), read(panel / "tasks.json")
    mapping, images = read(panel / "reference_mapping.json"), read(panel / "images.json")
    observed = read(panel / "reference_measurements.json")
    results = read(panel / "reference_classification_tasks.json")
    summary = read(panel / "reference_classification_summary.json")
    z = np.load(panel / "features.npz")
    f = dict(zip(z["keys"].tolist(), z["features"].astype(float)))
    assert sha(panel / "tasks.json") == metadata["tasks_sha256"]
    assert sha(panel / "features.npz") == metadata["feature_cache_sha256"]
    assert len(tasks) == 8 and sum(sum(map(len, t[s])) for t in tasks for s in ["support", "query"]) == 240
    for disk in ["CropDiseases", "ISIC"]:
        index = read(ROOT / "datasets" / disk / "novel.json")
        manifest = read(ROOT / "datasets" / disk / "episodes_5shot_seed0.json")
        assert sha(ROOT / "datasets" / disk / "novel.json") == manifest["index_sha256"]
        for t in [t for t in tasks if t["disk"] == disk]:
            e = manifest["episodes"][t["episode"]]
            proto = np.array([np.mean([f[f"{disk}:{i}"] for i in g], axis=0) for g in e["support"]])
            proto /= np.linalg.norm(proto, axis=1, keepdims=True)
            ranked = sorted([(a, b, float(proto[a] @ proto[b])) for a, b in itertools.combinations(range(5), 2)], key=lambda p: (-p[2], p[0], p[1]))
            assert tuple(t["class_slots"]) == ranked[0][:2]
            for slot, actual_support, actual_query in zip(t["class_slots"], t["support"], t["query"]):
                assert actual_support == [f"{disk}:{i}" for i in e["support"][slot]]
                assert actual_query == [f"{disk}:{i}" for i in e["query"][slot][:10]]
            assert not set(k for g in t["support"] for k in g) & set(k for g in t["query"] for k in g)
    ham = read(ROOT / "datasets/raw/reference_annotations/HAM10000_segmentations_lesion_tschandl_kaggle_v1.provenance.json")
    assert sha(ROOT / ham["archive"]) == ham["sha256"]
    properties, verified, palette = {}, 0, 0
    with zipfile.ZipFile(ROOT / ham["archive"]) as archive:
        for key, row in images.items():
            assert sha(row["path"]) == row["file_sha256"]
            rec = mapping[key]
            if rec["reference_status"] != "external_dermatologist_reviewed":
                assert observed[key] is None
                continue
            mp = panel / rec["reference_mask"]
            assert mp.read_bytes() == archive.read(rec["source_member"])
            assert Path(row["path"]).stem in Path(rec["source_member"]).name
            with Image.open(row["path"]) as im:
                im.load()
                scale = min(1., 256 / max(im.size))
                size = tuple(max(2, round(v * scale)) for v in im.size)
                rgb = np.asarray(im.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=float)
            with Image.open(mp) as im:
                assert list(im.size) == row["native_size"]
                if im.mode == "P":
                    palette += 1
                mask = np.asarray(im.convert("L").resize(size, Image.Resampling.NEAREST)) > 0
            eroded = np.asarray(Image.fromarray(mask.astype("uint8") * 255).filter(ImageFilter.MinFilter(11))) > 0
            boundary = mask & ~eroded
            if eroded.sum() < 8 or boundary.sum() < 8:
                assert observed[key] is None
                continue
            gray = (rgb[:, :, 0] * .299 + rgb[:, :, 1] * .587 + rgb[:, :, 2] * .114) / 255
            gy, gx = np.gradient(gray)
            edge = np.sqrt(gx ** 2 + gy ** 2)
            value = [float(gray[eroded].mean() - gray[boundary].mean()),
                     float(edge[eroded].mean() - edge[boundary].mean()), float(mask.mean())]
            np.testing.assert_allclose(value, observed[key], atol=1e-10, rtol=1e-9)
            properties[key] = value
            verified += 1
    for t, result in zip(tasks, results):
        support, query = [k for g in t["support"] for k in g], [k for g in t["query"] for k in g]
        true = np.array([0] * 10 + [1] * 10)
        proto = np.array([np.mean([f[k] for k in g], axis=0) for g in t["support"]])
        proto /= np.linalg.norm(proto, axis=1, keepdims=True)
        base = (np.array([f[k] for k in query]) @ proto.T).argmax(1)
        assert base.tolist() == result["baseline_predictions"]
        assert float(np.mean(base == true) * 100) == result["baseline_accuracy_pct"]
        if not all(k in properties for k in support + query):
            assert result["reference_accuracy_pct"] is None
            continue
        x = np.array([properties[k] for k in support])
        q = np.array([properties[k] for k in query])
        mu, std = x.mean(0), np.maximum(x.std(0), 1e-6)
        design = np.column_stack([(x - mu) / std, np.ones(10)])
        # Augmented least squares is independent of the runner's normal-
        # equation solve; the intercept is deliberately unpenalized.
        augmented = np.vstack([design, np.column_stack([np.eye(3), np.zeros(3)])])
        labels = np.r_[np.array([-1.] * 5 + [1.] * 5), np.zeros(3)]
        coef = np.linalg.lstsq(augmented, labels, rcond=None)[0]
        score = np.column_stack([(q - mu) / std, np.ones(20)]) @ coef
        np.testing.assert_allclose(score, result["reference_scores"], atol=1e-8, rtol=1e-8)
        assert (score > 0).astype(int).tolist() == result["reference_predictions"]
        assert float(np.mean((score > 0) == true) * 100) == result["reference_accuracy_pct"]
    for domain, stats in summary["summary"].items():
        valid = [r for r in results if r["dataset"] == domain and r["reference_accuracy_pct"] is not None]
        assert len(valid) == stats["complete_reference_tasks"]
        if valid:
            values = np.array([r["reference_accuracy_pct"] for r in valid])
            np.testing.assert_allclose(values.mean(), stats["reference_accuracy_pct"]["mean"])
            np.testing.assert_allclose(1.96 * values.std(ddof=1) / np.sqrt(len(values)), stats["reference_accuracy_pct"]["half_width_95"])
    report = {"status": "passed", "tasks": len(tasks), "image_assignments": 240, "unique_images": len(images),
              "reference_measurements_reconstructed": verified, "palette_masks_decoded_as_luminance": palette,
              "raw_masks_equal_author_archive": True, "pair_selection_support_only_verified": True,
              "ridge_solver": "independent augmented least squares", "intervention_launched": False,
              "script_sha256": sha(Path(__file__)), "elapsed_seconds": time.monotonic() - started,
              "summary_sha256": sha(panel / "reference_classification_summary.json")}
    (panel / "reference_independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
