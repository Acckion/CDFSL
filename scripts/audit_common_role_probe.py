"""Reconstruct reference roles, random controls and classifiers without runner imports."""
import argparse
import hashlib
import io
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


def unit(v):
    return v / np.sqrt(np.sum(v * v))


def random_seed(cfg, key, kind, replica):
    return int.from_bytes(hashlib.sha256(f"{cfg['control_seed']}:{key}:{kind}:{replica}".encode()).digest()[:8], "little")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--stage", choices=["old", "new"], required=True)
    args = parser.parse_args()
    start = time.monotonic()
    run, stage = args.run.resolve(), args.stage
    meta, cfg = read(run / "metadata.json"), read(run / "common_role_information_probe.json")
    assert sha(run / "common_role_information_probe.json") == meta["config_sha256"]
    assert sha(run / "new_manifest.json") == meta["manifest_sha256"]
    assert sha(ROOT / "datasets/ISIC/novel.json") == meta["index_sha256"]
    assert meta["stages"][stage]["status"] == "completed"
    assert sha(run / f"{stage}_results.json") == meta["stages"][stage]["result_sha256"]
    index = read(ROOT / "datasets/ISIC/novel.json")
    manifest = read(run / "new_manifest.json")
    rng = np.random.default_rng(cfg["new_manifest_seed"])
    pools = {}
    for label in range(7):
        ids = [i for i, y in enumerate(index["image_labels"]) if y == label and i not in set(manifest["excluded_old_image_ids"])]
        order = rng.permutation(ids)
        n = int(len(order) * .4)
        pools[str(label)] = {"support": order[:n].tolist(), "query": order[n:].tolist()}
    assert pools == manifest["pools"]
    for ep in manifest["episodes"]:
        classes = rng.choice(7, 5, replace=False).tolist()
        support = [rng.choice(pools[str(c)]["support"], 5, replace=False).tolist() for c in classes]
        query = [rng.choice(pools[str(c)]["query"], 15, replace=False).tolist() for c in classes]
        assert (classes, support, query) == (ep["class_ids"], ep["support"], ep["query"])
        assert len(set(i for g in support + query for i in g)) == 100
    old_path = ROOT / cfg["old_panel"]
    with np.load(old_path / "features.npz") as z:
        old_features = dict(zip(z["keys"].tolist(), z["features"]))
    assert sorted(int(k.split(":")[1]) for k in old_features if k.startswith("ISIC:")) == manifest["excluded_old_image_ids"]
    all_support = {i for ep in manifest["episodes"] for g in ep["support"] for i in g}
    all_query = {i for ep in manifest["episodes"] for g in ep["query"] for i in g}
    assert not all_support & all_query
    assert not (all_support | all_query) & set(manifest["excluded_old_image_ids"])
    provenance = read(ROOT / cfg["annotation_provenance"])
    assert sha(ROOT / provenance["archive"]) == meta["annotation_archive_sha256"]
    images, data = read(run / "images.json"), {}
    palette = 0
    with zipfile.ZipFile(ROOT / provenance["archive"]) as archive:
        for key, record in images.items():
            image_path = Path(record["path"])
            assert image_path == Path(index["image_names"][record["image_id"]])
            assert sha(image_path) == record["image_sha256"]
            raw = archive.read(record["mask_member"])
            assert hashlib.sha256(raw).hexdigest() == record["mask_sha256"]
            assert image_path.stem in Path(record["mask_member"]).name
            with Image.open(image_path) as original:
                original.verify()
            with Image.open(io.BytesIO(raw)) as mask:
                assert list(mask.size) == record["native_size"]
                palette += mask.mode == "P"
                factor = min(1., 256. / max(mask.size))
                size = tuple(max(2, round(v * factor)) for v in mask.size)
                foreground = np.asarray(mask.convert("L").resize(size, Image.Resampling.NEAREST)) > 0
            inside = np.asarray(Image.fromarray(foreground.astype("uint8") * 255).filter(ImageFilter.MinFilter(11))) > 0
            outside = foreground & ~inside
            def model_mask(mask):
                return np.asarray(Image.fromarray(mask).resize((257, 257), Image.Resampling.NEAREST))[16:240, 16:240] > 0
            core, rim = model_mask(inside), model_mask(outside)
            cp = run / record["cache"]
            assert sha(cp) == record["cache_sha256"]
            with np.load(cp) as z:
                np.testing.assert_array_equal(np.unpackbits(z["core"]).reshape(224, 224), core)
                np.testing.assert_array_equal(np.unpackbits(z["rim"]).reshape(224, 224), rim)
                tokens, cls, cached = z["tokens"].astype(float), z["cls"].astype(float), z["representations"]
            assert tokens.shape == (196, 512)
            assert [int(core.sum()), int(rim.sum())] == record["role_pixels"]
            def pool(m):
                w = np.array([m[y:y+16, x:x+16].mean() for y in range(0, 224, 16) for x in range(0, 224, 16)])
                return unit(w @ tokens / w.sum())
            def dup(v):
                return np.concatenate([v, v]) / np.sqrt(2.)
            values = {"A_cls": dup(unit(cls)), "A_patch": dup(unit(tokens.astype("float32").mean(0).astype(float))),
                      "B_foreground": dup(pool(core | rim)) if (core | rim).sum() >= 8 else None}
            valid = min(core.sum(), rim.sum()) >= 8
            values["C_roles"] = np.r_[pool(core), pool(rim)] / np.sqrt(2.) if valid else None
            for replica in range(5):
                d, e = f"D_random_r{replica}", f"E_swap_r{replica}"
                values[d] = values[e] = None
                if valid:
                    occupied = np.flatnonzero(core | rim)
                    perm = np.random.default_rng(random_seed(cfg, key, "D", replica)).permutation(occupied)
                    random_core = np.zeros((224, 224), bool)
                    random_core.flat[perm[:core.sum()]] = True
                    random_rim = (core | rim) & ~random_core
                    assert random_core.sum() == core.sum() and random_rim.sum() == rim.sum()
                    values[d] = np.r_[pool(random_core), pool(random_rim)] / np.sqrt(2.)
                    permute = bool(np.random.default_rng(random_seed(cfg, key, "E", replica)).integers(0, 2))
                    values[e] = (np.r_[pool(rim), pool(core)] if permute else np.r_[pool(core), pool(rim)]) / np.sqrt(2.)
            reconstructed = np.array([values[name] if values[name] is not None else np.full(1024, np.nan) for name in cfg["methods"]])
            np.testing.assert_allclose(reconstructed, cached, atol=1e-9, rtol=1e-8, equal_nan=True)
            if key in old_features:
                np.testing.assert_allclose(cls, old_features[key], atol=2e-5, rtol=1e-4)
            data[key] = {"cls": cls, "representations": reconstructed}
    tasks = read(run / ("old_tasks.json" if stage == "old" else "new_tasks.json"))
    if stage == "new":
        assert meta["stages"][stage]["pairs_locked_before_query_encoding"]
        assert sha(run / "new_tasks.json") == meta["stages"][stage]["tasks_sha256"]
        for task, ep in zip(tasks, manifest["episodes"]):
            proto = np.array([unit(np.mean([data[f"ISIC:{i}"]["cls"] for i in g], axis=0)) for g in ep["support"]])
            pairs = list(itertools.combinations(range(5), 2))
            pair = sorted(pairs, key=lambda p: (-float(proto[p[0]] @ proto[p[1]]), p))[0]
            assert list(pair) == task["class_slots"]
            for slot, support, query in zip(pair, task["support"], task["query"]):
                assert support == [f"ISIC:{i}" for i in ep["support"][slot]]
                assert query == [f"ISIC:{i}" for i in ep["query"][slot][:10]]
    result = read(run / f"{stage}_results.json")
    def independent_scores(x, q):
        xc = x - np.mean(x, 0)
        eigenvalues, basis = np.linalg.eigh(xc @ xc.T)
        y = np.array([-1.] * 5 + [1.] * 5)
        dual = basis @ ((basis.T @ y) / (eigenvalues + 1.))
        return (q - np.mean(x, 0)) @ xc.T @ dual
    independently_scored = []
    for task, row in zip(tasks, result["tasks"]):
        support, query = ([k for g in task[split] for k in g] for split in ("support", "query"))
        assert row["task_id"] == task["task_id"] and row["query_keys"] == query
        assert not set(support) & set(query)
        for label, (ss, qq) in enumerate(zip(task["support"], task["query"])):
            assert all(index["image_labels"][int(k.split(":")[1])] == task["class_ids"][label] for k in ss + qq)
        x = np.array([data[k]["representations"] for k in support])
        q = np.array([data[k]["representations"] for k in query])
        baseline_scores = independent_scores(x[:, 0], q[:, 0])
        truth = np.repeat([0, 1], 10)
        accuracies = {}
        for column, method in enumerate(cfg["methods"]):
            valid = np.isfinite(q[:, column]).all(1) & np.isfinite(x[:, column]).all()
            assert valid.tolist() == row["available"][method]
            score = baseline_scores.copy()
            if valid.any():
                score[valid] = independent_scores(x[:, column], q[valid, column])
            np.testing.assert_allclose(score, row["scores"][method], atol=1e-8, rtol=1e-8)
            pred = (score > 0).astype(int)
            assert pred.tolist() == row["predictions"][method]
            accuracies[method] = float((pred == truth).mean() * 100)
            assert accuracies[method] == row["accuracy_percent"][method]
        proto = np.array([unit(np.mean([data[k]["cls"] for k in g], 0)) for g in task["support"]])
        native = np.argmax(np.array([data[k]["cls"] for k in query]) @ proto.T, 1)
        assert native.tolist() == row["predictions"]["native_cosine"]
        accuracies["native_cosine"] = float((native == truth).mean() * 100)
        for family in ("D", "E"):
            accuracies[f"{family}_mean"] = float(np.mean([v for k, v in accuracies.items() if k.startswith(family + "_")]))
        independently_scored.append(accuracies)
    def check_interval(values, report):
        np.testing.assert_allclose(np.mean(values), report["mean"], atol=1e-12)
        np.testing.assert_allclose(1.96 * np.std(values, ddof=1) / np.sqrt(len(values)), report["half_width_95"], atol=1e-12)
    for method, stats in result["summary"]["accuracy_percent"].items():
        check_interval([r[method] for r in independently_scored], stats)
    for method, stats in result["summary"]["paired_differences_pp"].items():
        check_interval([r["C_roles"] - r[method] for r in independently_scored], stats)
    for method, stats in result["summary"]["available_only_accuracy_percent"].items():
        correct = count = corrected = harmed = 0
        for row in result["tasks"]:
            pred = np.array(row["predictions"][method])
            native = np.array(row["predictions"]["native_cosine"])
            truth = np.array(row["true_labels"])
            valid = np.array(row["available"][method])
            correct += ((pred == truth) & valid).sum()
            count += valid.sum()
            corrected += ((pred == truth) & (native != truth)).sum()
            harmed += ((pred != truth) & (native == truth)).sum()
        assert count == stats["available_queries"] and count / (20 * len(tasks)) == stats["coverage"]
        assert stats["accuracy_percent"] == (correct * 100 / count if count else None)
        assert result["summary"]["correct_harm_vs_native"][method] == {"corrected": int(corrected), "harmed": int(harmed)}
    report = {"status": "passed", "stage": stage, "tasks": len(tasks), "image_caches_verified": len(images),
              "raw_reference_and_role_reconstruction": True, "control_replicates_verified": 5,
              "palette_masks": palette, "new_manifest_reproduced_from_seed": True,
              "new_support_query_pools_globally_disjoint": True,
              "independent_classifier": "Gram eigendecomposition, no runner imports",
              "query_label_selection": False, "medical_role_validity_established": False,
              "auditor_sha256": sha(Path(__file__)), "results_sha256": sha(run / f"{stage}_results.json"),
              "elapsed_seconds": time.monotonic() - start}
    (run / f"{stage}_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
