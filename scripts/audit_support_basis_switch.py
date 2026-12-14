"""Independent data, feature, readout, ranking, and fixed-gate arithmetic audit."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from prepare_support_basis_switch import ROOT, read, write
import compare_adaptation as base


def tensor_digest(state):
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].contiguous()
        h.update(name.encode()); h.update(str(t.dtype).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def independent_ridge(z, y):
    # Solve an uncentered augmented primal problem, unlike the reporting dual solve.
    z = torch.as_tensor(z, dtype=torch.float64)
    design = torch.cat([z, torch.ones(len(z), 1, dtype=torch.float64)], 1)
    a = design[:10]
    penalty = torch.eye(design.shape[1], dtype=torch.float64)
    penalty[-1, -1] = 0
    w = torch.linalg.solve(a.T @ a + penalty, a.T @ torch.tensor(y, dtype=torch.float64))
    return (design @ w).numpy()


def independent_rank(f1, f2, qfine, tol):
    all_margins = []
    for features in [f1, f2]:
        q = np.array(features[10:], dtype=np.float64)
        q /= np.sqrt(np.sum(q * q, axis=1, keepdims=True))
        # Squared Euclidean distances give the same order for normalized features.
        d = np.sum((q[:, None, :] - q[None, :, :]) ** 2, axis=-1) / 2
        groups = []
        for fine in range(4):
            a, b, c = [np.flatnonzero(qfine == x) for x in (fine, fine ^ 1, fine ^ 2)]
            groups.append(d[np.ix_(a, c)][:, None, :] - d[np.ix_(a, b)][:, :, None])
        all_margins.append(groups)
    scores = []
    for sign, margins in zip([1, -1], all_margins):
        rates = []
        for values in margins:
            v = sign * values
            rates.append((np.count_nonzero(v > tol) + .5 * np.count_nonzero(np.abs(v) <= tol)) / v.size)
        scores.append(np.mean(rates) * 100)
    return float(np.mean(scores))


def main(run):
    started = time.monotonic()
    torch.set_num_threads(2)
    m = read(run / "metadata.json"); cfg = m["config"]
    assert m["status"] == "completed" and not m["failures"]
    for src, digest in m["source_hashes"].items():
        assert base.sha256(ROOT / src) == digest
        assert base.sha256(run / Path(src).name) == digest
    for name, digest in m["imported_source_sha256"].items():
        assert base.sha256(ROOT / "clip_baseline" / name) == digest
    assert not __import__('subprocess').check_output(["git", "diff", "--", "clip_baseline"], cwd=ROOT)
    ip = ROOT / cfg["index"]; index = read(ip)
    assert base.sha256(ip) == m["index_sha256"]
    assert base.sha256(index["array_path"]) == index["array_sha256"] == m["array_sha256"]
    for f, key in [("tasks.json", "tasks_sha256"), ("images.json", "images_sha256"), ("exclusions.json", "exclusions_sha256")]:
        assert base.sha256(run / f) == m[key]
    exclusion = read(run / "exclusions.json")
    original = torch.load(ROOT / cfg["old_validation_cache"], map_location="cpu", weights_only=True)
    ex = set(original["array_ids"])
    for p, item in exclusion["sources"].items():
        assert base.sha256(ROOT / p) == item["sha256"]
        ex.update(item["array_ids"])
    exhash = {index["image_sha256"][i] for i in ex}
    ex.update(i for ids in index["class_indices"].values() for i in ids if index["image_sha256"][i] in exhash)
    assert sorted(ex) == exclusion["excluded_array_ids"]
    rng = np.random.default_rng(cfg["manifest_seed"])
    used = set(ex)
    tasks = read(run / "tasks.json")
    images = read(run / "images.json")
    array = np.load(index["array_path"], mmap_mode="r")
    for task in tasks:
        classes = rng.choice(index["class_names"], 4, replace=False).tolist()
        assert classes == task["fine_classes_ABCD"]
        for n, ns, nq, support, query in zip(classes, cfg["support_counts_ABCD"], cfg["query_counts_ABCD"], task["support"], task["query"]):
            pool = [i for i in index["class_indices"][n] if i not in used]
            chosen = rng.choice(pool, ns + nq, replace=False).tolist()
            assert chosen == support + query
            used.update(chosen)
            for i in chosen:
                assert hashlib.sha256(array[i].tobytes()).hexdigest() == images[str(i)]["pixel_sha256"] == index["image_sha256"][i]
    assert len(used - ex) == len(images) == 800
    assert len({x["pixel_sha256"] for x in images.values()}) == 800
    rows = [json.loads(s) for s in (run / "full_conditions.jsonl").read_text().splitlines()]
    assert len(rows) == 40
    assert base.sha256(run / "full_conditions.jsonl") == m["stages"]["full"]["conditions_sha256"]
    by = {(r["block"], r["task"]): r for r in rows}
    saved = read(run / "per_block_results.json")
    values = {k: [] for k in ["rank_correct_pct", "M_minus_F_pp", "M_minus_X_pp", "F_accuracy_pct", "M_accuracy_pct", "X_accuracy_pct", "native_joint_accuracy_pct"]}
    for task, result in zip(tasks, saved):
        zs, init_hashes = [], []
        fine = np.repeat(np.arange(4), cfg["query_counts_ABCD"])
        sfine = np.repeat(np.arange(4), cfg["support_counts_ABCD"])
        ids = [i for split in ["support", "query"] for group in task[split] for i in group]
        for key in ["T1", "T2"]:
            r = by[task["block"], key]
            assert r["steps"] == 100 and r["frozen_state_exact"] and not r["query_labels_passed_to_model"]
            assert r["initialization_seed"] == 2020 + task["block"] and r["optimizer_seed"] == 100002020 + task["block"]
            assert base.sha256(run / r["output"]) == r["output_sha256"]
            assert base.sha256(run / r["adapters"]) == r["adapters_sha256"]
            state = torch.load(run / r["adapters"], map_location="cpu", weights_only=True)
            assert tensor_digest(state["initial"]) == r["initial_adapters_sha256"]
            assert tensor_digest(state["trained"]) == r["trained_adapters_sha256"]
            assert state["initial"].keys() == state["trained"].keys()
            changed = [n for n in state["initial"] if not torch.equal(state["initial"][n], state["trained"][n])]
            assert changed == r["changed_names"]
            assert "prompt_learner.ctx" in changed
            assert any("image_encoder" in n for n in changed) and any("text_encoder" in n for n in changed)
            init_hashes.append(r["initial_adapters_sha256"])
            with np.load(run / r["output"]) as f:
                z = {n: f[n] for n in f.files}
            assert z["array_ids"].tolist() == ids
            assert z["support_labels"].tolist() == np.array(cfg["task_class_labels_ABCD"][key])[sfine].tolist()
            for name in ["features", "frozen_features"]:
                np.testing.assert_allclose(np.linalg.norm(z[name], axis=-1), 1, atol=1e-6)
            zs.append(z)
        assert init_hashes[0] == init_hashes[1]
        np.testing.assert_array_equal(zs[0]["initial_logits"], zs[1]["initial_logits"])
        np.testing.assert_array_equal(zs[0]["frozen_features"], zs[1]["frozen_features"])
        ranking = independent_rank(zs[0]["features"], zs[1]["features"], fine, cfg["ranking_tolerance"])
        np.testing.assert_allclose(ranking, result["rank_correct_pct"], atol=1e-10)
        values["rank_correct_pct"].append(ranking)
        acc = {n: [] for n in ["F", "M", "X", "native_joint"]}
        for t, key in enumerate(["T1", "T2"]):
            group = np.array(cfg["task_class_labels_ABCD"][key])
            sy, qy = group[sfine], group[fine]
            for name, z in {"F": zs[0]["frozen_features"], "M": zs[t]["features"], "X": zs[1-t]["features"]}.items():
                scores = independent_ridge(z, sy)[10:]
                expected = result["task_results"][key]["methods"][name]
                np.testing.assert_allclose(scores, expected["scores"], atol=1e-10)
                pred = (scores >= .5).astype(int)
                assert pred.tolist() == expected["predictions"]
                acc[name].append(float(100 * np.mean(pred == qy)))
            native = float(100 * np.mean(zs[t]["native_logits"][10:].argmax(1) == qy))
            acc["native_joint"].append(native)
            assert native == result["task_results"][key]["methods"]["native_joint"]["accuracy_pct"]
        for n in acc:
            values[n + "_accuracy_pct"].append(float(np.mean(acc[n])))
        for n in ["F", "X"]:
            values[f"M_minus_{n}_pp"].append(float(np.mean(acc["M"]) - np.mean(acc[n])))
    summary = read(run / "summary.json")
    draws = np.random.default_rng(cfg["statistics"]["bootstrap_seed"]).integers(0, 20, (4000, 20))
    for name, v in values.items():
        v = np.array(v)
        expected = summary["statistics"][name]
        np.testing.assert_allclose(v.mean(), expected["mean"], atol=1e-10)
        np.testing.assert_allclose(np.percentile(v[draws].mean(1), [2.5, 97.5]), expected["bootstrap_95"], atol=1e-10)
    s = summary["statistics"]
    gates = {"rank": s["rank_correct_pct"]["mean"] >= 60 and s["rank_correct_pct"]["bootstrap_95"][0] > 50}
    gates.update({n: s[n]["mean"] >= 2 and s[n]["bootstrap_95"][0] > 0 for n in ["M_minus_X_pp", "M_minus_F_pp"]})
    assert gates == summary["gate_components"]
    assert summary["continue_gate_met"] == (all(gates.values()) and s["F_accuracy_pct"]["mean"] < 98)
    audit = {"status": "passed", "paired_blocks": 20, "fits": 40, "image_hashes_verified": 800,
             "initial_and_trained_adapter_checkpoints": 40, "independent_primal_readout_predictions": 3600,
             "ranking": "squared Euclidean distance on normalized embeddings, all held-out triplets",
             "bootstrap_draws": 4000, "retrained_optimization": False, "runtime_seconds": time.monotonic() - started,
             "auditor_sha256": base.sha256(Path(__file__))}
    assert audit["runtime_seconds"] <= cfg["budget"]["CPU_audit_seconds"]
    write(run / "independent_audit.json", audit)
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    main(p.parse_args().run.resolve())
