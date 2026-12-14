"""One fixed CPU response-interface sufficiency diagnostic; no query labels."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/response_interface_sufficiency.json"


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def load_scores(p):
    with np.load(p, allow_pickle=False) as a:
        z = {k: a[k].astype(np.float64) for k in ("original", "changed")}
    assert all(np.isfinite(v).all() for v in z.values())
    assert z["original"].shape == (100, 5) and z["changed"].shape == (100, 2, 5)
    return z


def center(x):
    return x - x.mean(-1, keepdims=True)


def response(z):
    return center(z["changed"] - z["original"][:, None])


def inputs(z):
    a = center(z["original"])
    return np.concatenate((np.broadcast_to(a[:, None], (100, 2, 5)), response(z)), axis=-1)


def regression(x, rn, target, lam, floor):
    mu = x[:25].mean(0)
    xc = (x - mu).reshape(100, 2, 2, 5)
    scale = np.maximum(np.sqrt(np.mean(xc[:25] ** 2, axis=(0, 1, 3))), floor)
    xn = (xc / scale[None, None, :, None]).reshape(100, 2, 10)
    residual = target - rn[:25]
    intercept = residual.mean(0)
    X = xn[:25].reshape(50, 10)
    Y = (residual - intercept).reshape(50, 5)
    W = np.linalg.solve(X.T @ X + len(X) * lam * np.eye(10), X.T @ Y)
    prediction = rn + intercept + xn @ W
    # Independent dual-kernel reconstruction of the same finite optimum.
    alpha = np.linalg.solve(X @ X.T + len(X) * lam * np.eye(len(X)), Y)
    dual = rn + intercept + (xn.reshape(200, 10) @ X.T @ alpha).reshape(100, 2, 5)
    error = float(np.max(np.abs(prediction - dual)))
    assert error < 1e-9 * max(1., float(np.max(np.abs(prediction))))
    np.testing.assert_allclose(prediction.mean(-1), 0., atol=1e-10, rtol=0)
    return prediction, dict(mu=mu, scale=scale, intercept=intercept, W=W), error


def smoke():
    rng = np.random.default_rng(84502)
    z = dict(original=rng.normal(size=(100, 5)), changed=rng.normal(size=(100, 2, 5)))
    rn, x = response(z), inputs(z)
    target = center(rng.normal(size=(25, 2, 5)))
    identity, _, e0 = regression(x, rn, rn[:25], 1., 1e-8)
    np.testing.assert_array_equal(identity, rn)
    p, _, e1 = regression(x, rn, target, 1., 1e-8)
    perm = rng.permutation(5)
    zz = {k: v[..., perm] for k, v in z.items()}
    pp, _, e2 = regression(inputs(zz), response(zz), target[..., perm], 1., 1e-8)
    np.testing.assert_allclose(pp, p[..., perm], atol=1e-12, rtol=0)
    return dict(status="passed", native_identity_exact=True, class_permutation_equivariant=True,
                max_primal_dual_error=max(e0, e1, e2))


def prepare():
    started = time.monotonic()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    cfg = read(CONFIG)
    signal.setitimer(signal.ITIMER_REAL, cfg["budget"]["prepare_seconds"])
    p, q = ROOT / cfg["parent_run"], ROOT / cfg["pure_run"]
    for run in (p, q):
        assert read(run / "metadata.json")["status"] == "completed_audited"
        assert read(run / "audit.json")["status"] == "passed"
    tasks = read(p / "tasks.json")
    assert len(tasks) == 64
    for d in cfg["datasets"]:
        assert sorted(t["episode_id"] for t in tasks if t["dataset"] == d) == cfg["episode_ids"]
    old = {x["task_id"]: x for x in read(p / "inputs.json")}
    base = {(r["task_id"], r["condition"]): r for r in read(p / "baseline_outputs.json")}
    trained = {(r["task_id"], r["condition"]): r for r in rows(p / "full_conditions.jsonl")}
    pure = {(r["task_id"], r["condition"]): r for r in rows(q / "full_conditions.jsonl")}
    sources = []
    for t in tasks:
        tid = t["task_id"]
        item = dict(task_id=tid, dataset=t["dataset"], episode_id=t["episode_id"],
                    teacher=dict(path=str(p / old[tid]["teacher_path"]), sha256=old[tid]["teacher_sha256"]),
                    native=dict(path=str(p / base[tid, "native"]["output"]),
                                sha256=base[tid, "native"]["output_sha256"]),
                    archived_response=dict(path=str(p / trained[tid, "response"]["output"]),
                                           sha256=trained[tid, "response"]["output_sha256"]))
        if (tid, "pure_common") in pure:
            r = pure[tid, "pure_common"]
            item["pure_common"] = dict(path=str(q / r["output"]), sha256=r["output_sha256"])
        for value in item.values():
            if isinstance(value, dict):
                assert sha(value["path"]) == value["sha256"]
        sources.append(item)
    assert sum("pure_common" in r for r in sources) == 16
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_response_interface_sufficiency")
    run.mkdir()
    files = [str(Path(__file__).relative_to(ROOT)), str(CONFIG.relative_to(ROOT)),
             cfg["literature"], "docs/EXPERIMENT_RULES.md", "AGENTS.md"]
    for f in files:
        dest = run / "source" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, dest)
    write(run / "inputs.json", sources)
    (run / "git_dirty.diff").write_bytes(subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary"], cwd=ROOT))
    (run / "git_status.txt").write_bytes(subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=ROOT))
    metadata = dict(
        status="registered", registered_UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
        source_hashes={f: sha(ROOT / f) for f in files},
        parent_hashes={str(r / f): sha(r / f) for r in (p, q) for f in ("metadata.json", "audit.json", "tasks.json")},
        artifacts={"inputs.json": sha(run / "inputs.json"), "git_dirty.diff": sha(run / "git_dirty.diff"),
                   "git_status.txt": sha(run / "git_status.txt")},
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        inherited_data_provenance=read(p / "metadata.json")["source_provenance"],
        environment=dict(python=sys.version, numpy=np.__version__, executable=sys.executable,
                         CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),
                         OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
                         OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS"),
                         MKL_NUM_THREADS=os.environ.get("MKL_NUM_THREADS")),
        smoke=smoke(), prepare_command=[sys.executable, *sys.argv],
        CPU_prepare_seconds=time.monotonic() - started, GPU_seconds=0,
        no_query_label_use=True, new_method_claim=False)
    write(run / "metadata.json", metadata)
    write(run / "registered_metadata.json", metadata)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)), status="registered", tasks=64, smoke=metadata["smoke"])), flush=True)


def softmax(x):
    a = np.exp(x - x.max(-1, keepdims=True))
    return a / a.sum(-1, keepdims=True)


def measures(pred, teacher, target):
    out = {}
    own = (np.arange(25) % 5, np.arange(25))
    for coord, estimate, ref in (
        ("logodds", pred, teacher),
        ("common", softmax(pred) - .2, softmax(teacher) - .2)
    ):
        den = max(float(np.mean(ref[own] ** 2)), 1e-4)
        errors = ((estimate[None] - ref) ** 2).mean((2, 3)) / den
        out["support_" + coord + "_MSE"] = float(errors[own].mean())
        out["query_" + coord + "_MSE"] = float(errors[:, 25:].mean())
    return out


def analyze(run):
    started = time.monotonic()
    m = read(run / "metadata.json")
    assert m["status"] == "registered" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    cfg = m["config"]
    signal.setitimer(signal.ITIMER_REAL, cfg["budget"]["analysis_seconds"])
    for f, h in m["source_hashes"].items():
        assert sha(ROOT / f) == sha(run / "source" / f) == h
    for f, h in m["parent_hashes"].items():
        assert sha(f) == h
    for f, h in m["artifacts"].items():
        assert sha(run / f) == h
    (run / "predictions").mkdir()
    episodes, outputs = [], []
    max_dual = 0.
    for item in read(run / "inputs.json"):
        tid = item["task_id"]
        for value in item.values():
            if isinstance(value, dict):
                assert sha(value["path"]) == value["sha256"]
        with np.load(item["teacher"]["path"], allow_pickle=False) as a:
            tz0, tzv = a["original"].astype(float), a["changed"].astype(float)
        assert tz0.shape == (5, 100, 5) and tzv.shape == (5, 100, 2, 5)
        tr = center(tzv - tz0[:, :, None])
        assert np.isfinite(tr).all()
        target = tr[np.arange(25) % 5, np.arange(25)]
        native = load_scores(item["native"]["path"])
        rn, x = response(native), inputs(native)
        real, fit, err = regression(x, rn, target, cfg["predictor"]["ridge_lambda"], cfg["predictor"]["input_scale_floor"])
        max_dual = max(max_dual, err)
        predictions = dict(
            zero=np.zeros_like(rn), teacher_support_view_mean=np.broadcast_to(target.mean(0), rn.shape).copy(),
            native=rn, native_constant_residual=rn + (target-rn[:25]).mean(0),
            archived_response=response(load_scores(item["archived_response"]["path"])), real_ridge=real)
        if "pure_common" in item:
            predictions["pure_common"] = response(load_scores(item["pure_common"]["path"]))
        rng = np.random.default_rng(cfg["predictor"]["seed"] + int(hashlib.sha256(tid.encode()).hexdigest()[:8], 16))
        reassigned, permutations, fits = [], [], []
        for _ in range(16):
            perm = np.concatenate([5*c + (np.arange(5) + rng.integers(1, 5)) % 5 for c in range(5)])
            assert np.all(perm != np.arange(25)) and np.array_equal(perm // 5, np.arange(25) // 5)
            yt = target[perm]
            np.testing.assert_allclose(yt.reshape(5,5,2,5).mean(1), target.reshape(5,5,2,5).mean(1), atol=1e-12, rtol=0)
            sh, sf, err = regression(x, rn, yt, cfg["predictor"]["ridge_lambda"], cfg["predictor"]["input_scale_floor"])
            max_dual = max(max_dual, err)
            reassigned.append(sh); permutations.append(perm); fits.append(sf)
        metrics = {k: measures(v, tr, target) for k, v in predictions.items()}
        shuffled_metrics = [measures(v, tr, target) for v in reassigned]
        # The control is expected risk of separate functions, never prediction averaging.
        metrics["within_class_reassignment_expected_risk"] = {
            k: float(np.mean([v[k] for v in shuffled_metrics])) for k in shuffled_metrics[0]}
        ep = dict(task_id=tid, dataset=item["dataset"], episode_id=item["episode_id"], metrics=metrics,
                  support_target_logodds_energy=float(np.mean(target ** 2)))
        episodes.append(ep)
        fp = run / "predictions" / (tid + ".npz")
        np.savez_compressed(fp, **predictions, shuffled=np.stack(reassigned), permutations=np.stack(permutations),
                            fit_W=fit["W"], fit_mu=fit["mu"], fit_scale=fit["scale"], fit_intercept=fit["intercept"],
                            shuffled_W=np.stack([z["W"] for z in fits]))
        outputs.append(dict(task_id=tid, path=str(fp.relative_to(run)), sha256=sha(fp)))

    def statistics(selected, seed, models, primary_enabled=True):
        ds = cfg["datasets"]
        n = len(selected) // 4
        draw = np.random.default_rng(seed).integers(n, size=(8000, 4, n))
        def matrix(c, metric):
            v = np.array([[e["metrics"][c][metric] for e in selected if e["dataset"] == d] for d in ds])
            assert v.shape == (4, n)
            return v
        def stats(v, primary=False):
            boot = np.stack([v[i, draw[:, i]].mean(1) for i in range(4)]).mean(0)
            tail = .0125 if primary else .025
            return dict(mean=float(v.mean()), interval_level=.975 if primary else .95,
                        interval=np.quantile(boot, [tail, 1-tail]).tolist(),
                        by_dataset={d:float(v[i].mean()) for i, d in enumerate(ds)})
        profile = {c: {k:stats(matrix(c,k)) for k in selected[0]["metrics"][c]} for c in models}
        comparisons = {}
        for c in models:
            if c == "real_ridge":
                continue
            comparisons[c] = stats(matrix(c,"query_logodds_MSE")-matrix("real_ridge","query_logodds_MSE"),
                                    primary_enabled and c in ("teacher_support_view_mean", "within_class_reassignment_expected_risk"))
        return dict(profiles=profile, control_minus_real_ridge_query_logodds=comparisons)
    models = [k for k in episodes[0]["metrics"] if k != "pure_common"]
    summary = dict(status="completed_audited", statistics64=statistics(episodes,cfg["statistics"]["seed"],models),
                   same16_secondary=statistics([e for e in episodes if "pure_common" in e["metrics"]],
                                               cfg["statistics"]["seed"]+1, models+["pure_common"], primary_enabled=False),
                   primary=cfg["evaluation"]["primary_contrasts"], episodes=episodes,
                   data_role=cfg["data_role"], query_label_use=False, GPU_seconds=0, new_method_claim=False,
                   teacher_probe_access_boundary=cfg["predictor"]["inference_scope"])
    audit = dict(status="passed", all_source_hashes_verified=True, formal_episode_fits=64,
                 refits_including_controls=64*17, dual_reconstructions=64*17,
                 max_primal_dual_prediction_error=max_dual, smoke=m["smoke"],
                 within_class_whole_pair_reassignments_checked=64*16,
                 scope="Independent dual versus primal finite-regression reconstruction; not independent semantic validation or proof about neural attainability.",
                 query_label_values_used=False, new_GPU_forwards=0)
    write(run / "summary.json", summary)
    write(run / "outputs.json", outputs)
    write(run / "audit.json", audit)
    elapsed = time.monotonic() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert peak < cfg["budget"]["host_memory_GiB"]*1024**3
    assert elapsed + m["CPU_prepare_seconds"] < cfg["budget"]["CPU_total_seconds"]
    m.update(status="completed_audited", CPU_analysis_and_audit_seconds=elapsed, peak_host_RSS_bytes=peak,
             analysis_command=[sys.executable,*sys.argv], summary_sha256=sha(run/"summary.json"),
             outputs_sha256=sha(run/"outputs.json"), audit_sha256=sha(run/"audit.json"))
    write(run / "metadata.json", m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=m["status"], CPU_seconds=elapsed+m["CPU_prepare_seconds"],
                         comparisons=summary["statistics64"]["control_minus_real_ridge_query_logodds"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    prepare() if args.prepare else analyze(args.run.resolve())

