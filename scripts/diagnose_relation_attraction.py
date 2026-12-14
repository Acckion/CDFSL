"""Support-only derivative diagnostic; no model fitting or query evaluation."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/relation_attraction_diagnostic.json"


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def gradient(x, weights):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    u = x / norms
    gu = -(weights + weights.T) @ u / len(u) ** 2
    return (gu - np.sum(gu * u, axis=1, keepdims=True) * u) / norms


def metrics(x):
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    n = len(x)
    a = x @ x.T
    w = np.exp(a)
    common = np.full_like(w, w.mean())
    raw_grad = gradient(x, w)
    common_grad = gradient(x, common)
    residual_grad = gradient(x, w - common)
    error = float(np.max(abs(raw_grad - common_grad - residual_grad)))
    assert error < 1e-10
    raw_norm, common_norm = np.linalg.norm(raw_grad), np.linalg.norm(common_grad)
    assert min(raw_norm, common_norm) > 1e-12
    cosine = float(np.sum(raw_grad * common_grad) / (raw_norm * common_norm))
    equal_norm_common_grad = common_grad * raw_norm / common_norm
    labels = np.repeat(np.arange(5), 5)
    within = (labels[:, None] == labels[None, :]) & ~np.eye(n, dtype=bool)
    between = labels[:, None] != labels[None, :]
    margin_mask = within / within.sum() - between / between.sum()
    off = ~np.eye(n, dtype=bool)

    def change(g):
        # x is unit and g is tangent to each unit sphere; derivative of cosine.
        da = -g @ x.T - x @ g.T
        return dict(mean_cosine_derivative=float(da[off].mean()),
                    support_margin_derivative=float(np.sum(margin_mask * da)))

    # Independent autograd implementation of the literal operator.
    z = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    unit = F.normalize(z, dim=1)
    current = unit @ unit.T
    target = current.detach()
    loss = (target.exp() * (target - current)).mean()
    auto = torch.autograd.grad(loss, z)[0].numpy()
    autograd_error = float(np.max(abs(auto - raw_grad)))
    assert autograd_error < 1e-10
    # Independent finite difference of the support margin along the raw direction.
    eps = 1e-4
    positive = x - eps * raw_grad
    negative = x + eps * raw_grad
    positive /= np.linalg.norm(positive, axis=1, keepdims=True)
    negative /= np.linalg.norm(negative, axis=1, keepdims=True)
    fd = float(np.sum(margin_mask * (positive @ positive.T - negative @ negative.T)) / (2 * eps))
    derivative_error = abs(fd - change(raw_grad)["support_margin_derivative"])
    assert derivative_error < 1e-10
    return dict(raw_common_gradient_cosine=cosine,
                residual_to_raw_gradient_norm=float(np.linalg.norm(residual_grad) / raw_norm),
                raw_gradient_norm=float(raw_norm), common_gradient_norm=float(common_norm),
                raw=change(raw_grad), equal_norm_common=change(equal_norm_common_grad),
                decomposition_max_error=error, independent_autograd_max_error=autograd_error,
                independent_margin_finite_difference_error=derivative_error)


def main():
    started = time.monotonic()
    config = read(CONFIG)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert torch.get_num_threads() <= 2
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("90-second CPU cap")))
    signal.setitimer(signal.ITIMER_REAL, 90)
    run = ROOT / "experiments/runs" / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_relation_attraction")
    run.mkdir()
    (run / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    (run / CONFIG.name).write_bytes(CONFIG.read_bytes())
    tasks_path = ROOT / config["tasks"]
    tasks = read(tasks_path)
    assert [(t["dataset"], t["episode_id"]) for t in tasks] == [(d, eid) for d in config["datasets"] for eid in config["episode_ids"]]
    metadata = dict(status="registered", config=config, config_sha256=sha(CONFIG), script_sha256=sha(__file__),
                    tasks_sha256=sha(tasks_path), git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    command=[sys.executable, *sys.argv], python=sys.version, torch=torch.__version__, numpy=np.__version__,
                    GPU_seconds=0, new_neural_fits=0, query_observations_used=False)
    write(run / "metadata.json", metadata)
    try:
        # Deterministic artificial smoke before inspecting any actual support.
        rng = np.random.default_rng(2110)
        smoke = metrics(rng.normal(size=(25, 32)))
        assert all(np.isfinite(smoke[k]) for k in ["raw_common_gradient_cosine", "residual_to_raw_gradient_norm"])
        write(run / "smoke.json", smoke)
        per = []
        for task in tasks:
            cache = task["cached"]
            assert sha(cache["output"]) == cache["output_sha256"]
            with np.load(cache["output"]) as z:
                x = np.asarray(z["frozen_F"][:25], np.float64).copy()
            assert x.shape == (25, 512) and np.isfinite(x).all()
            result = metrics(x)
            per.append(dict(task_id=task["task_id"], dataset=task["dataset"], episode_id=task["episode_id"],
                            source_cache_sha256=cache["output_sha256"], **result))
        domains = {}
        for d in config["datasets"]:
            group = [r for r in per if r["dataset"] == d]
            domains[d] = dict(episodes=len(group), median_raw_common_gradient_cosine=float(np.median([r["raw_common_gradient_cosine"] for r in group])),
                              median_residual_to_raw_gradient_norm=float(np.median([r["residual_to_raw_gradient_norm"] for r in group])),
                              median_raw_support_margin_derivative=float(np.median([r["raw"]["support_margin_derivative"] for r in group])),
                              median_equal_norm_common_support_margin_derivative=float(np.median([r["equal_norm_common"]["support_margin_derivative"] for r in group])),
                              fraction_raw_mean_cosine_increasing=float(np.mean([r["raw"]["mean_cosine_derivative"] > 0 for r in group])))
        gates = dict(common_dominance=sum(r["median_raw_common_gradient_cosine"] >= .95 for r in domains.values()) >= 3,
                     support_margin_contraction=sum(r["median_raw_support_margin_derivative"] < 0 for r in domains.values()) >= 3,
                     independent_derivatives=all(max(r[k] for k in ["decomposition_max_error", "independent_autograd_max_error", "independent_margin_finite_difference_error"]) < 1e-10 for r in per))
        elapsed = time.monotonic() - started
        assert elapsed < 90
        result = dict(status="completed_independently_checked_no_accuracy_claim", run=str(run.relative_to(ROOT)), config=config,
                      by_dataset=domains, gates=gates, continue_to_training_design=all(gates.values()),
                      per_episode=per, CPU_seconds=elapsed, GPU_seconds=0, new_neural_fits=0,
                      interpretation="At-match frozen visual-target partial derivatives only; not MDT training or an explanation of joint baseline errors.",
                      metadata_sha256=None)
        metadata.update(status="completed_independently_checked", CPU_seconds=elapsed)
        write(run / "metadata.json", metadata)
        result["metadata_sha256"] = sha(run / "metadata.json")
        write(run / "result.json", result)
        curated = ROOT / "experiments/results/relation_attraction_diagnostic_20261019.json"
        assert not curated.exists()
        write(curated, result)
        print(json.dumps({k: result[k] for k in ["status", "run", "by_dataset", "gates", "continue_to_training_design", "CPU_seconds"]}), flush=True)
    except BaseException as error:
        metadata.update(status="failed", failure=dict(type=type(error).__name__, message=str(error)), CPU_seconds=time.monotonic()-started)
        write(run / "metadata.json", metadata)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
