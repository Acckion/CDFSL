"""Reproduce an operator-level check of a pinned public MDT implementation.

This does not run the official training program or evaluate dataset accuracy.
The detached target isolates the visual-parameter partial derivative.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "dcfeba5a849d061c87bc4feda6bf76a992927c24"
SOURCE_SHA = "5234d83efc7c6d4c910d30235ba50c5a85efd4cd20adb79d1e17822cbe9c823b"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gram(features):
    unit = F.normalize(features, dim=1)
    return unit @ unit.T


def main(source):
    start = time.monotonic()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only check"
    assert torch.get_num_threads() <= 2
    assert sha(source) == SOURCE_SHA
    text = source.read_text()
    for fragment in [
        "proto_cosine_similarity =  image_features @ sup_image_features.t()",
        "kl_loss = nn.KLDivLoss(log_target=True)",
        "delay_loss =kl_loss(proto_cosine_similarity, temp_supervised_class_relation_used)",
        "supervised_class_relation_used =  proto_cosine_similarity.detach()",
    ]:
        assert fragment in text
    features = torch.tensor([[1., 0.], [.2, .98], [-.7, .7]], dtype=torch.float64, requires_grad=True)
    target = gram(features).detach()
    current = gram(features)
    # Exactly the public call's standard PyTorch defaults: reduction='mean'.
    raw = torch.nn.KLDivLoss(log_target=True)(current, target)
    formula = (target.exp() * (target - current)).mean()
    grad = torch.autograd.grad(raw, features, retain_graph=True)[0]
    explicit_grad = torch.autograd.grad(formula, features, retain_graph=True)[0]
    torch.testing.assert_close(grad, explicit_grad, atol=1e-14, rtol=0)
    # A normalized distribution-matching reference, not a proposed correction.
    proper = F.kl_div(current.log_softmax(1), target.log_softmax(1),
                      log_target=True, reduction="batchmean")
    proper_grad = torch.autograd.grad(proper, features)[0]
    step = .01
    after = gram(features.detach() - step * grad)
    after_raw = F.kl_div(after, target, log_target=True, reduction="mean")
    after_proper = F.kl_div(after.log_softmax(1), target.log_softmax(1),
                           log_target=True, reduction="batchmean")
    # Independent NumPy central differences through cosine normalization.
    x = features.detach().numpy().copy()
    fixed = target.numpy()

    def value(z):
        unit = z / np.linalg.norm(z, axis=1, keepdims=True)
        return np.mean(np.exp(fixed) * (fixed - unit @ unit.T))

    finite = np.zeros_like(x)
    epsilon = 1e-5
    for index in np.ndindex(x.shape):
        positive = x.copy(); negative = x.copy()
        positive[index] += epsilon; negative[index] -= epsilon
        finite[index] = (value(positive) - value(negative)) / (2 * epsilon)
    error = float(np.max(np.abs(finite - grad.numpy())))
    assert abs(float(raw)) < 1e-14 and abs(float(proper)) < 1e-14
    assert float(grad.norm()) > .5 and float(proper_grad.norm()) < 1e-12
    assert float(after_raw) < 0 and float(after_proper) > 0 and error < 1e-8
    run = ROOT / "experiments/runs" / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_mdt_operator_contract")
    run.mkdir()
    result = dict(
        status="passed_operator_check_no_dataset_claim", repository="zhenyuZ-HUST/CVPR26-Mind-the-Discriminability-Trap",
        commit=COMMIT, source_path=str(source.resolve()), source_sha256=SOURCE_SHA,
        source_url=f"https://github.com/zhenyuZ-HUST/CVPR26-Mind-the-Discriminability-Trap/blob/{COMMIT}/lora_mind.py#L222-L240",
        script_sha256=sha(__file__), command=[sys.executable, *sys.argv],
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        python=sys.version, torch=torch.__version__, numpy=np.__version__, dtype="float64",
        input_features=x.tolist(), raw_target=fixed.tolist(), raw_matching_value=float(raw.detach()),
        raw_feature_gradient_norm=float(grad.norm()), proper_matching_value=float(proper.detach()),
        proper_feature_gradient_norm=float(proper_grad.norm()), step=step,
        raw_after_negative_gradient_step=float(after_raw), proper_after_same_step=float(after_proper),
        finite_difference_epsilon=epsilon, finite_difference_max_error=error,
        exact_raw_formula="mean(exp(T)*(T-A)); visual partial dL/dA=-exp(T)/numel",
        mechanism="With target fixed relative to visual parameters, the raw operator is weighted attraction plus a constant, not distribution matching. It keeps attracting even at A=T.",
        limits=["Detached target isolates visual partial derivative; trainable text targets introduce additional gradients.",
                "No complete official runtime, dataset accuracy, or benefit from normalization established.",
                "The imported joint CoOp+LoRA baseline does not use this MDT loss.",
                "An implementation-contract observation alone is not a novel method or major research result."],
        CPU_threads=torch.get_num_threads(), GPU_seconds=0, new_neural_fits=0,
        CPU_seconds=time.monotonic()-start, run=str(run.relative_to(ROOT)),
    )
    (run / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (run / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    # Preserve the earlier inline check and its distinct recorded runtime.
    curated = ROOT / "experiments/results/mdt_operator_contract_20261019.json"
    assert not curated.exists()
    curated.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["status", "run", "CPU_seconds", "raw_feature_gradient_norm", "proper_feature_gradient_norm", "finite_difference_max_error"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    main(parser.parse_args().source)
