"""Prepare or run the fixed FMA pilot. Training requires a separate approval receipt."""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import random
import shutil
import signal
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
REVIEW = ROOT / "experiments/runtime/FMA_review_20261031"
SOURCE = ROOT / "experiments/runs/20261019T142946_605948Z_dino_visual_replication"


def read(path):
    return json.loads(pathlib.Path(path).read_text())


def write(path, value):
    tmp = pathlib.Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def prepare():
    from PIL import Image
    started = time.monotonic()
    run = ROOT / "experiments/runs" / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_fma_task_sample")
    run.mkdir()
    config = read(ROOT / "experiments/configs/fma_task_sample_diagnostic_draft.json")
    tasks = []
    images = {}
    for task in read(SOURCE / "tasks.json"):
        if task["episode_id"] != 0:
            continue
        disk = task["disk"]
        index_path = ROOT / "datasets" / disk / "novel.json"
        index = read(index_path)
        a, q = task["assignments"]["support"], task["assignments"]["query"]
        excluded = {i for group in a + q for i in group}
        b = []
        rng = random.Random(301)
        for label in task["assignments"]["class_ids"]:
            pool = [i for i, c in enumerate(index["image_labels"]) if c == label and i not in excluded]
            b.append(rng.sample(pool, 5))
        groups = {"A": a, "B": b, "Q": q}
        flattened = [i for rows in groups.values() for row in rows for i in row]
        assert len(flattened) == len(set(flattened)) == 125
        keys, labels, roles = [], [], []
        for role, rows in groups.items():
            for local_label, row in enumerate(rows):
                assert len(row) == (15 if role == "Q" else 5)
                for image_id in row:
                    assert index["image_labels"][image_id] == task["assignments"]["class_ids"][local_label]
                    path = index["image_names"][image_id]
                    with Image.open(path) as im:
                        im.verify()
                    key = f"{disk}:{image_id}"
                    images[key] = {"path": path, "sha256": sha(path)}
                    keys.append(key)
                    labels.append(local_label)
                    roles.append(role)
        assert len({images[k]["sha256"] for k in keys}) == 125, "Exact duplicate content across roles"
        tasks.append({"dataset": task["dataset"], "disk": disk, "class_ids": task["assignments"]["class_ids"], "class_names": task["class_names"], "image_keys": keys, "labels": labels, "roles": roles, "index_sha256": sha(index_path), "exposure": "Development task: original episode0 class set and queries; B resampled. Not independent confirmation."})
    assert len(tasks) == 4
    write(run / "tasks.json", tasks)
    write(run / "images.json", images)
    write(run / "config.json", config)
    sources = [ROOT / "scripts/run_fma_task_sample_diagnostic.py", ROOT / "scripts/fma_diagnostic_losses.py", REVIEW / "vision_transformer.py", REVIEW / "MAE_decoder.py", REVIEW / "dino_utils.py"]
    (run / "source").mkdir()
    for path in sources:
        shutil.copy2(path, run / "source" / path.name)
    (run / "git.diff").write_bytes(subprocess.check_output(["git", "diff", "--no-ext-diff"], cwd=ROOT))
    (run / "git-status.txt").write_bytes(subprocess.check_output(["git", "status", "--short"], cwd=ROOT))
    (run / "pip-freeze.txt").write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))
    write(run / "registration.json", {"status": "prepared_not_authorized", "fits": 32, "proposed_cap_seconds": 9000, "process_memory_GiB": 5, "allocator_cap_GiB": 4.5, "GPU_count": 1, "CPU_threads": 2, "tasks_sha256": sha(run / "tasks.json"), "images_sha256": sha(run / "images.json"), "config_sha256": sha(run / "config.json"), "source_sha256": {p.name: sha(p) for p in (run / "source").iterdir()}, "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "prepare_seconds": time.monotonic() - started, "limits": "Image-level development pilot; no patient/lesion-disjoint or independent confirmation claim."})
    print(run)


def execute(run):
    approval = read(run / "resource_approval.json")
    registration = read(run / "registration.json")
    assert approval["approved"] is True and approval["max_seconds"] <= 18000
    assert approval["registration_sha256"] == sha(run / "registration.json")
    assert not (run / "execution.json").exists(), "No automatic resume/restart"
    assert sha(run / "tasks.json") == registration["tasks_sha256"]
    assert sha(run / "images.json") == registration["images_sha256"]
    assert sha(run / "config.json") == registration["config_sha256"]
    for name, digest in registration["source_sha256"].items():
        assert sha(run / "source" / name) == digest
    assert sha(__file__) == registration["source_sha256"][pathlib.Path(__file__).name]
    sys.path.insert(0, str(run / "source"))
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms
    from sklearn.linear_model import LogisticRegression
    from torch.utils.checkpoint import checkpoint
    import vision_transformer as vit
    import MAE_decoder
    from fma_diagnostic_losses import fma_losses
    started = time.monotonic()
    def expired(*_):
        raise TimeoutError("Approved cumulative run cap reached")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(approval["max_seconds"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(4.5 * 1024**3 / total)
    assert torch.cuda.mem_get_info()[0] > 6 * 1024**3
    execution = {"status": "running", "completed_fits": [], "GPU": torch.cuda.get_device_name(0), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": torch.__version__, "python": sys.version}
    write(run / "execution.json", execution)
    transform = transforms.Compose([transforms.Resize([257, 257]), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    images = read(run / "images.json")
    weight = ROOT / "experiments/weights/dino_deitsmall8_pretrain.pth"
    assert sha(weight) == "55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e"
    initial = torch.load(weight, map_location="cpu", weights_only=True)
    try:
        for task in read(run / "tasks.json"):
            pixels = []
            for key in task["image_keys"]:
                image = images[key]
                assert sha(image["path"]) == image["sha256"]
                with Image.open(image["path"]) as im:
                    pixels.append(transform(im.convert("RGB")))
            pixels = torch.stack(pixels)
            labels = np.asarray(task["labels"])
            roles = np.asarray(task["roles"])
            for support_role in ["A", "B"]:
                ids = np.flatnonzero(roles == support_role)
                for seed in [0, 1]:
                    for condition in ["independent_CE", "FMA"]:
                        name = f'{task["disk"]}_{support_role}_s{seed}_{condition}'
                        out = run / name
                        out.mkdir()
                        torch.manual_seed(seed)
                        f = vit.vit_small(patch_size=8, mask_ratio=0.5, num_classes=0)
                        f.load_state_dict(initial, strict=True)
                        # Initialization identical across support roles and conditions.
                        hf = torch.nn.Linear(384, 5)
                        t = vit.vit_small(patch_size=8, mask_ratio=0.5, num_classes=0)
                        ht = torch.nn.Linear(384, 5)
                        decoder = MAE_decoder.MAE_decoder(patch_size=8, decoder_embed_dim=384)
                        modules = [f, t, decoder, hf, ht]
                        initial_digest = hashlib.sha256()
                        for module in modules:
                            for key, value in module.state_dict().items():
                                initial_digest.update(key.encode())
                                initial_digest.update(value.numpy().tobytes())
                        write(out / "fit_settings.json", {"support_role": support_role, "seed": seed, "condition": condition, "initial_state_sha256": initial_digest.hexdigest(), "support_image_keys": [task["image_keys"][i] for i in ids], "optimizer": "SGD_lr0.001_momentum0_weight_decay0", "activation_checkpointing": True, "precision": "float32_no_TF32", "label_scope": "Only this support set enters loss and LR fit; opposite support/query are evaluation only."})
                        for model in modules:
                            model.cuda()
                        for backbone in [f, t]:
                            for block in backbone.blocks:
                                original = block.forward
                                def cp(x, _forward=original):
                                    return checkpoint(_forward, x, use_reentrant=False) if torch.is_grad_enabled() else _forward(x)
                                block.forward = cp
                        opt = torch.optim.SGD([p for m in modules for p in m.parameters()], lr=.001)
                        train_log = []
                        for epoch in range(101):
                            if epoch in [0, 25, 50, 100]:
                                chunks = {k: [] for k in ["f_cls", "t_cls", "f_logits", "t_logits", "f_graph", "t_graph", "mcr_image"]}
                                for m in modules:
                                    m.eval()
                                with torch.no_grad():
                                    for offset in range(0, 125, 4):
                                        torch.manual_seed(800000 + offset)
                                        x = pixels[offset:offset+4].cuda()
                                        fr, fm, mask, restore = f(x)
                                        tr, _, _, _ = t(x)
                                        rec = decoder(fm, restore)
                                        values = {"f_cls": fr[:, 0], "t_cls": tr[:, 0], "f_logits": hf(fr[:, 0]), "t_logits": ht(tr[:, 0]), "f_graph": torch.nn.functional.cosine_similarity(fr[:, :1], fr[:, 1:], dim=-1), "t_graph": torch.nn.functional.cosine_similarity(tr[:, :1], tr[:, 1:], dim=-1), "mcr_image": (((rec-tr[:, 1:]).square().mean(-1)*mask).sum(-1)/mask.sum(-1))}
                                        for key, value in values.items():
                                            chunks[key].append(value.cpu().numpy())
                                arrays = {k: np.concatenate(v) for k, v in chunks.items()}
                                for branch in ["f", "t"]:
                                    lr = LogisticRegression(max_iter=1000, C=1).fit(arrays[branch+"_cls"][ids], labels[ids])
                                    arrays[branch+"_lr_scores"] = lr.predict_proba(arrays[branch+"_cls"])
                                np.savez_compressed(out / f"epoch{epoch:03d}.npz", **arrays, labels=labels, roles=roles)
                            if epoch == 100:
                                break
                            for m in modules:
                                m.train()
                            order = np.random.default_rng(10000 + seed*1000 + epoch).permutation(ids)
                            epoch_loss = 0.
                            for off in range(0, 25, 4):
                                torch.manual_seed(1000000 + seed*100000 + epoch*100 + off)
                                batch = order[off:off+4]
                                x, y = pixels[batch].cuda(), torch.tensor(labels[batch], device="cuda")
                                opt.zero_grad(set_to_none=True)
                                fr, fm, mask, restore = f(x)
                                tr, tm, _, _ = t(x)
                                rec = decoder(fm, restore)
                                coefficient = float(condition == "FMA")
                                losses = fma_losses(fr, tr, rec, mask, hf(fr[:, 0]), ht(tr[:, 0]), y, coefficient, coefficient)
                                assert torch.isfinite(losses["total"])
                                losses["total"].backward()
                                opt.step()
                                epoch_loss += float(losses["total"].detach()) * len(batch) / 25
                                del fr, fm, tr, tm, rec, losses
                            train_log.append({"epoch": epoch+1, "loss": epoch_loss})
                            write(out / "training.json", train_log)
                        torch.save({"foundation": f.state_dict(), "expert": t.state_dict(), "foundation_head": hf.state_dict(), "expert_head": ht.state_dict(), "decoder": decoder.state_dict()}, out / "final.pt")
                        execution["completed_fits"].append(name)
                        execution["elapsed_seconds"] = time.monotonic()-started
                        write(run / "execution.json", execution)
                        del modules, opt, f, t, decoder, hf, ht
                        torch.cuda.empty_cache()
        execution["status"] = "completed"
    except Exception as exc:
        execution.update(status="stopped", error=repr(exc))
        raise
    finally:
        execution["elapsed_seconds"] = time.monotonic()-started
        write(run / "execution.json", execution)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--run", type=pathlib.Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        if args.run is None:
            parser.error("run requires --run")
        execute(args.run.resolve())
