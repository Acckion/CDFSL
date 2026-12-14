"""Single frozen official observer; fixed PACO episodes and shared classifier inputs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/paco_official_observer_pilot.json"
POINTER = ROOT / "experiments/runs/paco_official_active.json"
METHODS = ("prototype", "ridge", "support_selected_ridge", "ridge_support_loo")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd(args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def snapshot(run, stage):
    path = run / (stage + "_code")
    path.mkdir()
    for name in ("run_paco_official_observer.py", "run_paco_switch_pilot.py", "download_paco_official_weights.py",
                 "audit_paco_official_observer.py", "paco_runtime_compat.py"):
        shutil.copyfile(ROOT / "scripts" / name, path / name)
    return {p.name: sha(p) for p in path.iterdir()}


def get_inputs(cfg):
    previous = read(ROOT / cfg["previous_config"])
    assert sha(ROOT / previous["objects"]) == previous["objects_sha256"]
    assert sha(ROOT / previous["episodes"]) == previous["episodes_sha256"]
    objects = read(ROOT / previous["objects"])
    episodes = read(ROOT / previous["episodes"])
    images = read(ROOT / previous["panel_directory"] / "image_index.json")
    assert images["status"] == "passed" and not images["failures"]
    return previous, objects, episodes, {r["key"]: r for r in images["records"]}


def prepare(run, cfg):
    from PIL import Image
    import csv
    old, objects, episodes, images = get_inputs(cfg)
    assert len(episodes) == 80
    test = {k: o for k, o in objects.items() if o["split"] == "test"}
    valid = {k: o for k, o in objects.items() if o["split"] == "val"}
    assert len(test) == 128 and len(valid) == 40
    sk = {k for e in episodes for k in e["support_keys"]}
    qk = {k for e in episodes for k in e["query_keys"]}
    assert len(sk) == 36 and len(qk) == 92 and not sk & qk
    assert sk | qk == set(test)
    pixel_hashes = []
    for k in sorted(set(test) | set(valid)):
        r = images[k]
        assert sha(ROOT / r["path"]) == r["sha256"]
        with Image.open(ROOT / r["path"]) as im:
            rgb = im.convert("RGB")
            assert rgb.size == (objects[k]["image_width"], objects[k]["image_height"])
            h = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            assert h == r["pixel_sha256"]
            pixel_hashes.append(h)
    assert len(set(pixel_hashes)) == len(pixel_hashes)
    conflicts = {}
    official_splits = {}
    annotation = ROOT / "datasets/raw/PACO-LVIS/paco_lvis_v1.zip"
    assert sha(annotation) == read(ROOT / "experiments/configs/paco_criterion_switch_pilot.json")["annotation_sha256"]
    with zipfile.ZipFile(annotation) as archive:
        for s in ("train", "val", "test"):
            data = json.loads(archive.read("paco_lvis_v1_" + s + ".json"))
            official_splits[s] = {x["id"] for x in data["images"]}
            if s != "test":
                continue
            cats = {x["id"]: x["name"] for x in data["categories"]}
            attrs = {x["id"]: x["name"] for x in data["attributes"]}
            selected = {o["annotation_id"]: k for k, o in test.items()}
            part_annotations = {}
            for a in data["annotations"]:
                if a.get("obj_ann_id") in selected:
                    part_annotations.setdefault(a["obj_ann_id"], []).append(a)
            for k, obj in test.items():
                parts = part_annotations.get(obj["annotation_id"], [])
                text_parts = [a for a in parts if 40 in a.get("attribute_ids", [])]
                opposite = [a for a in parts if (57 if obj["states"]["transparency"] == 55 else 55) in a.get("attribute_ids", [])]
                plain_with_text = obj["states"]["pattern_marking"] == 30 and bool(text_parts)
                conflicts[k] = {
                    "object_plain_part_text": plain_with_text,
                    "object_part_transparency_different": bool(opposite),
                    "any_observed_scope_difference": bool(plain_with_text or opposite),
                    "linked_parts": [{"part_id": a["id"], "part_category": cats[a["category_id"]],
                                      "attributes": [attrs[i] for i in a.get("attribute_ids", [])]} for a in parts],
                    "human_scope_status": "not_reviewed",
                    "flag_absence_does_not_mean_semantically_clear": True}
    assert not official_splits["train"] & official_splits["test"]
    assert not official_splits["val"] & official_splits["test"]
    assert {o["image_id"] for o in test.values()} <= official_splits["test"]
    audit = {"status": "passed", "images_sha_and_pixels_verified": len(pixel_hashes),
             "official_train_test_image_intersection": 0, "test_support_images": len(sk), "test_query_images": len(qk),
             "known_scope_flag_counts": {f: sum(v[f] for v in conflicts.values()) for f in
                ("object_plain_part_text", "object_part_transparency_different", "any_observed_scope_difference")},
             "independent_human_review": "pending", "label_error_rate_estimated": False,
             "objects_sha256": old["objects_sha256"], "episodes_sha256": old["episodes_sha256"],
             "annotation_sha256": sha(annotation),
             "checkpoint_training_source": "PACO official MODEL_ZOO.md LVIS-only train override, not independently reconstructed training",
             "test_ids": sorted(o["image_id"] for o in test.values())}
    write(run / "pre_inference_semantic_flags.json", conflicts)
    write(run / "data_and_training_scope_audit.json", audit)
    smoke = []
    for cell in ((0,0),(0,1),(1,0),(1,1)):
        smoke.append(min(k for k, o in valid.items() if tuple(o["attribute_targets"]) == cell))
    write(run / "smoke_keys.json", smoke)
    # Blank blinded review sheets. No human labels are fabricated by this runner.
    rows = []
    for k in sorted(test, key=lambda k: hashlib.sha256(("blind-review-0:"+k).encode()).hexdigest()):
        rows.append({"review_id": hashlib.sha256(k.encode()).hexdigest()[:12],
                     "image_path": str(ROOT / images[k]["path"]), "bbox_xywh": json.dumps(test[k]["bbox"]),
                     "role_description": "", "plain_text_judgment": "", "opaque_transparent_judgment": "",
                     "scope_ambiguity": "", "visibility_sufficient": "", "evidence_notes": ""})
    for reviewer in (1,2):
        with (run / f"human_review_{reviewer}_blank.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write(run / "human_review_private_key.json", {hashlib.sha256(k.encode()).hexdigest()[:12]: k for k in test})
    write(run / "human_review_status.json", {"status": "pending", "completed_independent_reviews": 0,
          "all_128_test_images_included": True, "scope_categories": ["clear_tag_agreement", "scope_ambiguous", "not_observable", "suspected_label_conflict"],
          "instruction": "Review object/part scope and evidence without model predictions or original tags; only then compare original tags. No clear-subset claims until independent reviews completed."})
    return audit


def load_observer(cfg, output):
    import torch
    from paco_runtime_compat import apply
    apply()
    # Keep the declared FP32 arithmetic across devices: cuDNN otherwise permits
    # TF32 for float32 convolutions even when matmul TF32 is disabled.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    from detectron2.config import LazyConfig, instantiate
    sys.path.insert(0, str(ROOT / cfg["paco_source"]))
    torch.set_num_threads(cfg.get("execution_cpu_threads",cfg["budget"]["cpu_threads"]))
    torch.set_num_interop_threads(1)
    torch.manual_seed(cfg["seed"])
    conf = LazyConfig.load(str(ROOT / cfg["paco_source"] / cfg["official_config"]))
    assert conf.model.input_format == "RGB"
    assert conf.dataloader.test.mapper.augmentations[0].short_edge_length == 1024
    assert conf.dataloader.test.mapper.augmentations[0].max_size == 1024
    assert conf.model.backbone.net.depth == 24 and conf.model.backbone.net.embed_dim == 1024
    model = torch.nn.Module()
    model.backbone = instantiate(conf.model.backbone)
    model.attr_pooler = instantiate(conf.model.roi_heads.attr_pooler)
    model.attr_head = instantiate(conf.model.roi_heads.attr_head)
    model.attr_predictor = instantiate(conf.model.roi_heads.attr_predictor)
    model.attr_in_features = list(conf.model.roi_heads.attr_in_features)
    model.attributes_on = True
    model.register_buffer("pixel_mean", torch.tensor(conf.model.pixel_mean).view(-1,1,1))
    model.register_buffer("pixel_std", torch.tensor(conf.model.pixel_std).view(-1,1,1))
    weight = ROOT / cfg["checkpoint"]
    provenance = read(weight.with_suffix(".provenance.json"))
    assert weight.stat().st_size == cfg["checkpoint_bytes"]
    assert sha(weight) == provenance["sha256"]
    # Trusted, explicitly selected publisher checkpoint; optimizer state is ignored.
    checkpoint = torch.load(weight, map_location="cpu", weights_only=False, mmap=True)
    state = checkpoint["model"]
    loaded = {}
    for target, prefix in (("backbone", "backbone."), ("attr_head", "roi_heads.attr_head."),
                            ("attr_predictor", "roi_heads.attr_predictor.")):
        module = getattr(model, target)
        subset = {k[len(prefix):]: v for k,v in state.items() if k.startswith(prefix)}
        assert subset
        module.load_state_dict(subset, strict=True)
        for name, value in module.state_dict().items():
            assert torch.equal(value, subset[name])
        loaded[target] = {"tensors": len(subset), "parameters": sum(v.numel() for v in subset.values())}
    assert not model.attr_pooler.state_dict()
    assert [i for group in model.attr_predictor.mapped_ids_list for i in group] == list(range(59))
    model.eval().requires_grad_(False)
    device=cfg.get("execution_device",cfg["budget"]["device"])
    if device=="cuda" and cfg.get("execution_gpu_memory_fraction"):
        torch.cuda.set_per_process_memory_fraction(cfg["execution_gpu_memory_fraction"],0)
    model.to(device)
    from omegaconf import OmegaConf
    (output / "official_resolved_config.yaml").write_text(OmegaConf.to_yaml(conf))
    record = {"checkpoint_sha256": provenance["sha256"], "strictly_loaded_submodules": loaded,
              "checkpoint_iteration": checkpoint.get("iteration"),
              "attribute_ids": [list(group) for group in model.attr_predictor.mapped_ids_list],
              "torch": torch.__version__, "device": device, "trainable_parameters": 0,
              "cuda_build": torch.version.cuda, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "cpu_threads":torch.get_num_threads(),
              "cuda_matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32,
              "cudnn_allow_tf32":torch.backends.cudnn.allow_tf32,
              "gpu_name": torch.cuda.get_device_name(0) if device=="cuda" else None,
              "category_or_task_labels_used_by_observer": False,
              "pixel_mean": list(conf.model.pixel_mean), "pixel_std": list(conf.model.pixel_std),
              "official_forward_branch": "PACOROIHeads._forward_attributes; no detection/mask branch"}
    write(output / "model_load.json", record)
    del checkpoint, state
    return model


def image_input(key, objects, images, model):
    import torch
    from PIL import Image
    from detectron2.data.transforms import ResizeShortestEdge
    from detectron2.structures import Boxes, ImageList, Instances
    row, rec = objects[key], images[key]
    assert sha(ROOT / rec["path"]) == rec["sha256"]
    with Image.open(ROOT / rec["path"]) as im:
        rgb = np.array(im.convert("RGB"))
    transform = ResizeShortestEdge(1024,1024).get_transform(rgb)
    rgb = transform.apply_image(rgb)
    x,y,w,h = row["bbox"]
    xyxy = np.array([[x,y,x+w,y+h]], dtype=np.float32)
    xyxy = transform.apply_box(xyxy)
    instance = Instances(rgb.shape[:2])
    instance.pred_boxes = Boxes(torch.from_numpy(xyxy))
    instance.pred_boxes.clip(rgb.shape[:2])
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float().to(model.pixel_mean.device)
    instance=instance.to(model.pixel_mean.device)
    tensor = (tensor - model.pixel_mean) / model.pixel_std
    image = ImageList.from_tensors([tensor], model.backbone.size_divisibility,
                                  padding_constraints=model.backbone.padding_constraints)
    assert image.tensor.shape == (1,3,1024,1024)
    return image, [instance]


def forward(model, image, instances):
    from paco.models.roi_heads.roi_heads import PACOROIHeads
    features = model.backbone(image.tensor)
    result = PACOROIHeads._forward_attributes(model, features, instances)
    return result[0].attribute_probs, features


def extract(run, cfg, stage, output, start):
    import torch
    _, objects, _, images = get_inputs(cfg)
    keys = read(run / "smoke_keys.json") if stage == "smoke" else sorted(k for k,o in objects.items() if o["split"] in ("val","test"))
    model = load_observer(cfg, output)
    all_probs, all_logits, all_regions, timings = [], [], [], []
    repeat_error, branch_parity = 0., 0.
    for n,k in enumerate(keys):
        assert time.monotonic()-start < cfg.get("execution_forward_wall_seconds",cfg["budget"]["max_forward_wall_seconds"])
        image, instances = image_input(k, objects, images, model)
        begin = time.monotonic()
        with torch.inference_mode():
            probs, features = forward(model, image, instances)
            region = model.attr_head(model.attr_pooler([features[f] for f in model.attr_in_features], [instances[0].pred_boxes]))
            logits = torch.cat(model.attr_predictor.layers(region), dim=1)
            if stage == "smoke":
                manual = torch.cat([z.softmax(1) for z in model.attr_predictor.layers(region)], dim=1)
                branch_parity = max(branch_parity, float((manual-probs).abs().max()))
                del manual
        assert probs.shape == (1,59) and torch.isfinite(probs).all()
        assert torch.isfinite(logits).all()
        for group in model.attr_predictor.mapped_ids_list:
            assert abs(float(probs[0,group].sum())-1) < 1e-5
        all_probs.append(probs[0].cpu().numpy().copy())
        all_logits.append(logits[0].cpu().numpy().copy())
        all_regions.append(region[0].cpu().numpy().copy())
        if stage=="features":
            # Persist every observed image before continuing; an interrupted
            # process must not leave only an optimistic progress counter.
            cache_dir=output / "image_attributes"
            cache_dir.mkdir(exist_ok=True)
            final=cache_dir / (f"{n:04d}_"+k.replace(":","_")+".npz")
            temp=final.with_suffix(".npz.tmp")
            assert not final.exists() and not temp.exists()
            with temp.open("xb") as f:
                np.savez_compressed(f,key=np.array(k),image_sha256=np.array(images[k]["sha256"]),
                                    full_probabilities=all_probs[-1],full_logits=all_logits[-1],region_features=all_regions[-1])
            temp.replace(final)
        # Do not retain FPN outputs from one full image while allocating the
        # next global-attention matrix. This changes lifetimes, not arithmetic.
        del features,region,logits
        if model.pixel_mean.is_cuda:
            torch.cuda.empty_cache()
        if stage=="smoke":
            with torch.inference_mode():
                repeated,repeat_features=forward(model,image,instances)
                repeat_error=max(repeat_error,float((repeated-probs).abs().max()))
            del repeated,repeat_features
            if model.pixel_mean.is_cuda:
                torch.cuda.empty_cache()
        timings.append(time.monotonic()-begin)
        if stage == "features" and (n+1)%5 == 0:
            write(output / "progress.json", {"completed": n+1, "total": len(keys), "elapsed_seconds": time.monotonic()-start})
    assert branch_parity < 1e-6 and repeat_error < 1e-6
    probabilities = np.array(all_probs)
    logits = np.array(all_logits, dtype=np.float64)
    pair_p = np.stack([1/(1+np.exp(np.clip(logits[:,a]-logits[:,b],-700,700))) for a,b in cfg["observer"]["groups"]], axis=1)
    mass = np.stack([probabilities[:,a]+probabilities[:,b] for a,b in cfg["observer"]["groups"]], axis=1)
    np.savez_compressed(output / "attributes.npz", keys=np.array(keys), full_probabilities=probabilities,
                        full_logits=logits, region_features=np.array(all_regions), probabilities=pair_p, pair_mass=mass,
                        attribute_weight=np.concatenate([z.weight.detach().cpu().numpy() for z in model.attr_predictor.attr_scores]),
                        attribute_bias=np.concatenate([z.bias.detach().cpu().numpy() for z in model.attr_predictor.attr_scores]))
    return {"images": len(keys), "deterministic_repeat_max_error": repeat_error if stage=="smoke" else None,
            "official_branch_manual_head_parity": branch_parity if stage=="smoke" else None,
            "median_forward_seconds": float(np.median(timings)),
            "gpu_seconds": time.monotonic()-start if model.pixel_mean.is_cuda else 0,
            "gpu_time_definition": "stage wall time including model loading and image IO; upper bound on active inference time",
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if model.pixel_mean.is_cuda else 0,
            "attributes_sha256": sha(output / "attributes.npz"), "checkpoint_sha256": read(output / "model_load.json")["checkpoint_sha256"]}


def classify(x,q,y,method,cfg,old):
    import run_paco_switch_pilot as base
    if method != "ridge_support_loo":
        return base.classify(x,q,y,method,old)
    lambdas = cfg["classifier"]["ordinary_ridge_loo_lambdas"]
    losses = []
    for lam in lambdas:
        values = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            values.append(base.ridge(x[keep],x[i:i+1],y[keep],lam)[0])
        losses.append(float(np.mean((np.array(values)-y)**2)))
    index = next(i for i,e in enumerate(losses) if e <= min(losses)+1e-12)
    return base.ridge(x,q,y,lambdas[index]), {"selected_lambda": lambdas[index], "support_loo_losses": losses}


def infer(vectors,episodes,cfg,old):
    predictions = []
    for e in episodes:
        x,q = (np.array([vectors[k] for k in e[role+"_keys"]]) for role in ("support","query"))
        record = {"episode_id": e["episode_id"], "query_keys": e["query_keys"], "conditions": {}}
        for condition in ("true_support","shuffled_support","swapped_support"):
            rows = []
            for j in range(2):
                y = np.array(e["shuffled_support_labels" if condition=="shuffled_support" else "support_labels"][j],dtype=float)
                if condition == "swapped_support":
                    y = 1-y
                methods = {}
                for method in METHODS:
                    score,detail = classify(x,q,y,method,cfg,old)
                    assert np.isfinite(score).all()
                    methods[method] = {"scores": score.tolist(), "predictions": (score>.5).astype(int).tolist(), "rule": detail}
                rows.append(methods)
            record["conditions"][condition] = rows
        predictions.append(record)
    return predictions


def paired_delta(pred,episodes,objects,comparator,tuple_clusters=False):
    import run_paco_switch_pilot as base
    qkeys = sorted({k for e in episodes for k in e["query_keys"]})
    if tuple_clusters:
        # Manifest builder uses globally fixed category-balanced four-image tuples.
        group = {}
        for e in episodes:
            for i in range(0,len(e["query_keys"]),4):
                block = e["query_keys"][i:i+4]
                name = tuple(sorted(block))
                for k in block:
                    assert k not in group or group[k] == name
                    group[k] = name
        groups = sorted(set(group.values()))
        qi = {k:groups.index(group[k]) for k in qkeys}
    else:
        groups=qkeys
        qi={k:i for i,k in enumerate(qkeys)}
    counts=np.zeros((len(episodes),len(groups)))
    delta=np.zeros_like(counts)
    for i,(p,e) in enumerate(zip(pred,episodes)):
        truth=np.array([objects[k]["attribute_targets"] for k in e["query_keys"]]).T ^ np.array(e["label_coding_xor"])[:,None]
        a=np.array([p["conditions"]["true_support"][j]["support_selected_ridge"]["predictions"] for j in range(2)])
        b=np.array([p["conditions"]["true_support"][j][comparator]["predictions"] for j in range(2)])
        differences=(a==truth).sum(0)-(b==truth).sum(0)
        for k,d in zip(e["query_keys"],differences):
            counts[i,qi[k]]+=2
            delta[i,qi[k]]+=100*d
    rng=np.random.default_rng(0)
    ew=rng.multinomial(len(episodes),np.full(len(episodes),1/len(episodes)),size=2000)
    iw=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
    result=base.bootstrap(delta,counts,ew,iw)
    result["query_clusters"]=len(groups)
    return result


def evaluate(run,cfg,output):
    import run_paco_switch_pilot as base
    old,objects,episodes,_=get_inputs(cfg)
    assert read(run / "features/metadata.json")["status"]=="completed"
    full=np.load(run / "features/attributes.npz")
    legacy=np.load(ROOT / cfg["previous_run"] / "observer_probabilities.npz")
    base.METHODS=METHODS
    result={}
    for name,cache in (("old_clip",legacy),("official_paco",full)):
        vectors=dict(zip(cache["keys"].tolist(),base.input_vectors(cache["probabilities"])))
        predictions=infer(vectors,episodes,cfg,old)
        # Serialize predictions before any query-label scoring.
        write(output / (name+"_predictions_before_scoring.json"),predictions)
        summary,per_episode=base.summarize(predictions,objects,episodes)
        write(output / (name+"_per_episode.json"),per_episode)
        summary["selector_vs_tuned_ridge_pp"]=paired_delta(predictions,episodes,objects,"ridge_support_loo")
        summary["tuple_cluster_delta_vs_fixed_ridge_pp"]=paired_delta(predictions,episodes,objects,"ridge",True)
        summary["tuple_cluster_delta_vs_tuned_ridge_pp"]=paired_delta(predictions,episodes,objects,"ridge_support_loo",True)
        attr={}
        pm=dict(zip(cache["keys"].tolist(),cache["probabilities"]))
        for split in ("val","test"):
            keys=[k for k,o in objects.items() if o["split"]==split]
            p=np.array([pm[k] for k in keys])
            y=np.array([objects[k]["attribute_targets"] for k in keys])
            attr[split]={"objects":len(keys),"label_agreement_percent":(100*((p>.5)==y).mean(0)).tolist(),
                         "brier":((p-y)**2).mean(0).tolist(),"not_physical_measurement_error_rate":True}
        summary["attribute_label_metrics"]=attr
        result[name]=summary
    mass=full["pair_mass"]
    result["official_pair_mass"]={"all_168_validation_and_test_images":{
        "min":mass.min(0).tolist(),"median":np.median(mass,axis=0).tolist(),
        "fraction_below_0_5":(mass<.5).mean(0).tolist()},"no_images_excluded":True}
    test_keys=sorted(k for k,o in objects.items() if o["split"]=="test")
    old_pm=dict(zip(legacy["keys"].tolist(),legacy["probabilities"]))
    new_pm=dict(zip(full["keys"].tolist(),full["probabilities"]))
    y=np.array([objects[k]["attribute_targets"] for k in test_keys])
    old_hit=(np.array([old_pm[k] for k in test_keys])>.5)==y
    new_hit=(np.array([new_pm[k] for k in test_keys])>.5)==y
    tuples=read(ROOT / old["panel_directory"] / "split_tuples.json")["test"]
    ti={k:i for i,k in enumerate(test_keys)}
    diffs=np.array([(new_hit[[ti[k] for k in t["keys"]]].astype(float)-old_hit[[ti[k] for k in t["keys"]]]).mean(0)*100 for t in tuples])
    rng=np.random.default_rng(0)
    boot=diffs[rng.integers(len(tuples),size=(2000,len(tuples)))].mean(1)
    result["attribute_label_agreement_improvement_pp"]={
        "mean":diffs.mean(0).tolist(),"ci95":np.quantile(boot,[.025,.975],axis=0).T.tolist(),
        "old_wrong_new_right":((~old_hit)&new_hit).sum(0).tolist(),
        "old_right_new_wrong":(old_hit&(~new_hit)).sum(0).tolist(),
        "bootstrap":"2000 resamples of32 fixed category-balanced test four-image tuples,seed0",
        "labels_not_independent_physical_ground_truth":True}
    result["human_review_status"]=read(run / "human_review_status.json")
    result["runtime_device_amendment"]=read(run / "runtime_device_amendment.json")
    result["runtime_device_history"]=[read(p) for p in sorted(run.glob("runtime_device*.json"))]
    result["actual_forward_metadata"]=read(run / "features/metadata.json")
    result["semantic_scope"]="PACO object-tag agreement; incomplete independent human reference, no clear-subset or physical attribute claim"
    result["run_directory"]=str(run.relative_to(ROOT))
    result["status"]="completed_pending_independent_audit"
    write(output / "summary.json",result)
    write(ROOT / "experiments/results/paco_official_observer_20261016.json",result)
    return {"observers":list(result)[:2],"screen_passed":result["official_paco"]["screen_passed"]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("prepare","smoke","smoke_gpu","features","evaluate"),required=True)
    parser.add_argument("--device",choices=("cpu","cuda"))
    parser.add_argument("--cpu-threads",type=int)
    parser.add_argument("--gpu-memory-fraction",type=float)
    parser.add_argument("--forward-wall-seconds",type=int)
    args=parser.parse_args()
    cfg=read(CONFIG)
    cfg["execution_device"]=args.device or cfg["budget"]["device"]
    cfg["execution_cpu_threads"]=args.cpu_threads or cfg["budget"]["cpu_threads"]
    cfg["execution_gpu_memory_fraction"]=args.gpu_memory_fraction
    cfg["execution_forward_wall_seconds"]=args.forward_wall_seconds or cfg["budget"]["max_forward_wall_seconds"]
    assert 1<=cfg["execution_forward_wall_seconds"]<=3600
    assert 1<=cfg["execution_cpu_threads"]<=16
    if args.stage=="prepare":
        assert not POINTER.exists(),"Active experiment exists; preserve rather than overwrite"
        run=ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_paco_official_observer")
        run.mkdir(parents=True)
        shutil.copyfile(CONFIG,run / "execution_config.json")
        write(POINTER,{"run_directory":str(run.relative_to(ROOT))})
        (run / "tracked_worktree.diff").write_text(cmd(["git","diff","--binary"]))
        (run / "git_status.txt").write_text(cmd(["git","status","--short"]))
    else:
        run=ROOT / read(POINTER)["run_directory"]
        assert sha(CONFIG)==sha(run / "execution_config.json")
        assert read(run / "prepare/metadata.json")["status"]=="completed"
    output=run / args.stage
    output.mkdir()
    start=time.monotonic()
    metadata={"stage":args.stage,"status":"running","command":[sys.executable]+sys.argv,
              "git_commit":cmd(["git","rev-parse","HEAD"]),"config_sha256":sha(CONFIG),
              "python":sys.version,"platform":platform.platform(),"seed":cfg["seed"],
              "code_hashes":snapshot(run,args.stage),"failures":[],"device":cfg["execution_device"],"gpu_seconds":0,
              "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES")}
    metadata["gpu_memory_fraction"]=cfg["execution_gpu_memory_fraction"]
    metadata["cpu_threads"]=cfg["execution_cpu_threads"]
    metadata["forward_wall_seconds_cap"]=cfg["execution_forward_wall_seconds"]
    write(output / "metadata.json",metadata)
    (output / "environment_freeze.txt").write_text(cmd([sys.executable,"-m","pip","freeze"]))
    try:
        for repo,commit in (("paco_source","paco_commit"),("detectron2_source","detectron2_commit")):
            assert cmd(["git","-C",str(ROOT / cfg[repo]),"rev-parse","HEAD"])==cfg[commit]
        if args.stage=="prepare":
            report=prepare(run,cfg)
        elif args.stage in ("smoke","smoke_gpu","features"):
            if args.stage=="features":
                assert read(run / "smoke/metadata.json")["status"]=="completed"
                if cfg["execution_device"]=="cuda":
                    assert read(run / "smoke_gpu/metadata.json")["status"]=="completed"
                    assert read(run / "cpu_cuda_parity.json")["status"]=="passed"
            report=extract(run,cfg,"smoke" if args.stage=="smoke_gpu" else args.stage,output,start)
            if args.stage=="smoke_gpu":
                a=np.load(run / "smoke/attributes.npz")
                b=np.load(output / "attributes.npz")
                assert a["keys"].tolist()==b["keys"].tolist()
                logit_error=float(abs(a["full_logits"]-b["full_logits"]).max())
                probability_error=float(abs(a["probabilities"]-b["probabilities"]).max())
                assert logit_error<1e-3 and probability_error<1e-4
                write(run / "cpu_cuda_parity.json",{"status":"passed","validation_images":4,
                      "logit_max_error":logit_error,"pair_probability_max_error":probability_error,
                      "precision":"FP32 both devices, no input/method changes"})
        else:
            report=evaluate(run,cfg,output)
        metadata.update(report,status="completed",elapsed_seconds=time.monotonic()-start)
    except Exception as e:
        metadata.update(status="failed",elapsed_seconds=time.monotonic()-start,failures=[repr(e)],traceback=traceback.format_exc())
        if cfg["execution_device"]=="cuda":
            metadata["gpu_seconds"]=time.monotonic()-start
        write(output / "metadata.json",metadata)
        raise
    write(output / "metadata.json",metadata)
    print(json.dumps({"run_directory":str(run.relative_to(ROOT)),**metadata}),flush=True)


if __name__=="__main__":
    main()
