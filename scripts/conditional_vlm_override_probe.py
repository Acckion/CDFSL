"""Fixed source-only conditional-comparison probe for the existing frozen 2B VLM.

cpu-contract never loads neural weights. prepare checks all exact source images.
execute is a separate, explicitly budgeted operation; no training or target data.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "experiments/weights/Qwen3-VL-2B-Instruct_89644892e4d8"
ENV = ROOT / ".conda/envs/20261018T225415_553106Z_multiimage_probe/bin/python"
IMAGE_ROOT = ROOT / "experiments/runtime/conditional_teacher_images_20261026/7cb263583a36a39a473c8fcf1482153050c1965f"
KEYS = ("overall", "agreement_aspect", "conflict_aspect")
PERMUTATIONS = list(itertools.permutations(range(3)))
PROMPT = ("Compare the three images shown side by side (left, middle, right). "
          "Which image differs most {aspect}? Answer with one word: left, middle, or right.")


def average_choice_probabilities(rows, permutations=PERMUTATIONS):
    """Map choices back to original images without summation-order artifacts.

    A model with position-only preferences must yield an exact three-way tie
    after all six permutations. Ordinary sum can break this tie at ~1e-17.
    """
    assert len(rows) == len(permutations) == 6
    assert {tuple(value) for value in permutations} == set(PERMUTATIONS)
    for row in rows:
        assert len(row) == 3 and all(math.isfinite(value) and 0 <= value <= 1 for value in row)
        assert abs(math.fsum(row) - 1) <= 1e-5
    return [math.fsum(row[permutation.index(original)] for row, permutation in zip(rows, permutations)) / 6
            for original in range(3)]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def panel_canvas(images, permutation):
    from PIL import Image, ImageOps
    canvas = Image.new("RGB", (1536, 512), (127, 127, 127))
    for position, index in enumerate(permutation):
        image = ImageOps.contain(images[index].convert("RGB"), (512, 512), Image.Resampling.BICUBIC)
        x = position * 512 + (512 - image.width) // 2
        y = (512 - image.height) // 2
        canvas.paste(image, (x, y))
    return canvas


def processor():
    from transformers import AutoProcessor
    p = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)
    p.image_processor.min_pixels = 4 * 32**2
    p.image_processor.max_pixels = 1280 * 32**2
    ids = [p.tokenizer.encode(word, add_special_tokens=False) for word in ("left", "middle", "right")]
    assert all(len(value) == 1 for value in ids) and len({v[0] for v in ids}) == 3
    return p, [value[0] for value in ids]


def inputs(p, canvas, factor):
    aspect = "overall" if factor == "overall" else "in terms of " + factor
    question = PROMPT.format(aspect=aspect)
    messages = [{"role": "user", "content": [{"type": "image", "image": canvas}, {"type": "text", "text": question}]}]
    text = p.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = p(text=[text], images=[canvas], padding=True, return_tensors="pt")
    return batch, text


def cpu_contract():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    started = time.monotonic()
    from PIL import Image
    p, ids = processor()
    images = [Image.new("RGB", (512, 512), color) for color in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]
    cases = []
    for permutation in PERMUTATIONS:
        batch, text = inputs(p, panel_canvas(images, permutation), "color")
        cases.append({"permutation": permutation, "input_shape": list(batch["input_ids"].shape),
                      "image_grid_thw": batch["image_grid_thw"].tolist(),
                      "pixel_values_sha256": hashlib.sha256(batch["pixel_values"].numpy().tobytes()).hexdigest(),
                      "prompt_sha256": hashlib.sha256(text.encode()).hexdigest()})
    assert len({x["pixel_values_sha256"] for x in cases}) == 6
    result = {"status": "passed_CPU_tokenization_and_synthetic_panel_geometry_only", "target_word_ids": ids,
              "script_sha256": sha(__file__), "model_download_manifest_sha256": sha(MODEL / "download_manifest.json"),
              "cases": cases, "python": sys.version, "elapsed_seconds": time.monotonic() - started,
              "new_model_forwards": 0, "neural_weights_loaded": False, "new_GPU_seconds": 0}
    save(ROOT / "experiments/results/conditional_vlm_override_CPU_contract_20261026.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}))


def prepare():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    inventory = read(ROOT / "experiments/results/conditional_override_manifest_20261026.json")
    manifest_path = ROOT / inventory["run"] / "manifest.json"
    assert sha(manifest_path) == inventory["manifest_sha256"]
    manifest, images = read(manifest_path), []
    for item in manifest["items"]:
        for path in item["image_paths"]:
            source = IMAGE_ROOT / path.removeprefix("data/odd_one_out/")
            assert source.is_file(), f"Exact source image unavailable: {path}"
            from PIL import Image
            with Image.open(source) as image:
                image.load()
                geometry = list(image.size)
            images.append({"source_path": path, "local_path": str(source.relative_to(ROOT)),
                           "sha256": sha(source), "dimensions": geometry})
    model_manifest = read(MODEL / "download_manifest.json")
    for item in model_manifest["files"]:
        assert sha(MODEL / item["name"]) == item["sha256"]
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_conditional_vlm_override_probe")
    run.mkdir()
    (run / "manifest.json").write_bytes(manifest_path.read_bytes())
    for file in (Path(__file__), ROOT / "scripts/score_conditional_override.py"):
        (run / file.name).write_bytes(file.read_bytes())
    save(run / "registration.json", {
        "status": "prepared_no_model_forward", "resource_approval": None,
        "manifest_sha256": inventory["manifest_sha256"], "images": images,
        "model_revision": model_manifest["revision"], "model_files": model_manifest["files"],
        "source_hashes": {str(file.relative_to(ROOT)): sha(file) for file in
                          (Path(__file__), ROOT / "scripts/score_conditional_override.py")},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)).hexdigest(),
        "prompt": PROMPT, "answer_words": ["left", "middle", "right"], "permutations": PERMUTATIONS,
        "preprocessing": "RGB,contain each complete image in512square,pad127gray,concatenate1536x512,no crop;native Qwen normalization.",
        "model_scope": "Existing2B-Instruct with language-only NF4 and BF16 visual/lm_head,not native8BTPIPS or a paper result reproduction.",
        "protocol_relation": "TPIPS AppendixC.4 open-VLM answer-token probabilities and six-permutation averaging; fixed paraphrased prompt explicitly recorded.",
        "maximum_forwards": 32 * 3 * 6 + 1, "GPU_budget_seconds": 1800,
        "GPU_NVML_process_memory_cap_GiB": 5, "smoke": "Firstforward repeat once; finite probabilities,target-word mass,grid and repeated argmax checked before continuing.",
        "no_training": True, "no_target_images_or_labels": True,
    })
    print(run)


def gpu_worker(run):
    registration = read(run / "registration.json")
    assert registration["resource_approval"], "A new explicit GPU resource budget is required; closed earlier budgets do not apply"
    assert (run / "job_started.json").exists(), "Start via the bounded parent execute command"
    started = time.monotonic()
    def timeout(*_):
        raise TimeoutError("Registered1800second GPU job limit")
    signal.signal(signal.SIGALRM, timeout)
    signal.signal(signal.SIGTERM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 1800)
    import torch
    from PIL import Image
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(4.5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    assert torch.cuda.mem_get_info()[0] >= 5.5 * 1024**3
    manifest = read(run / "manifest.json")
    assert sha(run / "manifest.json") == registration["manifest_sha256"]
    for path, digest in registration["source_hashes"].items():
        assert sha(ROOT / path) == digest
    for item in registration["model_files"]:
        assert sha(MODEL / item["name"]) == item["sha256"]
    paths = {}
    for image in registration["images"]:
        path = ROOT / image["local_path"]
        assert sha(path) == image["sha256"]
        paths[image["source_path"]] = path
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False,
                quantization_config=config, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval().requires_grad_(False)
    assert not any(isinstance(module, bnb.nn.Linear4bit) for module in model.model.visual.modules())
    assert sum(isinstance(module, bnb.nn.Linear4bit) for module in model.model.language_model.modules()) == 196
    p, ids = processor()
    raw, items = [], []
    peak_process_memory_MiB = 0
    def check_memory():
        nonlocal peak_process_memory_MiB
        output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True)
        values = [int(line.split(",")[1].strip()) for line in output.splitlines()
                  if line.split(",")[0].strip() == str(os.getpid())]
        assert values, "Process GPU memory is not observable; stop rather than discard the cap"
        peak_process_memory_MiB = max(peak_process_memory_MiB, sum(values))
        assert peak_process_memory_MiB <= 5 * 1024
    check_memory()
    save(run / "pip_freeze.json", subprocess.check_output([str(ENV), "-m", "pip", "freeze"], text=True).splitlines())
    for item in manifest["items"]:
        images = []
        for path in item["image_paths"]:
            with Image.open(paths[path]) as image:
                images.append(image.convert("RGB"))
        scores = {}
        for key in KEYS:
            position_probabilities = []
            for permutation in PERMUTATIONS:
                batch, text = inputs(p, panel_canvas(images, permutation), item[key]["name"])
                with torch.inference_mode():
                    logits = model(**batch.to("cuda"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    probabilities = logits[ids].softmax(-1).cpu().tolist()
                    mass = logits.softmax(-1)[ids].sum().item()
                    if not raw:
                        repeated = model(**batch.to("cuda"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
                        torch.testing.assert_close(logits[ids], repeated[ids], rtol=0, atol=1e-5)
                        save(run / "forward_smoke.json", {"status": "passed", "repeat_target_logits_close_1e_5": True,
                             "target_word_mass": mass, "image_grid_thw": batch["image_grid_thw"].tolist(), "extra_forwards": 1})
                check_memory()
                assert all(math.isfinite(x) for x in probabilities)
                value = [0.0] * 3
                for position, original in enumerate(permutation):
                    value[original] = probabilities[position]
                position_probabilities.append(probabilities)
                raw.append({"source_row_index": item["source_row_index"], "condition": key, "factor": item[key]["name"],
                            "permutation": permutation, "canonical_probabilities": value, "target_word_mass": mass,
                            "raw_top_token": p.tokenizer.decode([int(logits.argmax())]),
                            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                            "image_grid_thw": batch["image_grid_thw"].tolist()})
                save(run / "progress.json", {"completed_triplets": len(items), "forwards": len(raw) + 1,
                     "elapsed_seconds": time.monotonic() - started, "peak_observed_process_memory_MiB": peak_process_memory_MiB})
            scores[key] = average_choice_probabilities(position_probabilities)
        items.append({"source_row_index": item["source_row_index"], "scores": scores})
        save(run / "progress.json", {"completed_triplets": len(items), "forwards": len(raw) + 1,
             "elapsed_seconds": time.monotonic() - started, "peak_observed_process_memory_MiB": peak_process_memory_MiB})
        save(run / "raw_outputs.json", raw)
    save(run / "predictions.json", {"model": "existing_Qwen3VL2B_Instruct_languageNF4_frozen",
          "manifest_sha256": registration["manifest_sha256"], "score_type": "odd_one_out_probabilities_0_1_2", "items": items})
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({"status": "completed_source_measurement_only", "forwards_including_smoke": len(raw) + 1,
                     "peak_observed_process_memory_MiB": peak_process_memory_MiB, "seconds": time.monotonic() - started}))


def execute(run):
    registration = read(run / "registration.json")
    assert registration["resource_approval"], "A new explicit resource budget is required"
    assert not (run / "job_started.json").exists(), "No implicit repeat of a GPU attempt"
    save(run / "job_started.json", {"UTC": datetime.now(timezone.utc).isoformat(), "parent_PID": os.getpid(),
                                   "wall_seconds_cap": 1800, "approval": registration["resource_approval"]})
    started = time.monotonic()
    with (run / "GPU.stdout.log").open("w") as stream:
        try:
            worker = subprocess.run([sys.executable, str(Path(__file__).resolve()), "gpu-worker", "--run", str(run)],
                                    stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
            status = "completed" if worker.returncode == 0 else "technical_or_budget_failure"
            code = worker.returncode
        except subprocess.TimeoutExpired:
            status, code = "wall_budget_exhausted_child_killed_no_extension", None
    save(run / "job_outcome.json", {"status": status, "exit_code": code, "elapsed_seconds": time.monotonic() - started})
    if status != "completed":
        raise RuntimeError(status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("cpu-contract", "prepare", "execute", "gpu-worker"))
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.phase == "cpu-contract":
        cpu_contract()
    elif args.phase == "prepare":
        prepare()
    else:
        assert args.run is not None
        (execute if args.phase == "execute" else gpu_worker)(args.run.resolve())
