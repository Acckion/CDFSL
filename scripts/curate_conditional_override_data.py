"""Curate the exact frozen source cohort after sparse fetch; no model use."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-run", type=Path, required=True)
    parser.add_argument("--previous-curation", type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    started = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("60-second curation cap")))
    signal.setitimer(signal.ITIMER_REAL, 60)
    fetch = args.fetch_run.resolve()
    previous = read(args.previous_curation)
    manifest_path = ROOT / previous["manifest"]
    assert sha(manifest_path) == previous["manifest_sha256"]
    manifest = read(manifest_path)
    registration, downloaded = read(fetch / "registration.json"), read(fetch / "download_record.json")
    assert registration["manifest_sha256"] == previous["manifest_sha256"]
    assert downloaded["status"] == "completed_exact_source_image_fetch"
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_conditional_override_data_curation")
    run.mkdir()
    shutil.copy2(__file__, run / "source.py")
    write_new(run / "registration.json", {
        "UTC": datetime.now(timezone.utc).isoformat(), "command": [sys.executable, *sys.argv],
        "CPU_seconds_cap": 60, "host_RSS_MiB_cap": 256, "GPU_seconds": 0,
        "expected_triplets": 32, "expected_images": 96, "no_filtering_or_substitution": True,
        "checks": "Exact manifest/path set;prior-vs-new hash consistency;complete PNG decode;actual size;named tar header;within-triplet pixel identity;cross-triplet overlap report.",
        "inputs": {str(path): sha(path) for path in (manifest_path, args.previous_curation, fetch / "registration.json", fetch / "download_record.json")},
        "script_sha256": sha(__file__), "python": sys.version, "Pillow": Image.__version__,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "tracked_dirty_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)).hexdigest(),
    })
    expected = {path for item in manifest["items"] for path in item["image_paths"]}
    assert len(manifest["items"]) == 32 and len(expected) == 96
    assert len(downloaded["files"]) == 96
    assert {row["path"] for row in downloaded["files"]} == expected
    provenance = {row["path"]: row for row in previous["verified_image_provenance"]}
    for row in downloaded["files"]:
        if row["path"] in provenance:
            assert row["sha256"] == provenance[row["path"]]["sha256"]
        if row["tar_header"] is not None:
            provenance[row["path"]] = dict(row, provenance_record=str(fetch / "download_record.json"))
    assert set(provenance) == expected
    verified = []
    for path, row in sorted(provenance.items()):
        local = ROOT / row["destination"]
        assert sha(local) == row["sha256"]
        header = row["tar_header"]
        assert header is not None and header["name"] == path.removeprefix("data/odd_one_out/")
        assert header["size"] == local.stat().st_size
        with Image.open(local) as image:
            assert image.format == "PNG"
            image.load()
            assert list(image.size) == row["dimensions"] and image.mode == row["mode"]
            rgb = image.convert("RGB")
            pixels = hashlib.sha256(str(rgb.size).encode() + b"\0" + rgb.tobytes()).hexdigest()
        verified.append(dict(row, decoded_RGB_pixel_sha256=pixels))
    lookup = {row["path"]: row for row in verified}
    for item in manifest["items"]:
        assert len({lookup[path]["decoded_RGB_pixel_sha256"] for path in item["image_paths"]}) == 3
    pixel_counts = Counter(row["decoded_RGB_pixel_sha256"] for row in verified)
    across_overlap = {key: count for key, count in pixel_counts.items() if count > 1}
    # Do not silently alter the predeclared independent-triplet analysis if
    # different path names reveal an image shared across multiple triplets.
    assert not across_overlap, "Cross-triplet pixel overlap requires a declared analysis revision before inference"
    image_directory = (ROOT / verified[0]["destination"]).parent
    assert {str(p.relative_to(ROOT)) for p in image_directory.glob("*.png")} == {row["destination"] for row in verified}
    accounted = downloaded["previous_accounted_response_bytes"] + downloaded["accounted_response_bytes"]
    active = downloaded["previous_active_seconds"] + downloaded["elapsed_seconds"]
    assert accounted <= 1024**3 and active <= 1800
    peak_MiB = int(next(line for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmHWM:")).split()[1]) / 1024
    assert peak_MiB <= 256 and "torch" not in sys.modules
    result = {
        "UTC": datetime.now(timezone.utc).isoformat(), "status": "all96fixed_source_images_independently_curated_no_neural_evaluation",
        "curation_run": str(run.relative_to(ROOT)), "fetch_run": str(fetch.relative_to(ROOT)),
        "manifest": str(manifest_path.relative_to(ROOT)), "manifest_sha256": previous["manifest_sha256"],
        "source_dataset_revision": manifest["source_revision"], "triplets": 32, "images": 96,
        "byte_identical_image_duplicates": sum(v - 1 for v in Counter(row["sha256"] for row in verified).values()),
        "decoded_pixel_duplicates": across_overlap, "within_triplet_all_images_distinct": True,
        "dimension_counts": {str(key): value for key, value in Counter(tuple(row["dimensions"]) for row in verified).items()},
        "mode_counts": dict(Counter(row["mode"] for row in verified)), "verified_image_provenance": verified,
        "full_archive_SHA256_verified": False,
        "integrity_boundary": "Pinned official HTTPS byte ranges plus checksum-validated exact tar-member names at fetch;local bytes and decoded pixels verified here. Sparse fetch does not verify a whole archive SHA.",
        "data_preparation_accounted_bytes": accounted, "data_preparation_active_seconds": active,
        "source_validation_is_development": True, "test_annotations_opened": False,
        "cohort_changed": False, "images_substituted": 0, "GPU_seconds": 0, "new_model_forwards": 0,
        "new_training_fits": 0, "new_target_outcomes": 0, "classification_result": False,
        "curation_elapsed_seconds": time.monotonic() - started, "peak_host_RSS_MiB": peak_MiB, "goal_complete": False,
    }
    write_new(run / "result.json", result)
    output = ROOT / "experiments/results/conditional_override_data_complete_20261029.json"
    write_new(output, result)
    print(json.dumps({key: result[key] for key in ("status", "curation_run", "images", "triplets", "data_preparation_accounted_bytes", "data_preparation_active_seconds", "GPU_seconds")}))


if __name__ == "__main__":
    main()
