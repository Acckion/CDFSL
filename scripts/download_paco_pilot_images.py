"""Fetch only manifest-selected original COCO images with size/time bounds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import threading
import time
import urllib.request
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets/raw/PACO-LVIS/images"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "experiments/configs/paco_switch_execution.json").read_text())
    assert sha(ROOT / cfg["objects"]) == cfg["objects_sha256"]
    objects = json.loads((ROOT / cfg["objects"]).read_text())
    rows = list(objects.values())
    if args.smoke:
        rows = [next(r for r in rows if r["split"] == split and r["attribute_targets"] == [a, b])
                for split in ("train", "val", "test") for a in range(2) for b in range(2)]
    start, downloaded = time.monotonic(), 0
    lock = threading.Lock()

    def fetch(r):
        nonlocal downloaded
        rel = Path(r["file_name"])
        assert len(rel.parts) == 2 and rel.parts[0] in ("train2017", "val2017") and rel.suffix == ".jpg"
        path = OUT / rel
        url = r["coco_url"]
        assert url == "http://images.cocodataset.org/" + rel.as_posix()
        path.parent.mkdir(parents=True, exist_ok=True)
        existed = path.exists()
        errors = []
        if not existed:
            data = None
            for attempt in range(3):
                try:
                    if time.monotonic() - start > cfg["image_download_seconds_cap"]:
                        raise TimeoutError("Selected image download wall-clock cap reached")
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "CDFSL-PACO-pilot/1.0"}), timeout=30) as response:
                        length = response.headers.get("Content-Length")
                        if length and int(length) > cfg["max_image_bytes"]:
                            raise RuntimeError("Image exceeds per-file byte cap")
                        data = response.read(cfg["max_image_bytes"] + 1)
                        if length and len(data) != int(length):
                            raise RuntimeError("Truncated image download")
                        if len(data) > cfg["max_image_bytes"]:
                            raise RuntimeError("Image exceeds per-file byte cap")
                    with Image.open(io.BytesIO(data)) as im:
                        assert im.size == (r["image_width"], r["image_height"])
                        im.verify()
                    break
                except Exception as e:
                    errors.append(type(e).__name__ + ": " + str(e))
                    data = None
            if data is None:
                return {"key": r["key"], "status": "failed", "url": url, "errors": errors}
            with lock:
                downloaded += len(data)
                assert downloaded <= cfg["max_total_image_bytes"]
            with path.open("xb") as f:
                f.write(data)
        with Image.open(path) as im:
            assert im.size == (r["image_width"], r["image_height"])
            im.load()
            rgb = im.convert("RGB")
            pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        return {"key": r["key"], "status": "verified", "path": str(path.relative_to(ROOT)), "url": url,
                "sha256": sha(path), "pixel_sha256": pixel_hash, "bytes": path.stat().st_size,
                "width": r["image_width"], "height": r["image_height"], "previously_present": existed,
                "recovered_errors": errors}

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, rows))
    failures = [r for r in records if r["status"] != "verified"]
    if not failures:
        pixels = [r["pixel_sha256"] for r in records]
        assert len(set(pixels)) == len(pixels), "Exact original-image pixel duplicate; stop before modeling"
    result = {"status": "passed" if not failures else "failed_stop_before_model", "smoke": args.smoke,
              "objects_sha256": cfg["objects_sha256"], "records": records, "failures": failures,
              "downloaded_bytes": downloaded, "elapsed_seconds": time.monotonic() - start}
    out = ROOT / cfg["panel_directory"] / ("image_download_smoke.json" if args.smoke else "image_index.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "smoke": args.smoke, "verified_images": len(records)-len(failures),
                      "failures": failures, "downloaded_bytes": downloaded, "elapsed_seconds": result["elapsed_seconds"]}))
    if failures:
        raise RuntimeError("No image substitution: selected images failed")


if __name__ == "__main__":
    main()
