"""Fetch exact pinned source images by bounded HTTP ranges from sorted tar shards.

Archive ordering is only a search aid. Accept a match only after verifying the
tar checksum, exact member name, response range, PNG decoding and local hash.
The full archive SHA cannot be verified by a sparse fetch; record that limit.
"""

import argparse
import bisect
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import threading
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
REVISION = "7cb263583a36a39a473c8fcf1482153050c1965f"
LITERATURE = ROOT / "experiments/runtime/literature_20261026"
DESTINATION = ROOT / "experiments/runtime/conditional_teacher_images_20261026" / REVISION
NAME = re.compile(r"images/\d{6}_[012]\.png\Z")


def decode_png(data):
    # Network access can use the host SSL runtime without installing Pillow in
    # it; decode the unchanged bytes with the existing research environment.
    validator = """import io,json,sys
from PIL import Image
with Image.open(io.BytesIO(sys.stdin.buffer.read())) as image:
 assert image.format == 'PNG'
 image.load()
 print(json.dumps({'dimensions':image.size,'mode':image.mode}))
"""
    result = subprocess.check_output([str(ROOT / ".conda/envs/cdfsl/bin/python"), "-c", validator], input=data, timeout=15)
    return json.loads(result)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


class RangeReader:
    def __init__(self, maximum_bytes, maximum_seconds):
        self.maximum_bytes = maximum_bytes
        self.deadline = time.monotonic() + maximum_seconds
        self.received = 0
        self.accounted = 0
        self.requests = []
        self.cache = OrderedDict()
        self.lock = threading.RLock()

    def read(self, archive, start, stop):
        key = (archive, start, stop)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        url = f"https://huggingface.co/datasets/sywang/tpips-odd-one-out/resolve/{REVISION}/{archive}"
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop-1}"})
        for attempt in range(3):
            with self.lock:
                if time.monotonic() >= self.deadline or self.accounted + stop - start + 1 > self.maximum_bytes:
                    raise RuntimeError("Sparse source download reached its registered byte/time limit")
                # Reserve the entire possible read even if TLS later fails.
                self.accounted += stop - start + 1
            try:
                with urllib.request.urlopen(request, timeout=min(12, max(1, self.deadline - time.monotonic()))) as response:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status != 206 or not content_range.startswith(f"bytes {start}-{stop-1}/"):
                        raise RuntimeError("Server did not return the exact requested byte range; body not read")
                    value = response.read(stop - start + 1)
                break
            except urllib.error.URLError as exc:
                self.requests.append({"archive": archive, "start": start, "stop_exclusive": stop,
                                      "attempt": attempt + 1, "network_error": str(exc)[:180]})
                if (isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 429)) or attempt == 2 or time.monotonic() >= self.deadline:
                    raise
        with self.lock:
            self.received += len(value)
        if len(value) != stop - start:
            raise RuntimeError("Truncated/oversized HTTP range; no image accepted")
        self.requests.append({"archive": archive, "start": start, "stop_exclusive": stop,
                              "bytes": len(value), "range_sha256": sha_bytes(value)})
        with self.lock:
            self.cache[key] = value
            if len(self.cache) > 256:
                self.cache.popitem(last=False)
        return value


def headers(block, start):
    found = []
    for offset in range(0, len(block) - 511, 512):
        data = block[offset:offset+512]
        if data[257:262] != b"ustar" or data[156:157] not in (b"0", b"\0"):
            continue
        try:
            checksum = int(data[148:156].strip(b"\0 "), 8)
            if sum(data[:148]) + 8 * 32 + sum(data[156:]) != checksum:
                continue
            name = data[:100].split(b"\0", 1)[0].decode("utf-8")
            prefix = data[345:500].split(b"\0", 1)[0].decode("utf-8")
            if prefix:
                name = prefix + "/" + name
            if not NAME.fullmatch(name):
                continue
            size = int(data[124:136].strip(b"\0 "), 8)
        except (ValueError, UnicodeError):
            continue
        found.append({"name": name, "size": size, "header_offset": start + offset,
                      "data_offset": start + offset + 512})
    assert all(a["name"] < b["name"] for a, b in zip(found, found[1:])), "Observed tar order violated search assumption"
    return found


def locate(reader, archive, archive_size, target):
    lo, hi = 0, archive_size
    for _ in range(32):
        midpoint = (lo + hi) // 2
        candidates = []
        for window in (256 * 1024, 1024 * 1024, 2 * 1024 * 1024):
            start = max(lo // 512 * 512, (midpoint - window // 2) // 512 * 512)
            stop = min(archive_size, start + window)
            candidates = [h for h in headers(reader.read(archive, start, stop), start)
                          if lo <= h["header_offset"] < hi]
            if candidates:
                break
        if not candidates:
            raise RuntimeError("No validated header inside search interval; no full-archive fallback")
        header = min(candidates, key=lambda h: abs(h["header_offset"] - midpoint))
        if header["name"] == target:
            return header
        if header["name"] < target:
            lo = header["data_offset"] + (header["size"] + 511) // 512 * 512
        else:
            hi = header["header_offset"]
        if lo >= hi:
            raise RuntimeError("Exact source image not located; no substitution")
    raise RuntimeError("Source member search exceeded 32 steps")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "cohort"), required=True)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    result = json.loads((ROOT / "experiments/results/conditional_override_manifest_20261026.json").read_text())
    manifest_path = ROOT / result["run"] / "manifest.json"
    assert sha_bytes(manifest_path.read_bytes()) == result["manifest_sha256"]
    manifest = json.loads(manifest_path.read_text())
    starts = json.loads((LITERATURE / "TPIPS_tar_first_members_probe.json").read_text())["result"]
    assert len(starts) == 13 and all("first_member" in row for row in starts)
    starts.sort(key=lambda row: row["archive"])
    first_names = [row["first_member"] for row in starts]
    assert first_names == sorted(set(first_names))
    tree = json.loads((LITERATURE / "TPIPS_ooo_tree_pinned.json").read_text())
    sizes = {row["path"]: row["size"] for row in tree}
    byte_cap, second_cap = ((16 * 1024**2, 180) if args.phase == "smoke" else (1024**3, 1800))
    previous_bytes, previous_seconds, known = 0, 0.0, {}
    if args.resume_from is not None:
        assert args.phase == "cohort"
        prior_run = args.resume_from.resolve()
        prior_reg = json.loads((prior_run / "registration.json").read_text())
        prior = json.loads((prior_run / "download_record.json").read_text())
        assert prior_reg["phase"] == "cohort" and prior_reg["manifest_sha256"] == result["manifest_sha256"]
        assert prior_reg["revision"] == REVISION
        assert prior["status"] == "failed_or_budget_limited_no_substitution"
        charged = prior.get("accounted_response_bytes", sum(row["stop_exclusive"] - row["start"] + 1 for row in prior["HTTP_ranges"]))
        previous_bytes = prior.get("previous_accounted_response_bytes", 0) + charged
        previous_seconds = prior.get("previous_active_seconds", 0) + prior["elapsed_seconds"]
        byte_cap, second_cap = 1024**3 - previous_bytes, 1800 - previous_seconds
        assert byte_cap > 0 and second_cap > 0, "Original aggregate data preparation budget exhausted"
        known = {row["path"]: row["sha256"] for row in prior["files"]}
    items = manifest["items"][:1] if args.phase == "smoke" else manifest["items"]
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_conditional_override_image_" + args.phase)
    run.mkdir()
    write_new(run / "registration.json", {
        "phase": args.phase, "manifest_sha256": result["manifest_sha256"],
        "network_python": sys.version, "network_interpreter": sys.executable,
        "image_decoder_interpreter": str(ROOT / ".conda/envs/cdfsl/bin/python"),
        "script_sha256": sha_bytes(Path(__file__).read_bytes()), "revision": REVISION,
        "maximum_response_body_bytes": byte_cap, "maximum_elapsed_seconds": second_cap,
        "resume_from": str(args.resume_from) if args.resume_from else None,
        "previous_accounted_response_bytes": previous_bytes, "previous_active_seconds": previous_seconds,
        "cohort_aggregate_caps": {"accounted_response_bytes": 1024**3, "active_seconds": 1800},
        "IO_workers": 4 if args.resume_from else 1,
        "GPU_seconds": 0, "target_data_used": False, "source_test_labels_opened": False,
        "full_archive_hash_verified": False, "source": "Pinned official source tar ranges over HTTPS; exact named members only",
        "files_requested": [p for item in items for p in item["image_paths"]],
    })
    reader, files, started = RangeReader(byte_cap, second_cap), [], time.monotonic()
    try:
        def fetch_triplet(item):
            for path in item["image_paths"]:
                target = path.removeprefix("data/odd_one_out/")
                assert NAME.fullmatch(target)
                destination = DESTINATION / target
                if destination.exists():
                    data = destination.read_bytes()
                    if args.resume_from:
                        assert path in known and sha_bytes(data) == known[path], "Existing image has no matching prior provenance"
                    source_header = None
                    archive = None
                else:
                    index = bisect.bisect_right(first_names, target) - 1
                    assert index >= 0
                    archive = starts[index]["archive"]
                    source_header = locate(reader, archive, sizes[archive], target)
                    assert 0 < source_header["size"] <= 2 * 1024**2
                    data = reader.read(archive, source_header["data_offset"], source_header["data_offset"] + source_header["size"])
                decoded = decode_png(data)
                dimensions, mode = decoded["dimensions"], decoded["mode"]
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("xb") as stream:
                        stream.write(data)
                files.append({"path": path, "destination": str(destination.relative_to(ROOT)),
                              "bytes": len(data), "sha256": sha_bytes(data), "dimensions": dimensions,
                              "mode": mode, "archive": archive, "tar_header": source_header})
        if args.resume_from:
            with ThreadPoolExecutor(max_workers=4) as pool:
                # Force every future result, including exceptions, before curation.
                futures = [pool.submit(fetch_triplet, item) for item in items]
                failures = []
                for future in futures:
                    try:
                        future.result()
                    except Exception as exc:
                        failures.append(exc)
                if failures:
                    raise failures[0]
        else:
            for item in items:
                fetch_triplet(item)
        status = "completed_exact_source_image_fetch"
    except Exception as exc:
        status = "failed_or_budget_limited_no_substitution"
        write_new(run / "failure.json", {"type": type(exc).__name__, "detail": str(exc)})
        raise
    finally:
        order = {path: i for i, path in enumerate([p for item in items for p in item["image_paths"]])}
        files.sort(key=lambda row: order[row["path"]])
        write_new(run / "download_record.json", {"status": locals().get("status", "incomplete"),
                  "files": files, "HTTP_ranges": reader.requests, "response_body_bytes": reader.received,
                  "accounted_response_bytes": reader.accounted,
                  "previous_accounted_response_bytes": previous_bytes, "previous_active_seconds": previous_seconds,
                  "elapsed_seconds": time.monotonic() - started, "full_archive_hash_verified": False,
                  "new_GPU_seconds": 0, "new_model_forwards": 0})
        print(json.dumps({"run": str(run.relative_to(ROOT)), "files_completed": len(files),
                          "response_body_bytes": reader.received, "status": locals().get("status")}))


if __name__ == "__main__":
    main()
