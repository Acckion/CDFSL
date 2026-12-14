"""Bounded HTTP-range download of the single predeclared official checkpoint."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = "https://dl.fbaipublicfiles.com/paco/models/vit_l_fpn_lvis.pth"
OUT = ROOT / "experiments/weights/paco_vit_l_fpn_lvis.pth"
SIZE = 4165238749
ETAG = '"7ae76a62d08fc21bec242a50ee5e4750-497"'


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    start = time.monotonic()
    record = OUT.with_suffix(".provenance.json")
    if OUT.exists():
        assert record.exists() and json.loads(record.read_text())["sha256"] == sha(OUT)
        print(json.dumps({"status": "existing_verified", "bytes": OUT.stat().st_size}))
        return
    parts = OUT.parent / "paco_vit_l_download_parts"
    parts.mkdir(exist_ok=True)
    step = (SIZE + 7) // 8
    # Preserve the interrupted sequential attempt. Its prefix can be reused.
    sequential = OUT.with_suffix(".pth.part")
    first = parts / "part_0"
    if sequential.exists() and not first.exists():
        assert sequential.stat().st_size < step
        shutil.copyfile(sequential, first)

    def fetch(i):
        path = parts / ("part_" + str(i))
        lo, hi = i * step, min((i + 1) * step, SIZE) - 1
        expected = hi - lo + 1
        for attempt in range(3):
            current = path.stat().st_size if path.exists() else 0
            assert current <= expected
            if current == expected:
                return {"part": i, "bytes": current, "sha256": sha(path)}
            if time.monotonic() - start > 1200:
                raise RuntimeError("Checkpoint download wall-time budget exceeded")
            request = urllib.request.Request(URL, headers={
                "Range": f"bytes={lo+current}-{hi}", "If-Range": ETAG,
                "User-Agent": "CDFSL-PACO-official-observer/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    assert response.status == 206
                    assert response.headers["Content-Range"] == f"bytes {lo+current}-{hi}/{SIZE}"
                    assert response.headers["ETag"] == ETAG
                    with path.open("ab" if current else "xb") as f:
                        for chunk in iter(lambda: response.read(1024**2), b""):
                            if time.monotonic() - start > 1200:
                                raise RuntimeError("Checkpoint download wall-time budget exceeded")
                            current += len(chunk)
                            assert current <= expected
                            f.write(chunk)
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
        assert path.stat().st_size == expected
        return {"part": i, "bytes": expected, "sha256": sha(path)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(fetch, range(8)))
    combined = OUT.with_suffix(".assembling")
    assert not combined.exists()
    with combined.open("xb") as target:
        for i in range(8):
            with (parts / ("part_" + str(i))).open("rb") as f:
                shutil.copyfileobj(f, target, 4 * 1024**2)
    assert combined.stat().st_size == SIZE
    digest = sha(combined)
    combined.rename(OUT)
    result = {"status": "complete", "url": URL, "bytes": SIZE, "etag": ETAG,
              "sha256": digest, "publisher_sha256_available": False,
              "integrity": "HTTPS, pinned length/ETag, Content-Range, local full SHA256; no publisher SHA256 claim",
              "parts": records, "elapsed_seconds": time.monotonic() - start}
    record.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
