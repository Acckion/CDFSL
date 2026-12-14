"""Fetch the author's pinned PACO-LVIS annotations; no images or model weights."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "experiments/configs/paco_criterion_switch_pilot.json"
OUT = ROOT / "datasets/raw/PACO-LVIS"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    cfg = json.loads(CFG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    final = OUT / "paco_lvis_v1.zip"
    start = time.monotonic()
    downloaded = False
    if not final.exists():
        temp = OUT / "paco_lvis_v1.zip.part"
        # Retain a failed file unchanged; resume a copy, whose final hash must
        # still match the author's original release checksum.
        if temp.exists():
            failed = OUT / ("paco_lvis_v1.failed_" + digest(temp)[:16] + ".part")
            if failed.exists():
                raise RuntimeError("Failed download already preserved; inspect rather than overwrite")
            temp.rename(failed)
            shutil.copyfile(failed, temp)
        head = urllib.request.Request(cfg["annotation_url"], method="HEAD")
        with urllib.request.urlopen(head, timeout=40) as response:
            expected_size = int(response.headers["Content-Length"])
            etag = response.headers.get("ETag")
        assert expected_size <= cfg["archive_byte_cap"]
        size = temp.stat().st_size if temp.exists() else 0
        assert size <= expected_size
        attempts = []
        for attempt in range(4):
            if size == expected_size:
                break
            headers = {"User-Agent": "CDFSL-annotation-audit/1.0"}
            if size:
                headers["Range"] = "bytes=" + str(size) + "-"
                if etag:
                    headers["If-Range"] = etag
            req = urllib.request.Request(cfg["annotation_url"], headers=headers)
            old_size = size
            with urllib.request.urlopen(req, timeout=40) as response:
                if size:
                    assert response.status == 206
                    assert response.headers["Content-Range"].startswith("bytes " + str(size) + "-")
                if etag and response.headers.get("ETag"):
                    assert etag == response.headers["ETag"]
                with temp.open("ab" if size else "xb") as stream:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        size += len(chunk)
                        if size > expected_size or time.monotonic() - start > cfg["annotation_download_seconds_cap"]:
                            raise RuntimeError("Annotation download resource limit exceeded")
                        stream.write(chunk)
            attempts.append({"offset": old_size, "bytes_received": size - old_size})
        write_record = {"expected_bytes": expected_size, "actual_bytes": size, "etag": etag,
                        "attempts": attempts, "elapsed_seconds": time.monotonic() - start}
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        (OUT / ("download_" + stamp + ".json")).write_text(json.dumps(write_record, indent=2) + "\n")
        if size != expected_size:
            raise RuntimeError("HTTP response truncated before the declared Content-Length")
        if digest(temp) != cfg["annotation_sha256"]:
            raise RuntimeError("Publisher annotation checksum mismatch; preserve failed download")
        temp.rename(final)
        downloaded = True
    assert digest(final) == cfg["annotation_sha256"], "Existing raw archive does not match publisher checksum"
    with zipfile.ZipFile(final) as archive:
        members = [x for x in archive.infolist() if not x.is_dir()]
        assert sum(x.file_size for x in members) <= cfg["uncompressed_annotation_byte_cap"]
        assert archive.testzip() is None
        contents = [{"member": x.filename, "bytes": x.file_size, "compressed_bytes": x.compress_size} for x in members]
    record = {
        "status": "publisher_checksum_and_zip_crc_verified",
        "url": cfg["annotation_url"], "archive": str(final.relative_to(ROOT)),
        "sha256": digest(final), "bytes": final.stat().st_size,
        "publisher_checksum_source": "https://github.com/facebookresearch/paco/blob/main/README.md",
        "members": contents, "elapsed_seconds": time.monotonic() - start,
        "downloaded_this_invocation": downloaded,
        "images_downloaded": False, "models_run": False
    }
    provenance = OUT / "paco_lvis_v1.provenance.json"
    if not provenance.exists():
        provenance.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
