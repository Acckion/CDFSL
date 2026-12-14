"""Download the dataset author's public segmentation release with a byte cap."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
META_URL = "https://www.kaggle.com/api/v1/datasets/view/tschandl/ham10000-lesion-segmentations"
BYTE_LIMIT = 100000000
OUT = ROOT / "datasets/raw/reference_annotations"


def main():
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(META_URL, headers={"User-Agent": "CDFSL-reference-provenance/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        meta = json.loads(response.read(2000000))
    assert meta["ref"] == "tschandl/ham10000-lesion-segmentations"
    description = meta.get("description", "")
    assert "dermatologist" in description and "corrected" in description and "FIJI" in description
    version = meta.get("currentVersionNumber") or meta.get("versionNumber")
    assert isinstance(version, int) and version >= 1, "Do not silently download an unpinned version"
    url = "https://www.kaggle.com/api/v1/datasets/download/tschandl/ham10000-lesion-segmentations?datasetVersionNumber=" + str(version)
    target = OUT / f"HAM10000_segmentations_lesion_tschandl_kaggle_v{version}.zip"
    if target.exists():
        raise FileExistsError("Raw archive already exists; inspect its provenance rather than overwrite")
    temp = target.with_suffix(".zip.part")
    total, h = 0, hashlib.sha256()
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "CDFSL-reference-provenance/1.0"}), timeout=45) as response:
        length = response.headers.get("Content-Length")
        if length:
            assert int(length) <= BYTE_LIMIT
        with temp.open("xb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > BYTE_LIMIT or time.monotonic() - start > 300:
                    raise TimeoutError("Reference annotation download resource bound exceeded")
                h.update(chunk)
                out.write(chunk)
    with zipfile.ZipFile(temp) as archive:
        files = [x for x in archive.infolist() if not x.is_dir()]
        masks = [x for x in files if x.filename.lower().endswith(".png")]
        assert len(masks) == 10015
        assert len({Path(x.filename).name for x in masks}) == 10015
        assert all(Path(x.filename).name.startswith("ISIC_") for x in masks)
        assert sum(x.file_size for x in files) < 100000000
        assert archive.testzip() is None
        names = [x.filename for x in masks]
    temp.rename(target)
    record = {"status": "downloaded_and_archive_verified", "owner_ref": meta["ref"], "version": version,
              "metadata_url": META_URL, "download_url": url, "archive": str(target.relative_to(ROOT)),
              "bytes": total, "sha256": h.hexdigest(), "publisher_checksum_verified": False,
              "mask_count": len(names), "mask_members": names, "author_description": description,
              "source_paper": "https://doi.org/10.1038/s41591-020-0942-0",
              "reference_kind": "network-initialized; independently approved/corrected/redrawn by dataset-author dermatologist",
              "diagnostic_privileged_reference_only": True,
              "elapsed_seconds": time.monotonic() - start}
    target.with_suffix(".provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    # Save the exact public metadata, which contains no account credentials.
    (OUT / f"HAM10000_author_metadata_v{version}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ["mask_members", "author_description"]}))


if __name__ == "__main__":
    main()
