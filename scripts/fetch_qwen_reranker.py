"""Fetch one public pinned comparator, with fixed bytes/time and LFS hashes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REVISION = '4bd860ac4f15ad1897a214615cccc700f8f71818'
MODEL = 'Qwen/Qwen3-VL-Reranker-2B'
MAX_BYTES = 5 * 1024**3
MAX_SECONDS = 600


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    started = time.monotonic()
    folder = ROOT / 'experiments/weights/Qwen3-VL-Reranker-2B_4bd860ac4f15'
    folder.mkdir(exist_ok=True)
    url = f'https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true'
    api = json.load(urllib.request.urlopen(url, timeout=40))
    assert api['sha'] == REVISION
    chosen = [v for v in api['siblings'] if '/' not in v['rfilename'] and v['rfilename'] != '.gitattributes']
    assert sum(v['size'] for v in chosen) <= MAX_BYTES
    records, downloaded = [], 0
    for item in chosen:
        name = item['rfilename']
        f = folder / name
        asset_url = f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true'
        if f.exists():
            assert f.stat().st_size == item['size']
            h = sha(f)
            assert not item.get('lfs') or h == item['lfs']['sha256']
            records.append(dict(name=name, bytes=item['size'], sha256=h, url=asset_url, reused=True))
            continue
        partial = folder / (name + '.part')
        assert not partial.exists(), 'Retain and inspect prior partial file before another attempt'
        h = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(asset_url, timeout=60) as response, partial.open('xb') as out:
            while True:
                block = response.read(8 * 1024**2)
                if not block:
                    break
                size += len(block)
                downloaded += len(block)
                assert downloaded <= MAX_BYTES and size <= item['size']
                assert time.monotonic() - started <= MAX_SECONDS
                h.update(block)
                out.write(block)
        assert size == item['size']
        assert not item.get('lfs') or h.hexdigest() == item['lfs']['sha256']
        partial.rename(f)
        records.append(dict(name=name, bytes=size, sha256=h.hexdigest(), url=asset_url, reused=False))
    result = dict(status='complete_verified', model=MODEL, revision=REVISION, files=records,
                  bytes_downloaded=downloaded, maximum_bytes=MAX_BYTES, maximum_seconds=MAX_SECONDS,
                  seconds=time.monotonic() - started, created_UTC=datetime.now(timezone.utc).isoformat(),
                  download_script_sha256=sha(__file__), license='Apache-2.0 per official model/repository; see cached README',
                  target_data_disjointness='Training sources not completely disclosed; no claim the model never saw target data.')
    (folder / 'download_manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}), flush=True)


if __name__ == '__main__':
    main()
