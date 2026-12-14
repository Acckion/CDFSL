"""Integrity-only supplementary input preparation; never runs a predictive model."""
import argparse
import binascii
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import platform
from pathlib import Path, PurePosixPath
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.request
import zipfile
import numpy as np
from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/isic_supplementary_input_preparation.json'
DCT_BASIS = np.cos(np.pi*np.arange(8)[:, None]*(np.arange(32)[None, :]+.5)/32)*np.sqrt(2/32)
DCT_BASIS[0] /= np.sqrt(2)
assert np.allclose(DCT_BASIS@DCT_BASIS.T, np.eye(8), rtol=0, atol=1e-14)


def read(p):
    return json.loads(Path(p).read_text())


def write(p, data):
    Path(p).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for b in iter(lambda: stream.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()


def limit(seconds):
    def stop(*_):
        raise TimeoutError('Declared data-preparation wall-time cap')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def verify(run, m):
    for p, digest in m['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == digest
    for p, digest in m['parent_hashes'].items():
        assert sha(p) == digest


def prepare():
    start, cpu = time.monotonic(), time.process_time()
    cfg = read(CONFIG)
    limit(cfg['budget']['prepare_wall_seconds'])
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert not (ROOT/cfg['raw_input_path']).exists()
    assert not (ROOT/cfg['candidate_image_directory']).exists()
    assert sha(cfg['label_source_archive']) == cfg['label_source_sha256']
    audit = read(ROOT/cfg['training_audit'])
    assert sha(ROOT/cfg['training_index']) == audit['index_sha256']
    request = urllib.request.Request(cfg['input_URL'], method='HEAD')
    with urllib.request.urlopen(request, timeout=30) as response:
        header = dict(URL=response.url, status=response.status, bytes=int(response.headers['Content-Length']),
                      ETag=response.headers.get('ETag'), Last_Modified=response.headers.get('Last-Modified'))
    assert header['status'] == 200 and header['bytes'] == cfg['expected_HTTP_bytes'] <= cfg['budget']['maximum_archive_bytes']
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_isic_supplementary_input')
    run.mkdir()
    sources = ['scripts/prepare_isic_supplementary_input.py', str(CONFIG.relative_to(ROOT)), 'docs/EXPERIMENT_RULES.md']
    for p in sources:
        dest = run/'source'/p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/p, dest)
    parents = [ROOT/cfg[k] for k in ['training_index', 'training_audit', 'label_source_record']]+[Path(cfg['label_source_archive'])]
    metadata = dict(status='registered', config=cfg, HTTP_HEAD=header,
        source_hashes={p: sha(ROOT/p) for p in sources}, parent_hashes={str(p): sha(p) for p in parents},
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        python=sys.version, numpy=np.__version__, PIL=pillow_version,
        platform=platform.platform(), environment={k: os.environ.get(k) for k in [
            'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        command=[sys.executable, *sys.argv], prepare_wall_seconds=time.monotonic()-start,
        prepare_CPU_seconds=time.process_time()-cpu, GPU_seconds=0, model_predictions=0, stages={}, failures=[])
    write(run/'metadata.json', metadata)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(dict(run=str(run.relative_to(ROOT)), status='registered', HTTP_bytes=header['bytes']), flush=True)


def download(run):
    m = read(run/'metadata.json')
    cfg = m['config']
    assert m['status'] == 'registered' and not m['stages']
    verify(run, m)
    limit(cfg['budget']['download_wall_seconds'])
    begin, cpu = time.monotonic(), time.process_time()
    record = dict(status='running', command=[sys.executable, *sys.argv])
    m['stages']['download'] = record
    write(run/'metadata.json', m)
    final = ROOT/cfg['raw_input_path']
    partial = final.with_name(final.name+'.'+run.name+'.partial')
    try:
        assert not final.exists() and not partial.exists()
        total, digest = 0, hashlib.sha256()
        with urllib.request.urlopen(cfg['input_URL'], timeout=30) as response, partial.open('xb') as output:
            record['response'] = dict(URL=response.url, status=response.status, Content_Length=response.headers.get('Content-Length'), ETag=response.headers.get('ETag'), Last_Modified=response.headers.get('Last-Modified'))
            stream_start = time.monotonic()
            while True:
                data = response.read(256*1024)
                if not data:
                    break
                total += len(data)
                assert total <= cfg['budget']['maximum_archive_bytes']
                output.write(data)
                digest.update(data)
                pause = total/cfg['budget']['download_rate_bytes_per_second']-(time.monotonic()-stream_start)
                if pause > 0:
                    time.sleep(min(pause, .1))
        assert total == cfg['expected_HTTP_bytes']
        with zipfile.ZipFile(partial) as archive:
            assert archive.testzip() is None
            assert sum(x.file_size for x in archive.infolist()) <= cfg['budget']['maximum_uncompressed_bytes']
        # Link cannot overwrite a concurrently created canonical archive.
        os.link(partial, final)
        partial.unlink()
        labels = ROOT/cfg['raw_labels_path']
        if labels.exists():
            assert sha(labels) == cfg['label_source_sha256']
        else:
            with Path(cfg['label_source_archive']).open('rb') as source, labels.open('xb') as dest:
                shutil.copyfileobj(source, dest)
        assert sha(final) == digest.hexdigest() and sha(labels) == cfg['label_source_sha256']
        record.update(status='completed', bytes=total, archive_sha256=digest.hexdigest(), ZIP_CRC_passed=True,
                      wall_seconds=time.monotonic()-begin, CPU_seconds=time.process_time()-cpu)
        m['status'] = 'download_completed'
    except BaseException as error:
        record.update(status='failed', wall_seconds=time.monotonic()-begin, CPU_seconds=time.process_time()-cpu)
        m['status'] = 'technical_failure'
        m['failures'].append(dict(stage='download', type=type(error).__name__, message=str(error), partial_path=str(partial)))
        raise
    finally:
        write(run/'metadata.json', m)
        signal.setitimer(signal.ITIMER_REAL, 0)
    print(record, flush=True)


def fingerprint(data):
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert('RGB')
        rgb.load()
        pixel = hashlib.sha256(str(rgb.size).encode()+b'\0'+rgb.tobytes()).hexdigest()
        gray = rgb.convert('L')
        small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
        low = (DCT_BASIS@small@DCT_BASIS.T).reshape(-1)
        pbits = low > np.median(low[1:])
        small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
        dbits = (small[:, 1:] > small[:, :-1]).reshape(-1)
        pack = lambda a: int.from_bytes(np.packbits(a).tobytes(), 'big')
        return dict(size=list(rgb.size), pixel_sha256=pixel, pHash=pack(pbits), dHash=pack(dbits))


def audit(run):
    start, cpu = time.monotonic(), time.process_time()
    m = read(run/'metadata.json')
    cfg = m['config']
    assert m['status'] == 'download_completed'
    verify(run, m)
    limit(cfg['budget']['audit_wall_seconds'])
    record = dict(status='running', command=[sys.executable, *sys.argv])
    m['stages']['audit'] = record
    write(run/'metadata.json', m)
    try:
        archive_path = ROOT/cfg['raw_input_path']
        assert sha(archive_path) == m['stages']['download']['archive_sha256']
        previous = read(ROOT/cfg['training_audit'])
        assert sha(ROOT/cfg['training_archive']) == previous['sources_sha256'][Path(cfg['training_archive']).name]
        with zipfile.ZipFile(ROOT/cfg['raw_labels_path']) as z:
            name = next(n for n in z.namelist() if n.endswith('.csv'))
            rows = list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
        labels = {}
        for row in rows:
            values = [float(row[c]) for c in cfg['class_order']]
            assert set(values) <= {0., 1.} and sum(values) == 1.
            assert row['image'] not in labels
            labels[row['image']] = values.index(1.)
        assert len(labels) == cfg['expected_images']
        assert np.bincount(list(labels.values()), minlength=7).tolist() == cfg['expected_class_counts']
        final = ROOT/cfg['candidate_image_directory']
        assert not final.exists()
        final.parent.mkdir(parents=True, exist_ok=True)
        staging = final.with_name('.'+final.name+'.'+run.name+'.partial')
        staging.mkdir()
        test = []
        with zipfile.ZipFile(archive_path) as z:
            infos = z.infolist()
            names = [i.filename for i in infos]
            assert len(names) == len(set(names))
            jpgs = [i for i in infos if not i.is_dir() and i.filename.lower().endswith('.jpg')]
            assert len(jpgs) == len(labels) and {Path(i.filename).stem for i in jpgs} == set(labels)
            nonimages = []
            for info in infos:
                path = PurePosixPath(info.filename)
                assert not path.is_absolute() and '..' not in path.parts and not stat.S_ISLNK(info.external_attr >> 16)
                if info.is_dir():
                    continue
                data = z.read(info)
                if info.filename.lower().endswith('.jpg'):
                    name = path.name
                    out = staging/name
                    with out.open('xb') as stream:
                        stream.write(data)
                    test.append(dict(image_id=path.stem, class_id=labels[path.stem], file_sha256=hashlib.sha256(data).hexdigest(),
                                     path=str(final/name), **fingerprint(data)))
                else:
                    nonimages.append(dict(member=info.filename, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        os.rename(staging, final)
        train = []
        index = read(ROOT/cfg['training_index'])
        assert len(index['image_names']) == len(index['image_labels']) == 10015
        with zipfile.ZipFile(ROOT/cfg['training_archive']) as z:
            zip_images = {Path(i.filename).stem: i for i in z.infolist() if i.filename.lower().endswith('.jpg')}
            assert len(zip_images) == 10015
            for path, label in zip(index['image_names'], index['image_labels']):
                data = Path(path).read_bytes()
                name = Path(path).stem
                info = zip_images[name]
                assert len(data) == info.file_size and binascii.crc32(data) & 0xffffffff == info.CRC
                train.append(dict(image_id=name, class_id=label, file_sha256=hashlib.sha256(data).hexdigest(), **fingerprint(data)))
        assert not (set(labels) & {x['image_id'] for x in train})
        for name, data in [('test_image_integrity.json', test), ('training_image_fingerprints.json', train)]:
            write(run/name, data)
        def grouped_ids(images, key):
            groups = {}
            for image in images:
                groups.setdefault(image[key], []).append(image['image_id'])
            return groups
        train_bytes = grouped_ids(train, 'file_sha256')
        train_pixels = grouped_ids(train, 'pixel_sha256')
        exact_bytes = [(x['image_id'], other) for x in test for other in train_bytes.get(x['file_sha256'], [])]
        exact_pixels = [(x['image_id'], other) for x in test for other in train_pixels.get(x['pixel_sha256'], [])]
        exact_within = {key: [ids for ids in grouped_ids(test, key).values() if len(ids) > 1]
                        for key in ['file_sha256', 'pixel_sha256']}
        pop = np.array([int(x).bit_count() for x in range(256)], dtype=np.uint8)
        train_hashes = {k: np.array([x[k] for x in train], dtype=np.uint64) for k in ['pHash', 'dHash']}
        near_cross, near_within = [], []
        for i, x in enumerate(test):
            distance = {k: pop[(v ^ np.uint64(x[k])).view(np.uint8).reshape(-1, 8)].sum(1) for k, v in train_hashes.items()}
            for j in np.flatnonzero((distance['pHash'] <= 4) | (distance['dHash'] <= 4)):
                near_cross.append(dict(test=x['image_id'], training=train[j]['image_id'], pHash_distance=int(distance['pHash'][j]), dHash_distance=int(distance['dHash'][j])))
            for y in test[:i]:
                pd, dd = (x['pHash'] ^ y['pHash']).bit_count(), (x['dHash'] ^ y['dHash']).bit_count()
                if pd <= 4 or dd <= 4:
                    near_within.append(dict(image_a=x['image_id'], image_b=y['image_id'], pHash_distance=pd, dHash_distance=dd))
        write(run/'duplicate_screen.json', dict(exact_byte_cross_pairs=exact_bytes, exact_pixel_cross_pairs=exact_pixels,
            exact_within_test_groups=exact_within,
            near_cross_candidates=near_cross, near_within_candidates=near_within, automatic_exclusions=0))
        assert sha(ROOT/cfg['training_index']) == previous['index_sha256']
        record.update(status='completed', wall_seconds=time.monotonic()-start, CPU_seconds=time.process_time()-cpu,
                      decoded_training_images=len(train), decoded_test_images=len(test))
        result = dict(status='images_integrity_and_duplicate_screen_completed', dataset=cfg['dataset'], split_role=cfg['split_role'],
            test_images=len(test), training_images=len(train), class_counts=dict(zip(cfg['class_order'], cfg['expected_class_counts'])),
            raw_archive_sha256=sha(archive_path), labels_archive_sha256=sha(ROOT/cfg['raw_labels_path']),
            exact_byte_cross_pairs=exact_bytes, exact_pixel_cross_pairs=exact_pixels,
            exact_within_test_groups=exact_within,
            near_cross_candidate_pairs=len(near_cross), near_within_candidate_pairs=len(near_within),
            duplicate_screen_scope=cfg['near_duplicate_screen'], automatic_exclusions=0,
            image_ID_overlap=0, all_test_images_decoded=True, all_training_images_decoded=True,
            canonical_training_index_unchanged=True, nonimage_archive_members=nonimages,
            workspace_exposure_audit_complete=False, lesion_patient_independence_established=False,
            confirmation_episodes_created=0, model_predictions=0, GPU_seconds=0,
            interpretation='Supplementaryinputcandidate preparedonly. Hashcandidates arenot duplicationverdicts. Noimagefiltering,primarybenchmarksubstitution,methodselection orconfirmationclaim.',
            artifacts={p: sha(run/p) for p in ['test_image_integrity.json', 'training_image_fingerprints.json', 'duplicate_screen.json']},
            audit_wall_seconds=record['wall_seconds'], audit_CPU_seconds=record['CPU_seconds'], command=[sys.executable, *sys.argv], script_sha256=sha(__file__))
        write(run/'summary.json', result)
        m['status'] = 'integrity_audit_completed'
    except BaseException as error:
        record.update(status='failed', wall_seconds=time.monotonic()-start, CPU_seconds=time.process_time()-cpu)
        m['status'] = 'technical_failure'
        m['failures'].append(dict(stage='audit', type=type(error).__name__, message=str(error)))
        raise
    finally:
        write(run/'metadata.json', m)
        signal.setitimer(signal.ITIMER_REAL, 0)
    print({k: result[k] for k in ['status', 'test_images', 'training_images', 'class_counts', 'exact_byte_cross_pairs', 'exact_pixel_cross_pairs', 'near_cross_candidate_pairs', 'near_within_candidate_pairs', 'audit_wall_seconds', 'audit_CPU_seconds']}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--run', type=Path)
    p.add_argument('--stage', choices=['download', 'audit'])
    args = p.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    os.nice(10)
    if args.prepare:
        prepare()
    elif args.stage == 'download':
        download(args.run.resolve())
    else:
        audit(args.run.resolve())
