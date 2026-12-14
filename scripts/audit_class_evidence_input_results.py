"""Independent PIL arithmetic and metadata replay for the input eligibility audit."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import signal
import sys
import time
import zipfile

from PIL import Image, ImageChops, ImageFilter, ImageStat

ROOT = Path(__file__).resolve().parents[1]


def read(p): return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''): h.update(b)
    return h.hexdigest()


def main(run):
    started = time.monotonic(); result = read(run/'results.json'); m = read(run/'metadata.json')
    limit = result['config']['budget']['wall_seconds']-result['CPU_stage_wall_seconds']
    def stop(*_): raise TimeoutError('Remaining registered input-audit budget')
    signal.signal(signal.SIGALRM, stop); signal.setitimer(signal.ITIMER_REAL, limit)
    shutil.copy2(__file__, run/'audit_class_evidence_input_results.py')
    for p, h in m['source_hashes'].items(): assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items(): assert sha(p) == h
    for p, row in m['inputs'].items(): assert sha(ROOT/p) == row['sha256']
    assert sha(run/'results.json') == m['results_sha256']
    for p, h in result['artifacts_sha256'].items(): assert sha(run/p) == h
    crop = read(run/'crop_pairs.json'); maximum = 0.; values = []
    with zipfile.ZipFile(ROOT/'datasets/raw/PlantVillage.zip') as z:
        for row in crop:
            assert row['matches'] == 1
            data = z.read(row['member']); assert hashlib.sha256(data).hexdigest() == row['segmented_sha256']
            assert sha(row['raw_path']) == row['original_sha256']
            a = Image.open(row['raw_path']).convert('RGB'); b = Image.open(io.BytesIO(data)).convert('RGB')
            assert a.size == b.size
            mask = [v.point(lambda x: 255 if x > 8 else 0) for v in b.split()]
            core = ImageChops.lighter(ImageChops.lighter(mask[0], mask[1]), mask[2]).filter(ImageFilter.MinFilter(3))
            count = core.histogram()[255]; assert count > 0
            assert abs(count/(a.width*a.height)-row['core_fraction']) < 1e-15
            channels = ImageStat.Stat(ImageChops.difference(a, b), mask=core).mean
            value = sum(channels)/3; maximum = max(maximum, abs(value-row['core_RGB_MAE'])); values.append(value)
    assert maximum < 1e-12
    assert abs(sum(values)/len(values)-result['summary']['CropDiseases']['core_RGB_MAE']['mean']) < 1e-12
    source = ROOT/result['config']['source_run']; tasks = read(source/'tasks.json'); records = read(source/'images.json')
    with (ROOT/'datasets/ChestX/Data_Entry_2017.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    byname = {r['Image Index']: r for r in rows}; assert len(byname) == len(rows)
    def get(i): return byname[Path(records[f'ChestX:{i}']['path']).name]
    previous = {(r['task_id'], r['support_group']): r for r in read(run/'chest_metadata.json')}
    mono = unseen = 0
    for t in (t for t in tasks if t['disk'] == 'ChestX'):
        for key, support in t['supports'].items():
            for c in range(5):
                s = [get(i) for i in support[c]]; q = [get(i) for i in t['query'][c]]
                have = {r['View Position'] for r in s}
                absent = sum(r['View Position'] not in have for r in q)
                mono += len(have) == 1; unseen += absent
                old = previous[(t['task_id'], key)]['classes'][c]
                assert old['query_with_unseen_view'] == absent
                assert old['single_view_support'] == (len(have) == 1)
                assert old['support_views'] == {v: sum(r['View Position'] == v for r in s) for v in have}
            ps = {get(i)['Patient ID'] for cc in support for i in cc}
            pq = {get(i)['Patient ID'] for cc in t['query'] for i in cc}
            assert previous[(t['task_id'], key)]['support_query_patient_overlap'] == len(ps & pq)
    assert mono == result['summary']['ChestX']['single_view_cells']
    assert unseen == result['summary']['ChestX']['query_unseen_view_assignments']
    with zipfile.ZipFile(ROOT/'datasets/raw/reference_annotations/HAM10000_segmentations_lesion_tschandl_kaggle_v1.zip') as z:
        lookup = {Path(n).name: n for n in z.namelist() if n.endswith('_segmentation.png')}
        for row in read(run/'isic_masks.json'):
            p = lookup[Path(row['image']).stem+'_segmentation.png']; data = z.read(p)
            assert hashlib.sha256(data).hexdigest() == row['mask_sha256']
            mask = Image.open(io.BytesIO(data)); values = sorted(v for _, v in mask.getcolors(mask.width*mask.height))
            assert values == [0, 255] and list(mask.size) == row['image_size']
    seconds = time.monotonic()-started
    audit = dict(status='passed', CPU_stage_wall_seconds=seconds, GPU_seconds=0,
                 independent_PIL_all_crop_core_MAE_max_error=maximum,
                 crop_pairs_replayed=len(crop), chest_classes_replayed=30,
                 ISIC_masks_replayed=len(read(run/'isic_masks.json')),
                 prediction_files_opened=0, neural_reproduction=False,
                 source_sha256=sha(__file__), result_sha256=sha(run/'results.json'), command=[sys.executable, *sys.argv])
    assert seconds < limit
    (run/'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__': main(ROOT/Path(sys.argv[1]))
