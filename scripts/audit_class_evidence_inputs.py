"""Input eligibility only; intentionally never opens predictions or fits a model."""
import collections
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import zipfile

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT/'experiments/configs/class_evidence_intervention_inputs.json'
UUID = re.compile(r'^[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()


def suffix(name):
    stem = Path(name).stem
    match = UUID.match(stem)
    if match:
        stem = stem[match.end():].lstrip('_')
    return re.sub(r'_final_masked$', '', stem, flags=re.I).casefold()


def selected(task):
    ids = [i for group in task['supports'].values() for c in group for i in c]
    ids += [i for c in task['query'] for i in c]
    assert len(ids) == len(set(ids)) == 150
    return ids


def describe(v):
    a = np.array(v, float)
    assert a.size and np.isfinite(a).all()
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                min=float(a.min()), max=float(a.max()), p95=float(np.quantile(a, .95)))


def main():
    start = time.monotonic(); cfg = read(CFG)
    def stop(*_): raise TimeoutError('Registered input-audit wall cap')
    signal.signal(signal.SIGALRM, stop); signal.setitimer(signal.ITIMER_REAL, cfg['budget']['wall_seconds'])
    source = ROOT/cfg['source_run']; meta = read(source/'metadata.json'); old = read(ROOT/'experiments/results/support_seed_diagnostic_20261015.json')
    tasks, images = read(source/'tasks.json'), read(source/'images.json')
    assert read(source/'independent_audit.json')['status'] == 'passed'
    assert sha(source/'tasks.json') == old['provenance']['tasks_sha256']
    assert sha(source/'images.json') == old['provenance']['images_sha256']
    assert len(tasks) == 8
    indices = {d: read(ROOT/'datasets'/d/'novel.json') for d in ['CropDiseases', 'EuroSAT', 'ISIC', 'ChestX']}
    for disk, index in indices.items():
        canonical = {'EuroSAT': 'EuroSAT RGB', 'ISIC': 'ISIC 2018 Task 3'}.get(disk, disk)
        assert sha(ROOT/'datasets'/disk/'novel.json') == old['provenance']['sources'][canonical]['index_sha256']
    chosen = collections.defaultdict(set)
    for t in tasks:
        for i in selected(t):
            rec = images[f"{t['disk']}:{i}"]
            assert rec['path'] == indices[t['disk']]['image_names'][i]
            assert sha(rec['path']) == rec['sha256']
            chosen[t['disk']].add(i)
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_class_evidence_inputs')
    run.mkdir()
    files = [CFG, Path(__file__), ROOT/'docs/literature/class_evidence_identification_20261020.json', ROOT/'docs/EXPERIMENT_RULES.md']
    for p in files:
        dest = run/'source'/p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
    inputs = [ROOT/'datasets/raw/PlantVillage.zip', ROOT/'datasets/raw/reference_annotations/HAM10000_segmentations_lesion_tschandl_kaggle_v1.zip', ROOT/'datasets/ChestX/Data_Entry_2017.csv']
    provenance = dict(status='registered_before_input_outcomes', config=cfg,
        source_hashes={str(p.relative_to(ROOT)): sha(p) for p in files},
        parent_hashes={str(source/n): sha(source/n) for n in ['metadata.json', 'tasks.json', 'images.json', 'independent_audit.json']},
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
        environment={k: os.environ[k] for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        prediction_files_opened=0, class_output_labels_for_selection=False,
        inputs={str(p.relative_to(ROOT)): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in inputs})
    write(run/'metadata.json', provenance)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git', 'diff', '--no-ext-diff'], cwd=ROOT))
    crop = []; previews = []
    with zipfile.ZipFile(inputs[0]) as z:
        members = [n for n in z.namelist() if '/raw/segmented/' in n and not n.endswith('/')]
        byuuid, bysuffix = collections.defaultdict(list), collections.defaultdict(list)
        for n in members:
            cls = Path(n).parent.name; match = UUID.match(Path(n).name)
            if match: byuuid[(cls, match.group().casefold())].append(n)
            bysuffix[(cls, suffix(n))].append(n)
        for i in sorted(chosen['CropDiseases']):
            rec = images[f'CropDiseases:{i}']; p = Path(rec['path']); cls = p.parent.name; match = UUID.match(p.name)
            candidates = byuuid[(cls, match.group().casefold())] if match else bysuffix[(cls, suffix(p.name))]
            row = dict(image_id=i, raw_path=str(p), original_sha256=rec['sha256'],
                       match_key='UUID' if match else 'normalized_suffix', matches=len(candidates))
            if len(candidates) == 1:
                n = candidates[0]; data = z.read(n)
                a = np.array(Image.open(p).convert('RGB')); b = np.array(Image.open(io.BytesIO(data)).convert('RGB'))
                row.update(member=n, segmented_sha256=digest(data), ZIPCRC=z.getinfo(n).CRC,
                           original_shape=list(a.shape), segmented_shape=list(b.shape), same_shape=a.shape == b.shape)
                if a.shape == b.shape:
                    support = np.any(b > 8, axis=2).astype(np.uint8)*255
                    core = np.array(Image.fromarray(support).filter(ImageFilter.MinFilter(3))) > 0
                    row.update(core_fraction=float(core.mean()), core_nonempty=bool(core.any()))
                    if core.any():
                        delta = b.astype(float)-a.astype(float); absolute = abs(delta[core])
                        row.update(core_RGB_MAE=float(absolute.mean()), core_RGB_median=float(np.median(absolute)),
                                   core_RGB_p95=float(np.quantile(absolute, .95)),
                                   core_mean_channel_shift=delta[core].mean(0).tolist())
            crop.append(row)
        first = next(t for t in tasks if t['disk'] == 'CropDiseases' and t['episode_id'] == 0)
        lookup = {r['image_id']: r for r in crop}
        for c, ids in enumerate(first['supports']['A']):
            row = lookup[ids[0]]
            if row['matches'] == 1:
                dest = run/'previews'/f'class{c}_segmented.jpg'; dest.parent.mkdir(exist_ok=True); dest.write_bytes(z.read(row['member']))
                previews.append(dict(local_class=c, original=row['raw_path'], segmented=str(dest),
                                     original_sha256=row['original_sha256'], segmented_sha256=row['segmented_sha256']))
    isic = []
    with zipfile.ZipFile(inputs[1]) as z:
        lookup = {Path(n).name: n for n in z.namelist() if n.endswith('_segmentation.png')}
        for i in sorted(chosen['ISIC']):
            rec = images[f'ISIC:{i}']; p = Path(rec['path']); n = lookup.get(p.stem+'_segmentation.png')
            row = dict(image_id=i, image=p.name, mask_found=n is not None)
            if n is not None:
                data = z.read(n); mask = np.array(Image.open(io.BytesIO(data)))
                size = Image.open(p).size
                row.update(mask_sha256=digest(data), ZIPCRC=z.getinfo(n).CRC, mask_shape=list(mask.shape),
                           image_size=list(size), same_spatial_shape=mask.shape[:2] == (size[1], size[0]),
                           mask_values=np.unique(mask).tolist())
            isic.append(row)
    with inputs[2].open(newline='') as f: metadata = list(csv.DictReader(f))
    byname = {r['Image Index']: r for r in metadata}; assert len(byname) == len(metadata)
    chest = []; allviews = collections.Counter()
    for t in (t for t in tasks if t['disk'] == 'ChestX'):
        def row(i):
            name = Path(images[f'ChestX:{i}']['path']).name; r = byname[name]
            assert r['Finding Labels'] == indices['ChestX']['label_names'][indices['ChestX']['image_labels'][i]]
            assert r['View Position'] in ['AP', 'PA']
            return r
        for i in selected(t): allviews[row(i)['View Position']] += 1
        for group, support in t['supports'].items():
            classes = []
            for c in range(5):
                counts = collections.Counter(row(i)['View Position'] for i in support[c])
                querycounts = collections.Counter(row(i)['View Position'] for i in t['query'][c])
                absent = sum(n for v, n in querycounts.items() if counts[v] == 0)
                sp = {row(i)['Patient ID'] for i in support[c]}; qp = {row(i)['Patient ID'] for i in t['query'][c]}
                classes.append(dict(local_class=c, support_views=dict(counts), query_views=dict(querycounts),
                                    single_view_support=len(counts) == 1, query_with_unseen_view=absent,
                                    within_class_support_query_patient_overlap=len(sp & qp)))
            sp = {row(i)['Patient ID'] for cc in support for i in cc}; qp = {row(i)['Patient ID'] for cc in t['query'] for i in cc}
            chest.append(dict(task_id=t['task_id'], support_group=group, classes=classes,
                              support_query_patient_overlap=len(sp & qp)))
    matched = [r for r in crop if r['matches'] == 1 and r.get('same_shape') and r.get('core_nonempty')]
    summary = dict(CropDiseases=dict(selected_unique_images=len(crop), unique_twins=sum(r['matches'] == 1 for r in crop),
        missing=sum(r['matches'] == 0 for r in crop), ambiguous=sum(r['matches'] > 1 for r in crop),
        same_shape_core_nonempty=len(matched), core_RGB_MAE=describe([r['core_RGB_MAE'] for r in matched]),
        core_RGB_p95=describe([r['core_RGB_p95'] for r in matched]),
        semantic_mask_correctness_verified=False, direct_twin_is_background_only_verified=False),
        ISIC_2018_Task_3=dict(selected_unique_images=len(isic), masks_found=sum(r['mask_found'] for r in isic),
            same_shape=sum(r.get('same_spatial_shape', False) for r in isic),
            binary_0_255=sum(r.get('mask_values') == [0, 255] for r in isic),
            surrounding_skin_irrelevance_established=False),
        ChestX=dict(selected_assignments=int(sum(allviews.values())), observed_views=dict(allviews),
            support_class_cells=30, single_view_cells=sum(c['single_view_support'] for r in chest for c in r['classes']),
            query_unseen_view_assignments=sum(c['query_with_unseen_view'] for r in chest for c in r['classes']),
            query_assignments_across_three_supports=450,
            support_query_patient_overlap_by_condition={r['task_id']+'_'+r['support_group']: r['support_query_patient_overlap'] for r in chest},
            view_is_irrelevant_nuisance_established=False),
        EuroSAT_RGB=dict(selected_unique_images=len(chosen['EuroSAT']),
            known_label_preserving_background_intervention_in_current_inventory=False))
    # Keep canonical dataset identifiers even in the machine-readable summary.
    summary['ISIC 2018 Task 3'] = summary.pop('ISIC_2018_Task_3')
    summary['EuroSAT RGB'] = summary.pop('EuroSAT_RGB')
    write(run/'crop_pairs.json', crop); write(run/'isic_masks.json', isic); write(run/'chest_metadata.json', chest); write(run/'previews.json', previews)
    seconds = time.monotonic()-start
    result = dict(status='completed_input_audit', run=str(run.relative_to(ROOT)), config=cfg, summary=summary,
        verified_raw_images=sum(len(v) for v in chosen.values()), CPU_stage_wall_seconds=seconds, GPU_seconds=0,
        peak_reported_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        prediction_files_opened=0, new_model_fits=0, new_classification_results=0,
        artifacts_sha256={n: sha(run/n) for n in ['crop_pairs.json', 'isic_masks.json', 'chest_metadata.json', 'previews.json']})
    assert seconds < cfg['budget']['wall_seconds'] and result['peak_reported_RSS_GiB'] < cfg['budget']['memory_GiB']
    write(run/'results.json', result); provenance.update(status=result['status'], results_sha256=sha(run/'results.json')); write(run/'metadata.json', provenance)
    print(json.dumps(dict(run=result['run'], summary=summary, CPU_seconds=seconds), ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
