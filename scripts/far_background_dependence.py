"""Fixed pretrained-function background intervention; never trains or selects labels."""
import argparse
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageFilter, ImageDraw
import torch
import compare_adaptation as base

ROOT = base.ROOT
CONFIG = ROOT/'experiments/configs/far_background_dependence.json'
PREPARE_STATE = {}


def read(p): return json.loads(Path(p).read_text())


def write(p, value): Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def sha(p): return base.sha256(p)


def array_sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def cap(seconds):
    def stop(*_): raise TimeoutError('Fixed stage wall-time limit')
    signal.signal(signal.SIGALRM, stop); signal.setitimer(signal.ITIMER_REAL, seconds)


def rectangle(seg):
    mask = np.any(seg > 8, axis=-1)
    yy, xx = np.nonzero(mask); assert len(xx)
    return [max(0, int(xx.min())-8), max(0, int(yy.min())-8),
            min(224, int(xx.max())+9), min(224, int(yy.max())+9)]


def outside(box):
    x0, y0, x1, y1 = box
    b = np.ones((224, 224), bool); b[y0:y1, x0:x1] = False
    return b


def shape(z):
    a = np.asarray(z, float)-np.asarray(z, float).mean(-1, keepdims=True)
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    assert np.min(length) > 1e-12
    return a/length


def alignment(z):
    # background donor, image, output class
    return np.mean(np.einsum('cqc->qc', z)-(z.sum(0)-np.einsum('cqc->qc', z))/4, axis=-1)


def numerical_smoke():
    rng = np.random.default_rng(84160)
    row = rng.normal(size=(5, 7, 1)); col = rng.normal(size=(1, 7, 5))
    np.testing.assert_allclose(alignment(row+col), 0, atol=1e-15, rtol=0)
    fixture = np.broadcast_to(np.eye(5)[:, None], (5, 7, 5)).copy()
    np.testing.assert_allclose(alignment(fixture), 1, atol=1e-15, rtol=0)
    np.testing.assert_allclose(alignment(-fixture), -1, atol=1e-15, rtol=0)
    original = rng.integers(256, size=(224, 224, 3), dtype=np.uint8); b = outside([30, 40, 195, 190])
    altered = original.copy(); altered[b] = [20, 30, 40]
    np.testing.assert_array_equal(altered[~b], original[~b])
    return dict(additive_nuisance_zero=True, positive_negative_fixtures=True, retained_RGB_bitexact=True)


def panels(run, tid, pixels, boxes, backgrounds=None):
    # Diagnostic contact sheets; preserve each224pxmodel view without rescaling.
    out = []
    for block in range(4):
        sheet=Image.new('RGB',(5*240,5*248),'white');draw=ImageDraw.Draw(sheet)
        for cell,pos in enumerate(range(block*25,block*25+25)):
            tile=Image.fromarray(pixels[pos].copy())
            if backgrounds is not None:
                mask=Image.fromarray((~backgrounds[pos]).astype(np.uint8)*255)
                edge=np.array(mask.filter(ImageFilter.MaxFilter(3)))!=np.array(mask.filter(ImageFilter.MinFilter(3)))
                arr=np.array(tile);arr[edge]=[255,0,0];tile=Image.fromarray(arr)
            else:
                ImageDraw.Draw(tile).rectangle(tuple(int(v) for v in boxes[pos]),outline='red',width=1)
            x,y=(cell%5)*240,(cell//5)*248;sheet.paste(tile,(x,y+18));draw.text((x+2,y+2),f'{pos}: inside red kept',fill='black')
        p = run/'panels'/f'{tid}_{block}.png'; p.parent.mkdir(exist_ok=True)
        sheet.save(p);out.append(str(p.relative_to(run)))
    return out


def verify(run, m):
    for p, h in m['source_hashes'].items(): assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items(): assert sha(p) == h
    for p, h in m['artifacts'].items(): assert sha(run/p) == h
    for p, h in m['imported_source_sha256'].items(): assert sha(ROOT/'clip_baseline'/p) == h
    assert sha(ROOT/m['weights']) == m['weights_sha256']


def prepare():
    started = time.monotonic(); cfg = read(CONFIG); cap(cfg['budget']['prepare_wall_seconds'])
    smoke = numerical_smoke()
    source, previous = ROOT/cfg['source_run'], ROOT/cfg['input_audit_run']
    assert read(source/'audit.json')['status'] == read(previous/'audit.json')['status'] == 'passed'
    sm = read(source/'metadata.json'); tasks = [t for t in read(source/'tasks.json') if t['dataset'] == cfg['dataset'] and t['episode_id'] in cfg['episode_ids']]
    assert sorted(t['episode_id'] for t in tasks) == cfg['episode_ids'] and len(tasks) == 2
    images = read(source/'images.json'); rows = {r['task_id']: r for r in map(json.loads, (source/'full_conditions.jsonl').read_text().splitlines())}
    pairs = {r['image_id']: r for r in read(previous/'crop_pairs.json')}
    from data.datamgr import TransformLoader
    from torchvision.transforms import Compose
    transform = TransformLoader(224).get_composed_transform(aug=False)
    geometric = Compose(transform.transforms[:2]); numeric = Compose(transform.transforms[2:])
    import zipfile
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_far_background_dependence'); run.mkdir()
    files = ['scripts/far_background_dependence.py', str(CONFIG.relative_to(ROOT)), 'scripts/compare_adaptation.py',
             'docs/EXPERIMENT_RULES.md', 'docs/literature/class_evidence_identification_20261020.json',
             'docs/literature/class_evidence_input_validation_20261020.json']
    for p in files:
        dest = run/'source'/p; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/p, dest)
    parents = [source/n for n in ['metadata.json', 'audit.json', 'tasks.json', 'images.json', 'full_conditions.jsonl']]
    parents += [previous/n for n in ['metadata.json', 'results.json', 'audit.json', 'crop_pairs.json']]
    if cfg.get('preceding_input_ineligible_run'):
        parents.append(ROOT/cfg['preceding_input_ineligible_run']/'metadata.json')
    if cfg.get('region_review_parent'):
        parents += [ROOT/cfg['region_review_parent']/n for n in ['metadata.json','region_review.json','inputs.json']]
    selected_images = {k: images[k] for t in tasks for k in t['image_keys']}
    inputs = []
    for t in tasks:
        r = rows[t['task_id']]
        for name in ['output', 'adapters']:
            assert sha(r[name]) == r[name+'_sha256']; parents.append(Path(r[name]))
        t['cached'] = r
    write(run/'tasks.json', tasks); write(run/'images.json', selected_images)
    m = dict(status='registered_before_input_outcomes', config=cfg, smoke=smoke,
             source_hashes={p: sha(ROOT/p) for p in files}, parent_hashes={str(p): sha(p) for p in parents}, artifacts={},
             weights='experiments/weights/ViT-B-16.pt', weights_sha256=base.OFFICIAL_SHA256,
             imported_source_sha256=sm['imported_source_sha256'], source_provenance=sm['sources'],
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             prepare_command=[sys.executable, *sys.argv], python=sys.version, torch=torch.__version__, numpy=np.__version__,
             preprocessing=repr(transform), stages={}, failures=[], query_labels_for_selection=False, new_training_steps=0)
    write(run/'metadata.json', m)
    PREPARE_STATE.update(run=run,metadata=m,started=started)
    for name, args in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                       ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run/name).write_bytes(subprocess.check_output(args, cwd=ROOT))
    with zipfile.ZipFile(ROOT/'datasets/raw/PlantVillage.zip') as z:
        for t in tasks:
            pixels, boxes, backgrounds, records = [], [], [], []
            for key in t['image_keys']:
                rec = images[key]; assert sha(rec['path']) == rec['sha256']
                pair = pairs[rec['image_id']]; assert pair['matches'] == 1 and pair['original_sha256'] == rec['sha256']
                data = z.read(pair['member']); assert hashlib.sha256(data).hexdigest() == pair['segmented_sha256']
                import io
                original = Image.open(rec['path']).convert('RGB'); a = np.array(geometric(original))
                segment = np.array(geometric(Image.open(io.BytesIO(data)).convert('RGB')))
                box = rectangle(segment)
                if cfg.get('region_type') == 'foreground_dilated_16':
                    mask = Image.fromarray(np.any(segment > 8, axis=-1).astype(np.uint8)*255)
                    b = np.array(mask.filter(ImageFilter.MaxFilter(33))) == 0
                else:
                    b = outside(box)
                veto = next((v for v in cfg.get('manual_whole_image_vetoes',[]) if v['image_key']==key),None)
                if veto is not None:b[:]=False
                np.testing.assert_array_equal(numeric(Image.fromarray(a)).numpy(), transform(original).numpy())
                assert not np.any(b & np.any(segment > 8, axis=-1))
                records.append(dict(key=key, box=box, changed_region_fraction=float(b.mean()),
                    eligible=bool(b.mean() >= .01), original_model_view_sha256=array_sha(a),
                    retained_original_pixels_sha256=array_sha(a[~b]), source_segmented_sha256=pair['segmented_sha256'],
                    manual_veto_reason=veto['reason'] if veto is not None else None))
                pixels.append(a); boxes.append(box); backgrounds.append(b)
            pixels, boxes, backgrounds = np.array(pixels), np.array(boxes), np.array(backgrounds)
            colors = []
            counts = []
            for c in range(5):
                samples = [pixels[i][backgrounds[i]] for i in range(c*5, c*5+5) if backgrounds[i].any()]
                if not samples:
                    m['status'] = 'input_ineligible'; m['failures'].append(dict(task=t['task_id'], missing_class_background=c)); write(run/'metadata.json', m)
                    raise ValueError('No far-background support pixels; no task substitution')
                values = np.concatenate(samples); colors.append(np.rint(np.median(values, axis=0)).astype(np.uint8)); counts.append(len(values))
            colors = np.array(colors)
            self_colors = np.array([np.rint(np.median(a[b], axis=0)).astype(np.uint8) if b.any() else np.zeros(3, np.uint8) for a, b in zip(pixels, backgrounds)])
            p = run/'inputs'/f"{t['task_id']}.npz"; p.parent.mkdir(exist_ok=True)
            np.savez_compressed(p, pixels=pixels, boxes=boxes, background=backgrounds, colors=colors, self_colors=self_colors)
            pnames = panels(run, t['task_id'], pixels, boxes, backgrounds if cfg.get('region_type') else None)
            inputs.append(dict(task_id=t['task_id'], path=str(p.relative_to(run)), sha256=sha(p), records=records,
                 class_colors=colors.tolist(), class_background_pixel_counts=counts,
                 maximum_class_color_distance=float(np.linalg.norm(colors.astype(float)[:, None]-colors.astype(float)[None], axis=-1).max()),
                 eligible_query_count=sum(v['eligible'] for v in records[25:]),
                 no_op_queries=sum(v['changed_region_fraction'] == 0 for v in records[25:]), panels=pnames))
    write(run/'inputs.json', inputs)
    for p in ['tasks.json', 'images.json', 'inputs.json']+[v['path'] for v in inputs]+[n for v in inputs for n in v['panels']]: m['artifacts'][p] = sha(run/p)
    m.update(status='inputs_prepared_pending_region_review', CPU_prepare_seconds=time.monotonic()-started,
             CPU_prepare_peak_reported_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
    write(run/'metadata.json', m)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)), status=m['status'],
        tasks=[{k:v[k] for k in ['task_id', 'class_colors', 'eligible_query_count', 'no_op_queries', 'maximum_class_color_distance', 'panels']} for v in inputs], CPU_seconds=m['CPU_prepare_seconds'])), flush=True)


def new_model(task, state):
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    base.set_seed(task['initialization_seed'])
    params = argparse.Namespace(**task['cached']['options']); params.aux_container = {}
    backbone = build_model(copy.deepcopy(state)); apply_lora(params, backbone)
    model = CustomCLIP(params, task['class_names'], backbone, params).cuda().train()
    initial = base.snapshot(model)
    archived = torch.load(task['cached']['adapters'], map_location='cpu', weights_only=True)
    assert len(archived['initial']) == len(archived['trained']) == 145
    for name, value in archived['initial'].items(): torch.testing.assert_close(initial[name], value, rtol=0, atol=0)
    return model, params, initial, archived


def tensors(pixels):
    from data.datamgr import TransformLoader
    from torchvision.transforms import Compose
    transform = Compose(TransformLoader(224).get_composed_transform(aug=False).transforms[2:])
    return torch.stack([transform(Image.fromarray(a)) for a in pixels]).cuda()


def execute(run, stage):
    m = read(run/'metadata.json'); cfg = m['config']; verify(run, m)
    assert cfg['budget']['batch_size']==read(ROOT/cfg['source_run']/'metadata.json')['config']['budget']['evaluation_batch_size'], 'Use archived source evaluation batch for FP16 parity'
    review = read(run/'region_review.json'); assert review['status'] == 'passed' and review['images_reviewed'] == 200 and not review['unsafe_image_keys']
    assert stage not in m['stages']
    if stage == 'full': assert m['stages']['smoke']['status'] == 'completed'
    spent = sum(r['seconds'] for r in m['stages'].values()); remaining = cfg['budget']['GPU_total_wall_seconds_including_smoke']-spent
    cap(remaining); started = time.monotonic()
    stage_record = dict(status='running', seconds=0., command=[sys.executable, *sys.argv]); m['stages'][stage] = stage_record
    def save(): stage_record['seconds'] = time.monotonic()-started; write(run/'metadata.json', m)
    save()
    try:
        torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        free, total = torch.cuda.mem_get_info(); assert free/1024**3 >= cfg['budget']['minimum_free_GiB'], 'Not enough free GPU memory; no automatic retry'
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/total)
        stage_record.update(CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'], GPU_name=torch.cuda.get_device_name(), GPU_free_GiB_before=free/1024**3,
                            CUDA_build=torch.version.cuda, environment={k:os.environ[k] for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
        (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state = torch.jit.load(str(ROOT/m['weights']), map_location='cpu').state_dict()
        tasks = read(run/'tasks.json'); data = {v['task_id']:v for v in read(run/'inputs.json')}
        if stage == 'smoke': tasks = tasks[:1]
        outputs = []; maxparity = 0.
        for task in tasks:
            with (run/f'{stage}_{task["task_id"]}_model.log').open('x') as f, contextlib.redirect_stdout(f):
                model, params, initial, archived = new_model(task, state)
            with np.load(run/data[task['task_id']]['path']) as z:
                pixels, bgs, colors, selfcolors = [z[k] for k in ['pixels','background','colors','self_colors']]
            count = cfg['budget']['batch_size'] if stage == 'smoke' else 100
            x = tensors(pixels[:count]); result = {}
            with np.load(task['cached']['output']) as z: originals = {arm:z[key][:count] for arm,key in [('initial','initial_logits'),('joint','native_logits')]}
            for arm, adapter in [('initial',archived['initial']),('joint',archived['trained'])]:
                base.restore(model, {**initial, **adapter})
                original = base.predict(model, params, x, cfg['budget']['batch_size']).numpy()
                error = float(np.max(abs(original-originals[arm]))); maxparity = max(maxparity,error)
                assert error <= 1e-3 and np.array_equal(original.argmax(1), originals[arm].argmax(1)), (arm,error)
                result[arm+'_original'] = original
                if stage == 'full':
                    pp = pixels[25:].copy(); bg = bgs[25:]
                    for q in range(75): pp[q][bg[q]] = selfcolors[25+q]
                    assert np.array_equal(pp[~bg],pixels[25:][~bg])
                    result[arm+'_self_fill'] = base.predict(model,params,tensors(pp),cfg['budget']['batch_size']).numpy()
                    donor = []
                    for color in colors:
                        pp = pixels[25:].copy(); pp[bg] = color
                        assert np.array_equal(pp[~bg], pixels[25:][~bg])
                        donor.append(base.predict(model,params,tensors(pp),cfg['budget']['batch_size']).numpy())
                    result[arm+'_donor'] = np.array(donor)
            base.restore(model, initial)
            replay = base.predict(model,params,x,cfg['budget']['batch_size']).numpy()
            np.testing.assert_array_equal(replay,result['initial_original'])
            base.restore(model,initial)
            for name,value in model.state_dict().items(): torch.testing.assert_close(value.cpu(),initial[name],atol=0,rtol=0)
            path = run/f'{stage}_outputs'/(task['task_id']+'.npz'); path.parent.mkdir(exist_ok=True); np.savez_compressed(path,**result)
            outputs.append(dict(task_id=task['task_id'],path=str(path.relative_to(run)),sha256=sha(path),model_restore_bitexact=True,
                                original_logit_max_error=maxparity,query_labels_passed_to_model=False))
            del model,initial,archived,x; torch.cuda.empty_cache(); save()
        torch.cuda.synchronize()
        stage_record.update(status='completed', output_records=outputs, original_logit_max_error=maxparity,
            GPU_peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3, GPU_peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3)
        assert stage_record['GPU_peak_reserved_GiB'] <= cfg['budget']['GPU_memory_GiB']
        m['status'] = 'smoke_passed' if stage=='smoke' else 'predicted_pending_analysis'; save()
        print(json.dumps(dict(stage=stage,status=m['status'],seconds=stage_record['seconds'],maximum_original_parity_error=maxparity,
                             peak_reserved_GiB=stage_record['GPU_peak_reserved_GiB'])),flush=True)
    except BaseException as e:
        stage_record['status']='failed'; m['status']='technical_failure'; m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare','smoke','full']); p.add_argument('--run',type=Path); p.add_argument('--config',type=Path); args=p.parse_args()
    if args.config is not None: CONFIG = ROOT/args.config
    if args.stage=='prepare':
        try: prepare()
        except BaseException as e:
            if PREPARE_STATE:
                run=PREPARE_STATE['run'];m=read(run/'metadata.json')
                if m['status']!='input_ineligible':m['status']='technical_failure_before_predictions'
                m['failures'].append(dict(stage='prepare',type=type(e).__name__,message=str(e)))
                m['CPU_prepare_seconds']=time.monotonic()-PREPARE_STATE['started'];write(run/'metadata.json',m)
            raise
    else:
        assert args.run is not None; execute(ROOT/args.run,args.stage)
