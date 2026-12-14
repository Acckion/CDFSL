"""Preregistered same-architecture clinical-prior screen; baseline remains cached."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

import numpy as np
from run_observer_readout_match import processed, ridge, unit, smoke as ridge_smoke

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/domain_prior_capability.json'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def timer(seconds):
    def timeout(*_):
        raise TimeoutError(f'Preregistered stage cap {seconds} seconds')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def prepare():
    start = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_max_seconds'])
    source = ROOT / cfg['source_run']
    qwen = ROOT / cfg['qwen_run']
    assert read(source / 'metadata.json')['status'] == 'completed_audited'
    assert read(qwen / 'metadata.json')['status'] == 'completed_audited'
    tasks = [t for t in read(source / 'tasks.json') if t['episode_id'] in cfg['episode_ids']]
    assert len(tasks) == 8
    images_all = read(source / 'images.json')
    images = {k: images_all[k] for t in tasks for k in t['image_keys']}
    parents = [source / f for f in ['metadata.json', 'audit.json', 'tasks.json', 'images.json']]
    parents += [qwen / 'metadata.json', qwen / 'audit.json']
    for t in tasks:
        assert len(t['image_keys']) == 100 and len(set(t['image_keys'])) == 100
        assert sha(t['cached']['output']) == t['cached']['output_sha256']
        for k in t['image_keys']:
            assert sha(images[k]['path']) == images[k]['sha256']
        parents += [Path(t['cached']['output']), source / 'scores' / f"{t['task_id']}.npz",
                    qwen / 'scores' / f"{t['task_id']}.npz"]
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_domain_prior_capability')
    run.mkdir()
    paths = ['scripts/run_domain_prior_capability.py', 'scripts/audit_domain_prior_capability.py',
             'scripts/run_observer_readout_match.py', str(CONFIG.relative_to(ROOT)),
             'docs/literature/domain_prior_capability_20261020.json', 'docs/EXPERIMENT_RULES.md']
    for p in paths:
        shutil.copy2(ROOT / p, run / Path(p).name)
    official = Path('/tmp/cdfsl_domain_prior_20261020/wheel/health_multimodal/image/model/resnet.py')
    shutil.copy2(official, run / 'official_resnet.py')
    write(run / 'tasks.json', tasks)
    write(run / 'images.json', images)
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                          ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    parent = read(source / 'metadata.json')
    write(run / 'metadata.json', dict(status='registered', config=cfg,
          source_hashes={p: sha(ROOT / p) for p in paths}, parent_hashes={str(p): sha(p) for p in parents},
          tasks_sha256=sha(run / 'tasks.json'), images_sha256=sha(run / 'images.json'),
          official_resnet_sha256=sha(run / 'official_resnet.py'),
          source_provenance=parent['source_provenance'], imported_source_sha256=parent['imported_source_sha256'],
          git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
          python=sys.version, numpy=np.__version__, prepare_command=[sys.executable, *sys.argv],
          CPU_prepare_seconds=time.monotonic() - start, stages={}, failures=[]))
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(run, flush=True)


def checked(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT / p) == sha(run / Path(p).name) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    assert sha(run / 'tasks.json') == m['tasks_sha256'] and sha(run / 'images.json') == m['images_sha256']
    assert sha(run / 'official_resnet.py') == m['official_resnet_sha256']


def download(run, m):
    records = {}
    transferred = 0
    for name, spec in m['config']['checkpoints'].items():
        path = ROOT / spec['path']
        reused = path.exists()
        if not reused:
            partial = path.with_suffix(path.suffix + '.partial')
            assert not partial.exists(), 'Review previous partial transfer before retrying'
            path.parent.mkdir(exist_ok=True, parents=True)
            with urllib.request.urlopen(spec['url'], timeout=40) as response, partial.open('wb') as out:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    transferred += len(block)
                    assert transferred <= m['config']['budget']['download_max_bytes']
                    out.write(block)
            partial.rename(path)
        digest = sha(path)
        assert digest.startswith(spec.get('sha256', spec.get('sha256_prefix')))
        if 'md5' in spec:
            with path.open('rb') as f:
                assert hashlib.file_digest(f, 'md5').hexdigest() == spec['md5']
            assert path.stat().st_size == spec['size_bytes']
        records[name] = dict(path=str(path), sha256=digest, bytes=path.stat().st_size, reused=reused)
    assert sum(r['bytes'] for r in records.values()) <= m['config']['budget']['download_max_bytes']
    write(run / 'weights.json', records)
    m['weights_manifest_sha256'] = sha(run / 'weights.json')
    m['stages']['download']['transferred_bytes'] = transferred
    return 'weights_ready'


def backbone_state(spec, name):
    import torch
    state = torch.load(ROOT / spec['path'], weights_only=True, map_location='cpu')
    assert isinstance(state, dict)
    if name == 'B':
        prefix = 'encoder.encoder.'
        state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        assert len(state) > 300, 'Unexpected official image checkpoint structure'
    return {k: v for k, v in state.items() if not k.startswith('fc.')}


def tensor_hash(state):
    import torch
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def extract(run, m):
    import torch
    import torchvision
    from PIL import Image
    from torchvision.transforms import functional as vf, InterpolationMode
    cfg = m['config']
    checked(run, m)
    assert sha(run / 'weights.json') == m['weights_manifest_sha256']
    for row in read(run / 'weights.json').values():
        assert sha(row['path']) == row['sha256']
    torch.set_num_threads(2)
    torch.manual_seed(83601)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(5 * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    free, _ = torch.cuda.mem_get_info()
    assert free >= cfg['budget']['minimum_free_GiB'] * 1024 ** 3
    stage = m['stages']['extract']
    stage.update(torch=torch.__version__, torchvision=torchvision.__version__, CUDA_build=torch.version.cuda,
                 GPU_name=torch.cuda.get_device_name(), CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                 initial_free_bytes=free, trainable_parameters=0, dtype='float32', TF32=False)
    (run / 'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    spec = importlib.util.spec_from_file_location('official_resnet', run / 'official_resnet.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    models = {}
    hashes = {}
    shapes = None
    for name in ['B', 'I']:
        state = backbone_state(cfg['checkpoints'][name], name)
        # Old ImageNet files predate BN counters. These do not enter eval forward;
        # torchvision fills them with zero on load. All forward tensors must match.
        current = {k: tuple(v.shape) for k, v in state.items() if not k.endswith('num_batches_tracked')}
        if shapes is None:
            shapes = current
        assert current == shapes
        model = torchvision.models.resnet50(weights=None)
        model.fc = torch.nn.Identity()
        model.load_state_dict(state, strict=True)
        models[name] = model.cuda().eval().requires_grad_(False)
        hashes[name] = tensor_hash(models[name].state_dict())
    stage['model_hashes_before'] = hashes
    tasks, images = read(run / 'tasks.json'), read(run / 'images.json')
    (run / 'features').mkdir()
    records, batch_records, smoke_rows = [], [], []

    def inputs(keys, style):
        values = []
        for key in keys:
            row = images[key]
            assert sha(row['path']) == row['sha256']
            with Image.open(row['path']) as im:
                crop = vf.center_crop(vf.resize(im.convert('RGB'), [257, 257], InterpolationMode.BILINEAR), [224, 224])
                assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest() == row['crop224_sha256']
                x = vf.to_tensor(crop)
                if style == 'imagenet':
                    x = vf.normalize(x, [.485, .456, .406], [.229, .224, .225])
                values.append(x)
        return torch.stack(values)

    # Finish data and forward smoke checks for every domain before the full extraction loop.
    for task in tasks[::2]:
        for name, model in models.items():
            official = module.resnet50(pretrained=False)
            sd = model.state_dict()
            allowed = official.load_state_dict(sd, strict=False)
            assert set(allowed.missing_keys) == {'fc.weight', 'fc.bias'} and not allowed.unexpected_keys
            official = official.cuda().eval().requires_grad_(False)
            for style in ['raw', 'imagenet']:
                x = inputs(task['image_keys'][:8], style).cuda()
                with torch.inference_mode():
                    first = model(x)
                    torch.testing.assert_close(first, model(x), atol=0, rtol=0)
                    oracle = official(x).mean((2, 3))
                    torch.testing.assert_close(first, oracle, atol=2e-6, rtol=2e-6)
                    assert first.shape == (8, 2048) and torch.isfinite(first).all()
                    assert torch.all(first.norm(dim=-1) > 0)
                smoke_rows.append(dict(task_id=task['task_id'], bank=f'{name}_{style}',
                                       repeat_bit_exact=True, official_pool_max_error=float((first-oracle).abs().max())))
            del official
    write(run / 'smoke.json', dict(status='passed',forward=smoke_rows,math=ridge_smoke()))
    for task in tasks:
        features = {}
        for style in ['raw', 'imagenet']:
            for name, model in models.items():
                values = []
                for offset in range(0, 100, 8):
                    keys = task['image_keys'][offset:offset + 8]
                    pixels = inputs(keys, style)
                    with torch.inference_mode():
                        feature = model(pixels.cuda()).cpu().numpy()
                    assert np.isfinite(feature).all()
                    values.append(feature)
                    batch_records.append(dict(task_id=task['task_id'], bank=f'{name}_{style}',image_keys=keys,
                                              input_sha256=hashlib.sha256(pixels.numpy().tobytes()).hexdigest()))
                features[f'{name}_{style}'] = np.concatenate(values)
        path = run / 'features' / f"{task['task_id']}.npz"
        np.savez_compressed(path, **features)
        records.append(dict(task_id=task['task_id'],path=str(path.relative_to(run)),sha256=sha(path)))
        write(run / 'feature_records.json', records)
    torch.cuda.synchronize()
    after = {k: tensor_hash(v.state_dict()) for k,v in models.items()}
    assert after == hashes
    stage.update(model_hashes_after=after,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
                 peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
    assert stage['peak_GPU_reserved_bytes'] <= 5 * 1024 ** 3
    write(run / 'batch_records.json',batch_records)
    return 'features_completed'


def summarize(rows,cfg):
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,2,(4000,4,2))
    def stat(fn):
        a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],int)
        boots=np.stack([a[i][draws[:,i]].sum(1)*100/150 for i in range(4)],1)
        return dict(mean_pp=float(a.sum()*100/600),CI95_pp=np.quantile(boots.mean(1),[.025,.975]).tolist(),
                    by_dataset={d:dict(mean_pp=float(a[i].sum()*100/150),CI95_pp=np.quantile(boots[:,i],[.025,.975]).tolist())
                                for i,d in enumerate(cfg['datasets'])})
    accuracy={k:stat(lambda r:r['counts'][k]) for k in rows[0]['counts']}
    pairs={f'primary_minus_{k}':('J_B_raw',k) for k in ['native','J_I_raw','J_I_imagenet','J_DINO_avg','J_V']}
    pairs.update(raw_backbone=('B_raw_ridge','I_raw_ridge'),imagenet_backbone=('B_imagenet_ridge','I_imagenet_ridge'))
    delta={k:stat(lambda r:r['counts'][a]-r['counts'][b]) for k,(a,b) in pairs.items()}
    gates={}
    for key,value in delta.items():
        s=value['by_dataset']['ChestX']
        threshold=3 if key=='primary_minus_native' else 5 if key.endswith('backbone') else 2
        gates[key+'_gain']=s['mean_pp']+1e-10>=threshold
        gates[key+'_CI']=s['CI95_pp'][0]>1e-10
    return dict(accuracy=accuracy,deltas=delta,gates=gates,continue_gate_met=all(gates.values()))


def analyze(run,m):
    checked(run,m)
    cfg=m['config'];source=ROOT/cfg['source_run'];qwen=ROOT/cfg['qwen_run'];rows=[];records=[]
    (run/'scores').mkdir()
    for task,record in zip(read(run/'tasks.json'),read(run/'feature_records.json')):
        tid=task['task_id'];assert tid==record['task_id'] and sha(run/record['path'])==record['sha256']
        with np.load(run/record['path']) as z:
            scores={k+'_ridge':ridge(processed(z[k])) for k in cfg['factorial_banks']}
        with np.load(task['cached']['output']) as z:native=z['native_logits'].copy()
        scores['native']=native
        for key in cfg['factorial_banks']:scores['J_'+key]=.5*(unit(native)+unit(scores[key+'_ridge']))
        with np.load(source/'scores'/f'{tid}.npz') as z:
            for key in ['J_DINO_avg','J_V','J_F0']:scores[key]=z[key].copy()
            np.testing.assert_array_equal(native,z['native'])
        with np.load(qwen/'scores'/f'{tid}.npz') as z:np.testing.assert_allclose(scores['J_V'][25:],z['J_V_ridge'],atol=1e-9,rtol=0)
        pred={k:s[25:].argmax(1) for k,s in scores.items()};truth=np.repeat(np.arange(5),15)
        b=pred['native']==truth;p=pred['J_B_raw']==truth
        rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],
                         counts={k:int(sum(v==truth)) for k,v in pred.items()},predictions={k:v.tolist() for k,v in pred.items()},
                         primary_corrects=int(sum(~b&p)),primary_breaks=int(sum(b&~p))))
        path=run/'scores'/f'{tid}.npz';np.savez_compressed(path,**scores)
        records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
    result=summarize(rows,cfg)
    result.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=rows,new_neural_fits=0)
    write(run/'summary.json',result);write(run/'score_records.json',records)
    print(json.dumps(dict(continue_gate_met=result['continue_gate_met'],ChestX={k:v['by_dataset']['ChestX'] for k,v in result['accuracy'].items()},gates=result['gates'])),flush=True)
    return 'completed_pending_audit'


def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config']
    expected={'download':'registered','extract':'weights_ready','analysis':'features_completed'}
    assert m['status']==expected[stage]
    cap={'download':cfg['budget']['download_max_seconds'],'extract':cfg['budget']['GPU_total_seconds'],
         'analysis':cfg['budget']['CPU_analysis_max_seconds']}[stage]
    if stage=='extract':
        cap-=sum(x['elapsed_seconds'] for x in m.get('failed_extract_attempts',[]))
    assert cap>0
    timer(cap);start=time.monotonic();m['stages'][stage]=dict(status='running',command=[sys.executable,*sys.argv]);write(run/'metadata.json',m)
    try:
        m['status']={'download':download,'extract':extract,'analysis':analyze}[stage](run,m)
        m['stages'][stage].update(status='completed',elapsed_seconds=time.monotonic()-start)
        write(run/'metadata.json',m)
        print(json.dumps(m['stages'][stage]),flush=True)
    except BaseException as error:
        m['stages'][stage].update(status='failed',elapsed_seconds=time.monotonic()-start)
        m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(error).__name__,message=str(error)))
        write(run/'metadata.json',m)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',type=Path)
    parser.add_argument('--stage',choices=['download','extract','analysis']);args=parser.parse_args()
    prepare() if args.prepare else execute(args.run.resolve(),args.stage)
