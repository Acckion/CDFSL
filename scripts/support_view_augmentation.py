"""Bounded fixed input-view control; preserve imported baseline and optimizer RNG."""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
import compare_adaptation as base
from run_atha_specificity import new_model, state_hash

ROOT = base.ROOT
CFG = ROOT / 'experiments/configs/support_view_augmentation.json'
def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
def rows(p): return [json.loads(s) for s in Path(p).read_text().splitlines()]
def state(model, names): return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}


def mask(steps, count, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(steps) < steps // 2 for _ in range(count)], axis=1)


def train(model, params, images, labels, flips, steps, seed):
    base.set_seed(seed)
    model.train()
    optimizers = base.configure_trainable(model, 'joint', params)
    flipped = images.flip(-1)
    plan = torch.as_tensor(flips, device=images.device)
    history = []
    for step in range(steps):
        order = torch.as_tensor(np.random.permutation(len(labels)), device=images.device)
        for optimizer in optimizers: optimizer.zero_grad(set_to_none=True)
        chosen = torch.where(plan[step, :, None, None, None], flipped, images)
        params.aux_container = {'label': labels[order]}
        logits = model(chosen[order], label=labels[order], params=params)
        loss = torch.nn.functional.cross_entropy(logits, labels[order])
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all()
        for optimizer in optimizers: optimizer.step()
        history.append(dict(step=step, loss=float(loss.detach()), permutation=order.cpu().tolist()))
    params.aux_container = {}
    return history


def prepare():
    begin = time.monotonic()
    cfg = read(CFG)
    source = ROOT / cfg['source_run']
    old = read(source / 'metadata.json')
    assert read(source / 'audit.json')['status'] == 'passed'
    lookup = {r['task_id']:r for r in rows(source / 'full_conditions.jsonl')}
    tasks = [t for t in read(source / 'tasks.json') if t['episode_id'] in cfg['episode_ids']]
    images = read(source / 'images.json')
    selected = {}
    from data.datamgr import TransformLoader
    transform = TransformLoader(224).get_composed_transform(aug=False)
    for t in tasks:
        t['cached'] = lookup[t['task_id']]
        for key in ('adapters', 'output'):
            assert base.sha256(t['cached'][key]) == t['cached'][key + '_sha256']
        for key in t['image_keys']:
            im = images[key]
            assert base.sha256(im['path']) == im['sha256']
            with Image.open(im['path']) as image: image.verify()
            selected[key] = im
        with Image.open(images[t['image_keys'][0]]['path']) as image:
            rgb = image.convert('RGB')
            x = transform(rgb)
            torch.testing.assert_close(x.flip(-1).flip(-1), x, rtol=0, atol=0)
            # Mirror the exact center crop; verify normalized tensor flip independently of resize rounding.
            from torchvision.transforms import functional as vf
            crop = vf.center_crop(vf.resize(rgb, [257,257]), [224,224])
            a = vf.to_tensor(ImageOps.mirror(crop))
            b = vf.to_tensor(crop).flip(-1)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert len(tasks) == 8
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_support_view_augmentation')
    run.mkdir()
    paths = ['scripts/support_view_augmentation.py', 'scripts/audit_support_view_augmentation.py', 'scripts/compare_adaptation.py', 'scripts/run_atha_specificity.py', 'experiments/configs/support_view_augmentation.json', 'docs/literature/support_augmentation_20261019.json']
    hashes = {}
    for p in paths:
        hashes[p] = base.sha256(ROOT / p)
        shutil.copy2(ROOT / p, run / Path(p).name)
    write(run / 'tasks.json', tasks)
    write(run / 'images.json', selected)
    np.savez_compressed(run / 'flip_masks.npz', full=mask(100,25,cfg['mask_seed']), smoke=mask(4,25,cfg['mask_seed']))
    for name, cmd in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']), ('git.diff',['git','diff','--no-ext-diff','HEAD']), ('git-status.txt',['git','status','--short'])]:
        (run / name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m = dict(status='registered', config=cfg, source_hashes=hashes, tasks_sha256=base.sha256(run/'tasks.json'), images_sha256=base.sha256(run/'images.json'), masks_sha256=base.sha256(run/'flip_masks.npz'),
             source_metadata_sha256=base.sha256(source/'metadata.json'), source_provenance=old['sources'], imported_source_sha256=old['imported_source_sha256'],
             weights=old['config']['weights'],weights_sha256=old['config']['weights_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             python=sys.version,torch=torch.__version__,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-begin,stages={},failures=[])
    assert m['CPU_prepare_seconds'] <= cfg['budget']['CPU_prepare_max_seconds']
    write(run/'metadata.json',m)
    print(run,flush=True)


def execute(run, stage):
    start = time.monotonic()
    m = read(run/'metadata.json');cfg=m['config']
    assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=cfg['budget']['GPU_total_seconds_including_smoke']-sum(v['elapsed_seconds'] for v in m['stages'].values())
    assert remaining>0
    rec=dict(status='running',command=[sys.executable,*sys.argv],completed_fits=0)
    m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    def timeout(*_):raise TimeoutError('Fixed900second total GPU cap including smoke')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    save()
    try:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],initial_free_bytes=free)
        (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h
        for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        assert base.sha256(ROOT/m['weights'])==m['weights_sha256']
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        assert base.sha256(run/'flip_masks.npz')==m['masks_sha256']
        clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False)
        rec['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json');images=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        steps=4 if stage=='smoke' else 100
        with np.load(run/'flip_masks.npz') as z:flips=z[stage if stage=='smoke' else 'full']
        out=run/(stage+'_outputs');out.mkdir()
        with (run/(stage+'_conditions.jsonl')).open('x') as stream:
            for task in tasks:
                xs=[]
                keys=task['image_keys'][:25] if stage=='smoke' else task['image_keys']
                for key in keys:
                    im=images[key];assert base.sha256(im['path'])==im['sha256']
                    with Image.open(im['path']) as image:xs.append(transform(image.convert('RGB')))
                x=torch.stack(xs).cuda();y=torch.arange(5,device='cuda').repeat_interleave(5)
                old=task['cached'];archive=torch.load(old['adapters'],map_location='cpu',weights_only=True)
                controls=['stock','zero','flip'] if stage=='smoke' else ['baseline','flip']+(['replay'] if task['episode_id']==0 and task['dataset'] in ('CropDiseases','ChestX') else [])
                reference=None
                for condition in controls:
                    begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
                    with (run/f'{stage}_{task["task_id"]}_{condition}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        model,params,initial,names=new_model(task,clip_state)
                    assert state_hash(initial,names)==old['initial_adapters_sha256']
                    for n in names:torch.testing.assert_close(initial[n],archive['initial'][n],atol=0,rtol=0)
                    if condition=='baseline':
                        with torch.no_grad():
                            for n,p in model.named_parameters():
                                if n in names:p.copy_(archive['trained'][n])
                        history=[]
                    elif condition=='stock':
                        base.train_support(model,params,x[:25],y,'joint',steps,task['optimizer_seed']);history=[]
                    else:
                        plan=flips if condition=='flip' else np.zeros_like(flips)
                        history=train(model,params,x[:25],y,plan,steps,task['optimizer_seed'])
                    trained=state(model,names)
                    assert all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                    if condition=='stock':reference=trained
                    if condition=='zero':
                        for n in names:torch.testing.assert_close(trained[n],reference[n],atol=0,rtol=0)
                    if condition=='replay':
                        for n in names:torch.testing.assert_close(trained[n],archive['trained'][n],atol=0,rtol=0)
                    canonical=base.predict(model,params,x,10).numpy()
                    flipped=base.predict(model,params,x.flip(-1),10).numpy()
                    if stage=='full' and condition in ('baseline','replay'):
                        with np.load(old['output']) as z:np.testing.assert_array_equal(canonical,z['native_logits'])
                    if stage=='smoke':np.testing.assert_array_equal(canonical,base.predict(model,params,x,10).numpy())
                    op=out/f'{task["task_id"]}_{condition}.npz';np.savez_compressed(op,canonical=canonical,flipped=flipped)
                    ap=op.with_suffix('.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),ap)
                    hp=op.with_suffix('.json');write(hp,history)
                    torch.cuda.synchronize()
                    row=dict(task_id=task['task_id'],dataset=task['dataset'],condition=condition,steps=0 if condition=='baseline' else steps,
                             output=str(op.relative_to(run)),output_sha256=base.sha256(op),adapters=str(ap.relative_to(run)),adapters_sha256=base.sha256(ap),trajectory=str(hp.relative_to(run)),trajectory_sha256=base.sha256(hp),
                             initial_adapters_sha256=state_hash(initial,names),trained_adapters_sha256=state_hash(trained,names),frozen_parameters_unchanged=True,
                             query_images_used_for_training=False,query_labels_passed_to_model=False,training_support_positions=list(range(25)),
                             seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row['peak_GPU_reserved_bytes']<=5*1024**3
                    stream.write(json.dumps(row)+'\n');stream.flush()
                    rec['completed_fits']+=condition!='baseline';save()
                    del model,params,initial,trained;gc.collect();torch.cuda.empty_cache()
                del x,archive
        rec['status']='completed';m['status']=stage+'_completed';save()
        print(json.dumps(dict(stage=stage,status='completed',seconds=rec['elapsed_seconds'],fits=rec['completed_fits'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
