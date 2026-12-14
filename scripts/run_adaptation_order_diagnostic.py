"""Bounded matched-update training-order probe using the original imported model."""
import argparse
import contextlib
from datetime import datetime,timezone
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
from PIL import Image
import torch
import compare_adaptation as base
from run_atha_specificity import new_model,state_hash
from resolution_information import capture
from adaptation_order import train

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]


def prepare():
    begin=time.monotonic();cfg=read(ROOT/'experiments/configs/adaptation_order_diagnostic.json');source=ROOT/cfg['source_run'];old=read(source/'metadata.json')
    assert read(source/'audit.json')['status']=='passed'
    lookup={r['task_id']:r for r in rows(source/'full_conditions.jsonl')};tasks=[t for t in read(source/'tasks.json') if t['episode_id'] in cfg['episode_ids']];images=read(source/'images.json');selected={}
    for t in tasks:
        t['cached']=lookup[t['task_id']]
        for field in ('adapters','output'):assert base.sha256(t['cached'][field])==t['cached'][field+'_sha256']
        for key in t['image_keys']:
            im=images[key];assert base.sha256(im['path'])==im['sha256']
            with Image.open(im['path']) as image:image.verify()
            selected[key]=im
    assert len(tasks)==8
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_adaptation_order_diagnostic');run.mkdir(exist_ok=False)
    files=['scripts/adaptation_order.py','scripts/run_adaptation_order_diagnostic.py','scripts/summarize_adaptation_order_diagnostic.py','scripts/audit_adaptation_order_diagnostic.py',
           'scripts/layer_information.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py','scripts/resolution_information.py','tests/test_adaptation_order.py',
           'experiments/configs/adaptation_order_diagnostic.json','docs/literature/adaptation_order_20261019.json']
    hashes={}
    for name in files:hashes[name]=base.sha256(ROOT/name);shutil.copy2(ROOT/name,run/Path(name).name)
    write(run/'tasks.json',tasks);write(run/'images.json',selected)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    m=dict(status='frozen',config=cfg,source_hashes=hashes,tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),source_metadata_sha256=base.sha256(source/'metadata.json'),
           weights=old['config']['weights'],weights_sha256=old['config']['weights_sha256'],source_provenance=old['sources'],imported_source_sha256=old['imported_source_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,stages={},failures=[],CPU_prepare_seconds=time.monotonic()-begin,
           prepare_command=[sys.executable,*sys.argv])
    write(run/'metadata.json',m);print(str(run),flush=True)


def adaptive_state(model,names):return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=900-sum(s['elapsed_seconds'] for s in m['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed900second GPU ceiling including smoke')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec=dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h
        for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        assert base.sha256(ROOT/cfg['source_run']/'metadata.json')==m['source_metadata_sha256'] and base.sha256(ROOT/m['weights'])==m['weights_sha256']
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json');images=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        outputs=run/f'{stage}_outputs';outputs.mkdir(exist_ok=False)
        with (run/f'{stage}_conditions.jsonl').open('x') as stream:
            for task in tasks:
                keys=task['image_keys'] if stage=='full' else task['image_keys'][:25];xs=[]
                for key in keys:
                    im=images[key];assert base.sha256(im['path'])==im['sha256']
                    with Image.open(im['path']) as image:xs.append(transform(image.convert('RGB')))
                x=torch.stack(xs).cuda();y=torch.arange(5,device='cuda').repeat_interleave(5);r=task['cached'];assert base.sha256(r['adapters'])==r['adapters_sha256']
                archived=torch.load(r['adapters'],map_location='cpu',weights_only=True);stock=None
                conditions=['stock','joint','prefix','tail'] if stage=='smoke' else cfg['conditions']+(['joint'] if task['episode_id']==0 and task['dataset'] in ('CropDiseases','ChestX') else [])
                for condition in conditions:
                    begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
                    with (run/f'{stage}_{task["task_id"]}_{condition}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        model,params,initial,names=new_model(task,state)
                    assert state_hash(initial,names)==r['initial_adapters_sha256']
                    for n in names:torch.testing.assert_close(initial[n],archived['initial'][n],atol=0,rtol=0)
                    seed=task['optimizer_seed'];steps=4 if stage=='smoke' else 100;pause=2 if stage=='smoke' else 20
                    if condition=='stock':
                        trace=base.train_support(model,params,x[:25],y,'joint',steps,seed);stock=adaptive_state(model,names)
                    else:trace=train(model,params,x[:25],y,condition,steps,seed,pause)
                    trained=adaptive_state(model,names)
                    frozen_exact=all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names);assert frozen_exact
                    if stage=='smoke' and condition=='joint':
                        for n in names:torch.testing.assert_close(trained[n],stock[n],atol=0,rtol=0)
                    if stage=='full' and condition=='joint':
                        for n in names:torch.testing.assert_close(trained[n],archived['trained'][n],atol=0,rtol=0)
                    scores,z=capture(model,params,x,224,10)
                    if stage=='smoke':
                        again,za=capture(model,params,x,224,10);np.testing.assert_array_equal(scores,again);np.testing.assert_array_equal(z,za)
                    if stage=='full' and condition=='joint':
                        with np.load(r['output']) as expected:
                            np.testing.assert_array_equal(scores,expected['native_logits']);np.testing.assert_array_equal(z,expected['adapted_F'])
                    p=outputs/f'{task["task_id"]}_{condition}.npz';np.savez_compressed(p,logits=scores,F=z)
                    ap=p.with_name(p.stem+'_adapters.pt');torch.save(dict(initial={n:initial[n] for n in names},trained=trained),ap)
                    tp=p.with_suffix('.json');write(tp,trace);torch.cuda.synchronize()
                    row=dict(task_id=task['task_id'],dataset=task['dataset'],condition=condition,output=str(p.relative_to(run)),output_sha256=base.sha256(p),adapters=str(ap.relative_to(run)),adapters_sha256=base.sha256(ap),trajectory=str(tp.relative_to(run)),trajectory_sha256=base.sha256(tp),
                             initial_adapters_sha256=state_hash(initial,names),trained_adapters_sha256=state_hash(trained,names),frozen_parameters_exact=frozen_exact,source_initial_tensor_parity=True,query_labels_passed_to_model=False,query_images_used_for_training=False,
                             options=r['options'],steps=steps,pause_steps=pause,initialization_seed=task['initialization_seed'],optimizer_seed=seed,training_support_indices=list(range(25)),seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row['peak_GPU_reserved_bytes']<=5*1024**3
                    stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_fits']+=1;save()
                    del model,params,initial,trained;gc.collect();torch.cuda.empty_cache()
                del x,archived
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,fits=rec['completed_fits'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
