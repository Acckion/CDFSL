"""Run three fixed published-direction controls on eight development tasks."""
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
from PIL import Image
import torch
from run_kd_readout_replication import ROOT, read, write, sha, timer
from run_kd_normalization_intervention import check
from run_kd_image_binding import pack_attention_tensor, unpack_attention_tensor
from run_atha_specificity import new_model, state_hash
from resolution_information import capture
from support_negative_class_distillation import train as original_train
from conditional_transfer_execution import train

CONFIG = ROOT/'experiments/configs/conditional_transfer_execution.json'


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def prepare():
    started = time.monotonic()
    timer(240)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    cfg = read(CONFIG)
    source, raw = ROOT/cfg['source_run'], ROOT/cfg['raw_run']
    sm, rm = read(source/'metadata.json'), read(raw/'metadata.json')
    for path, meta in [(source,sm),(raw,rm)]:
        assert meta['status'] == 'completed_audited'
        assert sha(path/'audit.json') == meta['audit_sha256']
        assert read(path/'audit.json')['status'] == 'passed'
    tasks = [t for t in read(raw/'tasks.json') if t['episode_id'] in cfg['episode_ids']]
    assert len(tasks) == 8
    images0 = read(raw/'images.json')
    images = {key:images0[key] for t in tasks for key in t['image_keys']}
    for obj in images.values():
        assert sha(obj['path']) == obj['sha256']
        with Image.open(obj['path']) as im:
            im.verify()
        with Image.open(obj['path']) as im:
            im.convert('RGB').load()
    archive = read(raw/'archived_conditions.json')
    raw_rows = {(r['task_id'],r['condition']):r for r in rows(raw/'full_conditions.jsonl')}
    targets0 = np.load(raw/'teacher_targets.npz')
    targets, archived = {}, {}
    parents = [p/f for p in [source,raw] for f in ['metadata.json','audit.json','tasks.json']]
    parents += [raw/f for f in ['images.json','teacher_targets.npz','archived_conditions.json','full_conditions.jsonl']]
    for t in tasks:
        tid = t['task_id']
        assert len(t['image_keys']) == len(set(t['image_keys'])) == 100
        for name in ['output','adapters']:
            p = Path(t['cached'][name])
            assert sha(p) == t['cached'][name+'_sha256']
            parents.append(p)
        for c in cfg['conditions']:
            targets[tid+'__'+c] = targets0[tid+'__RAW_full'].copy()
        targets[tid+'__NORM_full'] = targets0[tid+'__NORM_full'].copy()
        archived[tid+'__NORM_full'] = archive[tid+'__NORM_full']
        for c in ['NORM_full','RAW_full','RAW_flat']:
            row = archived[tid+'__NORM_full'] if c == 'NORM_full' else raw_rows[tid,c]
            path = source if c == 'NORM_full' else raw
            for name in ['output','adapters']:
                assert sha(path/row[name]) == row[name+'_sha256']
                parents.append(path/row[name])
            archived[tid+'__'+c] = dict(row, run=str(path))
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_conditional_transfer_execution')
    run.mkdir()
    sources = ['scripts/run_conditional_transfer_execution.py','scripts/conditional_transfer_execution.py',
        'scripts/audit_conditional_transfer_execution.py','scripts/run_kd_normalization_intervention.py',
        'scripts/run_kd_readout_replication.py','scripts/run_kd_image_binding.py',
        'scripts/run_atha_specificity.py','scripts/support_negative_class_distillation.py',
        'scripts/compare_adaptation.py','scripts/resolution_information.py','scripts/layer_information.py',
        str(CONFIG.relative_to(ROOT)), 'docs/literature/conditional_transfer_execution_20261021.json','docs/EXPERIMENT_RULES.md']
    for p in sources:
        dst = run/'source'/p
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/p,dst)
    for file,obj in [('tasks.json',tasks),('images.json',images),('archived_conditions.json',archived)]:
        write(run/file,obj)
    np.savez_compressed(run/'teacher_targets.npz',**targets)
    for file,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                     ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/file).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m = dict(status='registered',config=cfg, source_hashes={p:sha(ROOT/p) for p in sources},
        parent_hashes={str(p):sha(p) for p in parents},
        artifact_hashes={p:sha(run/p) for p in ['tasks.json','images.json','archived_conditions.json','teacher_targets.npz']},
        weights=rm['weights'],weights_sha256=rm['weights_sha256'],source_provenance=rm['source_provenance'],
        imported_source_sha256=rm['imported_source_sha256'],teacher_model_revision=rm['teacher_model_revision'],
        teacher_model_manifest_sha256=rm['teacher_model_manifest_sha256'],teacher_parameter_hash=rm['teacher_parameter_hash'],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,torch=torch.__version__,numpy=np.__version__,CUDA_build=torch.version.cuda,
        command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-started,
        stages={},failures=[],GPU_seconds=0)
    write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status=m['status'],CPU_prepare_seconds=m['CPU_prepare_seconds'])),flush=True)


def execute(run, stage):
    m = read(run/'metadata.json')
    cfg = m['config']
    assert read(run/'preflight.json')['status'] == 'passed'
    assert stage not in m['stages']
    if stage != 'smoke':
        assert m['stages']['smoke']['status'] == 'completed'
    if stage == 'full':
        assert m['stages']['replay']['status'] == 'completed'
    left = cfg['budget']['GPU_total_seconds_including_smoke'] - sum(r['elapsed_seconds'] for r in m['stages'].values())
    assert left > 0
    assert os.environ['CUDA_VISIBLE_DEVICES'] == str(cfg['budget']['physical_GPU'])
    assert os.environ['PYTORCH_CUDA_ALLOC_CONF'] == cfg['budget']['CUDA_allocator']
    timer(left)
    started = time.monotonic()
    record = dict(status='running',completed_fits=0,command=[sys.executable,*sys.argv])
    m['stages'][stage] = record
    def save():
        record['elapsed_seconds'] = time.monotonic()-started
        m['GPU_seconds'] = sum(r['elapsed_seconds'] for r in m['stages'].values())
        write(run/'metadata.json',m)
    save()
    try:
        check(run,m)
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_ = torch.cuda.mem_get_info()
        assert free >= cfg['budget']['minimum_free_GiB']*1024**3
        record.update(GPU_name=torch.cuda.get_device_name(),initial_free_bytes=free,
            environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','PYTORCH_CUDA_ALLOC_CONF','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state = torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform = TransformLoader(224).get_composed_transform(aug=False)
        record['preprocessing'] = repr(transform)
        tasks,images = read(run/'tasks.json'),read(run/'images.json')
        if stage in ['smoke','replay']:
            tasks = [next(t for t in tasks if t['dataset'] == d) for d in ['CropDiseases','ChestX']]
        targets = np.load(run/'teacher_targets.npz')
        archive = read(run/'archived_conditions.json')
        out = run/(stage+'_outputs')
        out.mkdir()
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor,unpack_attention_tensor), (run/(stage+'_conditions.jsonl')).open('x') as stream:
            for t in tasks:
                xx=[]
                for key in t['image_keys'][:25] if stage=='smoke' else t['image_keys']:
                    item=images[key]
                    assert sha(item['path']) == item['sha256']
                    with Image.open(item['path']) as im:
                        xx.append(transform(im.convert('RGB')))
                x=torch.stack(xx).cuda()
                y=torch.arange(5,device='cuda').repeat_interleave(5)
                old_initial=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True)['initial']
                arms=['NORM_full'] if stage=='replay' else cfg['conditions']
                for c in arms:
                    begin=time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    with (run/f'{stage}_{t["task_id"]}_{c}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        model,params,initial,names=new_model(t,state)
                    assert len(names)==145 and state_hash(initial,names)==t['cached']['initial_adapters_sha256']
                    for name in names:
                        torch.testing.assert_close(initial[name],old_initial[name],atol=0,rtol=0)
                    initial_logits,_=capture(model,params,x[:25],224,10)
                    steps=cfg['budget']['smoke_steps'] if stage=='smoke' else 100
                    if c=='NORM_full':
                        trace=original_train(model,params,x[:25],y,targets[t['task_id']+'__'+c],steps,t['optimizer_seed'])
                    else:
                        trace=train(model,params,x[:25],y,targets[t['task_id']+'__'+c],steps,t['optimizer_seed'],c)
                    trained={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
                    assert all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                    logits,features=capture(model,params,x,224,10)
                    if stage=='smoke':
                        z,f=capture(model,params,x,224,10)
                        np.testing.assert_array_equal(logits,z)
                        np.testing.assert_array_equal(features,f)
                    if stage=='replay':
                        row=archive[t['task_id']+'__NORM_full']
                        old=torch.load(Path(row['run'])/row['adapters'],map_location='cpu',weights_only=True)
                        for name in names:
                            torch.testing.assert_close(trained[name],old['trained'][name],atol=0,rtol=0)
                        with np.load(Path(row['run'])/row['output']) as z:
                            np.testing.assert_array_equal(logits,z['logits'])
                            np.testing.assert_array_equal(features,z['F'])
                    path=out/f'{t["task_id"]}_{c}.npz'
                    np.savez_compressed(path,logits=logits,F=features,initial_support_logits=initial_logits)
                    ap=path.with_name(path.stem+'_adapters.pt')
                    torch.save(dict(initial={n:initial[n] for n in names},trained=trained),ap)
                    tracepath=path.with_suffix('.json')
                    write(tracepath,trace)
                    torch.cuda.synchronize()
                    row=dict(task_id=t['task_id'],dataset=t['dataset'],condition=c,steps=steps,
                        output=str(path.relative_to(run)),output_sha256=sha(path),
                        adapters=str(ap.relative_to(run)),adapters_sha256=sha(ap),
                        trajectory=str(tracepath.relative_to(run)),trajectory_sha256=sha(tracepath),
                        initial_adapters_sha256=state_hash(initial,names),trained_adapters_sha256=state_hash(trained,names),
                        frozen_parameters_exact=True,initialization_seed=t['initialization_seed'],optimizer_seed=t['optimizer_seed'],
                        training_support_indices=list(range(25)),query_labels_passed_to_model=False,
                        query_images_used_for_training=False,teacher_model_at_query_inference=False,
                        peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-begin,
                        options=t['cached']['options'])
                    assert row['peak_GPU_reserved_bytes']<=cfg['budget']['GPU_memory_GiB']*1024**3
                    stream.write(json.dumps(row)+'\n');stream.flush()
                    record['completed_fits']+=1
                    save()
                    if stage!='full' or record['completed_fits']%6==0:
                        print(json.dumps(dict(stage=stage,completed_fits=record['completed_fits'],elapsed_seconds=record['elapsed_seconds'])),flush=True)
                    del model,params,initial,trained
                    gc.collect();torch.cuda.empty_cache()
                del x
        record['status']='completed';m['status']=stage+'_completed';save()
        print(json.dumps(dict(stage=stage,status='completed',completed_fits=record['completed_fits'],elapsed_seconds=record['elapsed_seconds'])),flush=True)
    except BaseException as err:
        record['status']='failed';m['status']='technical_failure'
        m['failures'].append(dict(stage=stage,type=type(err).__name__,message=str(err)))
        save()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--run',type=Path)
    p.add_argument('--stage',choices=['smoke','replay','full'])
    a=p.parse_args()
    prepare() if a.prepare else execute(a.run.resolve(),a.stage)
