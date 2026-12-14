"""Fixed224/448pixel-information pilot, using existing5shot joint adapters."""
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
from resolution_information import image_views,capture

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def prepare():
    started=time.monotonic();cfg=read(ROOT/'experiments/configs/resolution_information.json');source=ROOT/cfg['source_run']
    old=read(source/'metadata.json');assert read(source/'audit.json')['status']=='passed'
    rows=[json.loads(l) for l in (source/'full_conditions.jsonl').read_text().splitlines()];lookup={r['task_id']:r for r in rows}
    tasks=[t for t in read(source/'tasks.json') if t['episode_id'] in cfg['episode_ids']]
    assert len(tasks)==8;imeta=read(source/'images.json');sizes={}
    for t in tasks:
        t['cached']=lookup[t['task_id']]
        for k in ['output','adapters']:assert base.sha256(Path(t['cached'][k]))==t['cached'][k+'_sha256']
        sizes[t['task_id']]=[]
        for k in t['image_keys']:
            d=imeta[k];p=Path(d['path']);assert base.sha256(p)==d['sha256']
            with Image.open(p) as im:im.verify()
            with Image.open(p) as im:sizes[t['task_id']].append(list(im.size))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_resolution_information');run.mkdir(exist_ok=False)
    files=['scripts/resolution_information.py','scripts/run_resolution_information.py','scripts/summarize_resolution_information.py',
           'scripts/layer_information.py','scripts/run_atha_specificity.py','scripts/compare_adaptation.py',
           'tests/test_resolution_information.py','experiments/configs/resolution_information.json']
    hashes={}
    for name in files:hashes[name]=base.sha256(ROOT/name);shutil.copy2(ROOT/name,run/Path(name).name)
    write(run/'tasks.json',tasks);write(run/'native_image_sizes.json',sizes)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                     ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    meta={'config':cfg,'status':'frozen','source_hashes':hashes,'tasks_sha256':base.sha256(run/'tasks.json'),
          'source_metadata_sha256':base.sha256(source/'metadata.json'),'source_images_sha256':base.sha256(source/'images.json'),
          'weights':old['config']['weights'],'weights_sha256':old['config']['weights_sha256'],
          'source_provenance':old['sources'],'imported_source_sha256':old['imported_source_sha256'],
          'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'stages':{},'failures':[],
          'CPU_prepare_seconds':time.monotonic()-started,'prepare_command':[sys.executable,*sys.argv]}
    write(run/'metadata.json',meta);print(json.dumps({'run':str(run),'CPU_prepare_seconds':meta['CPU_prepare_seconds']}),flush=True)


def execute(run,stage):
    started=time.monotonic();meta=read(run/'metadata.json');cfg=meta['config'];source=ROOT/cfg['source_run']
    assert stage not in meta['stages']
    if stage=='full':assert meta['stages']['smoke']['status']=='completed'
    remaining=600-sum(v['elapsed_seconds'] for v in meta['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed600second GPU budget')
    signal.signal(signal.SIGTERM,timeout);signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,min(120,remaining) if stage=='smoke' else remaining)
    record={'status':'running','completed_tasks':0,'command':[sys.executable,*sys.argv]};meta['stages'][stage]=record
    def save():record['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',meta)
    save()
    try:
        for p,h in meta['source_hashes'].items():assert base.sha256(ROOT/p)==h
        for p,h in meta['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        assert base.sha256(source/'metadata.json')==meta['source_metadata_sha256']
        assert base.sha256(source/'images.json')==meta['source_images_sha256']
        assert base.sha256(ROOT/meta['weights'])==meta['weights_sha256']
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        record.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/meta['weights']),map_location='cpu').state_dict()
        tasks=read(run/'tasks.json');tasks=tasks[:1] if stage=='smoke' else tasks
        imeta=read(source/'images.json');out=run/f'{stage}_outputs';out.mkdir(exist_ok=False)
        with (run/f'{stage}_tasks.jsonl').open('x') as stream:
            for task in tasks:
                begin=time.monotonic();old=task['cached'];torch.cuda.reset_peak_memory_stats()
                for k in ['output','adapters']:assert base.sha256(Path(old[k]))==old[k+'_sha256']
                keys=task['image_keys'][:10] if stage=='smoke' else task['image_keys'];views={k:[] for k in ['native','real448','up448']}
                from data.datamgr import TransformLoader
                imported_transform=TransformLoader(224).get_composed_transform(aug=False)
                for i,k in enumerate(keys):
                    d=imeta[k];assert base.sha256(Path(d['path']))==d['sha256']
                    with Image.open(d['path']) as im:
                        im=im.convert('RGB');v=image_views(im)
                        if i<10:torch.testing.assert_close(v['native'],imported_transform(im),atol=0,rtol=0)
                        for name,t in v.items():views[name].append(t)
                views={k:torch.stack(v) for k,v in views.items()}
                with (run/f'{stage}_{task["task_id"]}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    model,params,initial,names=new_model(task,state)
                    assert state_hash(initial,names)==old['initial_adapters_sha256'];del initial
                    raw={}
                    for name,side,bs in [('native',224,10),('real448',448,2),('up448',448,2)]:
                        logits,z=capture(model,params,views[name],side,bs)
                        raw['frozen_'+name]=z;raw['frozen_logits_'+name]=logits
                    assert model.image_encoder.positional_embedding.shape[0]==197
                    cache=torch.load(old['adapters'],map_location='cpu',weights_only=True)
                    assert state_hash(cache['trained'],names)==old['trained_adapters_sha256']
                    model.train()
                    with torch.no_grad():
                        for name,p in model.named_parameters():
                            if name in cache['trained']:p.copy_(cache['trained'][name])
                    logits,z=capture(model,params,views['native'],224,10)
                    raw['adapted_native']=z;raw['joint_logits']=logits
                with np.load(old['output']) as original:
                    n=len(keys)
                    for key,k in [('adapted_native','adapted_F'),('frozen_native','frozen_F'),('joint_logits','native_logits'),('frozen_logits_native','initial_logits')]:
                        np.testing.assert_array_equal(raw[key],original[k][:n])
                p=out/(task['task_id']+'.npz');np.savez_compressed(p,**raw)
                torch.cuda.synchronize()
                row={'task_id':task['task_id'],'dataset':task['dataset'],'output':str(p.relative_to(run)),
                     'output_sha256':base.sha256(p),'source_adapters_sha256':old['adapters_sha256'],
                     'source_output_sha256':old['output_sha256'],'native_pixel_preprocessing_exact':True,
                     'frozen_and_adapted_native_replay_exact':True,'position_parameter_restored':True,
                     'labels_used_in_encoder_forward':False,'new_fits':0,'seconds':time.monotonic()-begin,
                     'peak_GPU_reserved_bytes':torch.cuda.max_memory_reserved()}
                assert row['peak_GPU_reserved_bytes']<=5*1024**3
                stream.write(json.dumps(row)+'\n');stream.flush();record['completed_tasks']+=1;save()
                print(json.dumps({'stage':stage,'task':task['task_id'],'seconds':row['seconds']}),flush=True)
                del model,params,raw,views,cache
                gc.collect();torch.cuda.empty_cache()
        record['status']='completed';meta['status']=stage+'_completed';save();print(json.dumps({'stage':stage,'status':'completed','seconds':record['elapsed_seconds']}),flush=True)
    except BaseException as e:
        record['status']='failed';meta['status']='failed';meta['failures'].append({'stage':stage,'type':type(e).__name__,'message':str(e)});save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
