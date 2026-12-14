"""Immutable cached-model diagnostic, with a10minute GPU budget and no fitting."""
import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone

import numpy as np
import torch
from PIL import Image
import compare_adaptation as base
from run_atha_specificity import new_model,state_hash
from atha_specificity import TIRController
from functional_transport import run_paths

ROOT=base.ROOT


def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def prepare():
    started=time.monotonic();cfg=read(ROOT/'experiments/configs/functional_transport.json')
    source=ROOT/cfg['source_run'];old=read(source/'metadata.json')
    assert read(source/'stage_A_audit.json')['status']=='passed'
    assert not read(source/'stage_A_results.json')['continue_gate_met']
    rows=[json.loads(s) for s in (source/'A_conditions.jsonl').read_text().splitlines()]
    rows={r['task_id']:r for r in rows if r['condition']=='full'}
    tasks=[t for t in read(source/'tasks.json') if t['stage']=='A']
    for t in tasks:
        t['cached']=rows[t['task_id']]
        for key in ['prefix','adapters','output']:
            assert base.sha256(source/t['cached'][key])==t['cached'][key+'_sha256']
    for name,h in old['imported_source_sha256'].items():
        assert base.sha256(ROOT/'clip_baseline'/name)==h
    assert base.sha256(ROOT/old['config']['weights'])==old['config']['weights_sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_functional_transport')
    run.mkdir(exist_ok=False)
    files=['scripts/functional_transport.py','scripts/run_functional_transport.py',
           'scripts/summarize_functional_transport.py','scripts/atha_specificity.py',
           'scripts/run_atha_specificity.py','scripts/compare_adaptation.py',
           'tests/test_functional_transport.py','experiments/configs/functional_transport.json']
    hashes={}
    for f in files:
        hashes[f]=base.sha256(ROOT/f);shutil.copy2(ROOT/f,run/Path(f).name)
    write(run/'tasks.json',tasks)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                     ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    meta={'status':'frozen','config':cfg,'source_hashes':hashes,'source_run_metadata_sha256':base.sha256(source/'metadata.json'),
          'source_conditions_sha256':base.sha256(source/'A_conditions.jsonl'),
          'tasks_sha256':base.sha256(run/'tasks.json'),'source_provenance':old['sources'],
          'imported_source_sha256':old['imported_source_sha256'],'weights':old['config']['weights'],
          'weights_sha256':old['config']['weights_sha256'],'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'stages':{},'failures':[],
          'prepare_command':[sys.executable,*sys.argv],'CPU_prepare_seconds':time.monotonic()-started}
    meta['prior_attempts']=[]
    for name in cfg.get('prior_attempts',[]):
        pm=read(ROOT/name/'metadata.json')
        meta['prior_attempts'].append({'run':name,'metadata_sha256':base.sha256(ROOT/name/'metadata.json'),
                                       'GPU_seconds':sum(s['elapsed_seconds'] for s in pm['stages'].values()),
                                       'CPU_prepare_seconds':pm['CPU_prepare_seconds'],'failures':pm['failures']})
    write(run/'metadata.json',meta);print(json.dumps({'run':str(run),'CPU_prepare_seconds':meta['CPU_prepare_seconds']}),flush=True)


def restore(task,state,source):
    model,params,initial,names=new_model(task,state)
    old=task['cached'];assert state_hash(initial,names)==old['initial_adapters_sha256']
    cache=torch.load(source/old['adapters'],map_location='cpu',weights_only=True)
    assert state_hash(cache['trained'],names)==old['trained_adapters_sha256']
    with torch.no_grad():
        for name,p in model.named_parameters():
            if name in cache['trained']:p.copy_(cache['trained'][name])
    del initial,cache
    model.eval()
    return model,params


def execute(run,stage):
    started=time.monotonic();meta=read(run/'metadata.json');cfg=meta['config'];source=ROOT/cfg['source_run']
    assert stage not in meta['stages']
    if stage=='full':assert meta['stages']['smoke']['status']=='completed'
    remaining=600-sum(s['elapsed_seconds'] for s in meta['stages'].values())-sum(p['GPU_seconds'] for p in meta['prior_attempts'])
    assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed600second GPU budget')
    signal.signal(signal.SIGTERM,timeout);signal.signal(signal.SIGALRM,timeout)
    signal.setitimer(signal.ITIMER_REAL,min(remaining,120) if stage=='smoke' else remaining)
    record={'status':'running','completed_tasks':0,'command':[sys.executable,*sys.argv]};meta['stages'][stage]=record
    def save():
        record['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',meta)
    save()
    try:
        for p,h in meta['source_hashes'].items():assert base.sha256(ROOT/p)==h
        assert base.sha256(run/'tasks.json')==meta['tasks_sha256']
        for p,h in meta['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        assert base.sha256(source/'metadata.json')==meta['source_run_metadata_sha256']
        assert base.sha256(ROOT/meta['weights'])==meta['weights_sha256']
        assert torch.cuda.is_available()
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        record.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,
                      CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/meta['weights']),map_location='cpu').state_dict()
        tasks=read(run/'tasks.json');tasks=tasks[:1] if stage=='smoke' else tasks
        out=run/f'{stage}_outputs';out.mkdir(exist_ok=False)
        with (run/f'{stage}_tasks.jsonl').open('x') as stream:
            for task in tasks:
                begin=time.monotonic();old=task['cached'];torch.cuda.reset_peak_memory_stats()
                for key in ['prefix','adapters','output']:
                    assert base.sha256(source/old[key])==old[key+'_sha256']
                with np.load(source/old['prefix']) as d:captured={k:d[k] for k in d.files if k in ['prefix','sum','weights_full','text','high_mask','low_mask','random_masks']}
                if stage=='smoke':
                    for k in ['prefix']:captured[k]=captured[k][:,:10]
                    for k in ['sum','weights_full','high_mask','low_mask']:captured[k]=captured[k][:10]
                    captured['random_masks']=captured['random_masks'][:,:10]
                with (run/f'{stage}_{task["task_id"]}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    model,params=restore(task,state,source)
                    if stage=='smoke':
                        from data.datamgr import TransformLoader
                        transform=TransformLoader(224).get_composed_transform(aug=False)
                        image_meta=read(source/'images.json');tensors=[]
                        for key in task['image_keys'][:10]:
                            item=image_meta[key];assert base.sha256(Path(item['path']))==item['sha256']
                            with Image.open(item['path']) as im:tensors.append(transform(im.convert('RGB')))
                        images=torch.stack(tensors).cuda();controller=TIRController(model,capture=True)
                        live=base.predict(model,params,images,10).numpy();cap=controller.captured();controller.close()
                        np.testing.assert_array_equal(cap['prefix'],captured['prefix'])
                        np.testing.assert_array_equal(cap['weights_full'],captured['weights_full'])
                        del images,controller,cap
                        record.update(real_image_decode_and_prefix_replay=True)
                    scores,trace=run_paths(model,params,captured,cfg['CLS_attention_update_fraction'],cfg['batch_size'])
                with np.load(source/old['output']) as prev:
                    n=len(scores['full'])
                    np.testing.assert_array_equal(scores['full'],prev['full'][:n])
                    np.testing.assert_array_equal(scores['base'],prev['no_amplify'][:n])
                max_mass_error=0.
                for group in cfg['value_groups']:
                    valid=trace['valid_'+group]>0
                    err=np.abs(trace['realized_'+group][valid]-trace['target_'+group][valid])/trace['target_'+group][valid]
                    max_mass_error=max(max_mass_error,float(err.max(initial=0)))
                assert max_mass_error<.005
                p=out/(task['task_id']+'.npz');np.savez_compressed(p,**scores)
                q=out/(task['task_id']+'_trace.npz');np.savez_compressed(q,**trace)
                torch.cuda.synchronize()
                row={'task_id':task['task_id'],'dataset':task['dataset'],'output':str(p.relative_to(run)),
                     'output_sha256':base.sha256(p),'trace':str(q.relative_to(run)),'trace_sha256':base.sha256(q),
                     'source_prefix_sha256':old['prefix_sha256'],'source_adapters_sha256':old['adapters_sha256'],
                     'source_score_replay_exact':True,'native_manual_replay_exact':True,'zero_intervention_exact':True,
                     'max_delivered_mass_relative_error':max_mass_error,'trained_new_parameters':False,
                     'labels_passed_to_model':False,'seconds':time.monotonic()-begin,
                     'peak_GPU_reserved_bytes':torch.cuda.max_memory_reserved()}
                assert row['peak_GPU_reserved_bytes']<=5*1024**3
                stream.write(json.dumps(row)+'\n');stream.flush();record['completed_tasks']+=1;save()
                print(json.dumps({'stage':stage,'task':task['task_id'],'seconds':row['seconds']}),flush=True)
                del model,params,scores,trace,captured
                gc.collect();torch.cuda.empty_cache()
        record['status']='completed';meta['status']=stage+'_completed';save()
        print(json.dumps({'stage':stage,'status':'completed','seconds':record['elapsed_seconds']}),flush=True)
    except BaseException as e:
        record['status']='failed';meta['status']='failed';meta['failures'].append({'stage':stage,'type':type(e).__name__,'message':str(e)});save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
