"""Read-only frozen CLIP evidence for omission analysis; no new fits."""
import argparse
import contextlib
import copy
from datetime import datetime,timezone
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
import torch.nn.functional as F
import compare_adaptation as base

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return base.sha256(p)
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]


def prepare():
    start=time.monotonic();cfg=read(ROOT/'experiments/configs/support_reference_replication.json')
    a=read(ROOT/cfg['stage_A_result']);assert a['continue_gate_met']
    c=read(ROOT/cfg['confirmation_result']);assert c['audit']['status']=='passed'
    source=ROOT/cfg['confirmation_run'];old=read(source/'metadata.json');tasks=read(source/'tasks.json');allrows=rows(source/'full_conditions.jsonl')
    for t in tasks:
        t['baseline_row']=next(r for r in allrows if r['task_id']==t['task_id'] and r['condition']=='full_0')
        t['subset_rows']=[next(r for r in allrows if r['task_id']==t['task_id'] and r['condition']==f'subset_{i}') for i in range(3)]
    assert len(tasks)==8 and sha(ROOT/cfg['weights'])==cfg['weights_sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_reference_replication');run.mkdir(exist_ok=False)
    hashes={}
    for f in ['scripts/extract_support_reference_replication.py','scripts/analyze_support_reference_omission.py','scripts/compare_adaptation.py','experiments/configs/support_reference_replication.json']:
        hashes[f]=sha(ROOT/f);shutil.copy2(ROOT/f,run/Path(f).name)
    write(run/'tasks.json',tasks);shutil.copy2(source/'images.json',run/'images.json')
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    m={'status':'frozen','config':cfg,'source_hashes':hashes,'tasks_sha256':sha(run/'tasks.json'),'images_sha256':sha(run/'images.json'),
       'stage_A_result_sha256':sha(ROOT/cfg['stage_A_result']),'confirmation_result_sha256':sha(ROOT/cfg['confirmation_result']),
       'source_metadata_sha256':sha(source/'metadata.json'),'source_provenance':old['sources'],
       'imported_source_sha256':old['imported_source_sha256'],'git_commit':old['git_commit'],
       'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'stages':{},'failures':[],
       'CPU_prepare_seconds':time.monotonic()-start,'prepare_command':[sys.executable,*sys.argv]}
    write(run/'metadata.json',m);print(str(run),flush=True)


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];source=ROOT/cfg['confirmation_run'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=180-sum(s['elapsed_seconds'] for s in m['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed180second GPU ceiling')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec={'status':'running','completed_tasks':0,'command':[sys.executable,*sys.argv]};m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h
        for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
        assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/cfg['weights']),map_location='cpu').state_dict()
        from clip.model import build_model
        from coop_lora_trainer import CustomCLIP
        from loralib.utils import apply_lora
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json');imeta=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in cfg['datasets']]
        out=run/f'{stage}_outputs';out.mkdir(exist_ok=False)
        with (run/f'{stage}_tasks.jsonl').open('x') as stream:
            for t in tasks:
                begin=time.monotonic();torch.cuda.reset_peak_memory_stats();keys=t['image_keys'][:5] if stage=='smoke' else t['image_keys'];xs=[]
                for k in keys:
                    im=imeta[k];assert sha(im['path'])==im['sha256']
                    with Image.open(im['path']) as image:xs.append(transform(image.convert('RGB')))
                x=torch.stack(xs).cuda();row=t['baseline_row'];assert sha(source/row['adapters'])==row['adapters_sha256']
                adapters=torch.load(source/row['adapters'],map_location='cpu',weights_only=True);base.set_seed(t['episode_id']);params=base.baseline_options(5)
                with (run/f"{stage}_{t['task_id']}.log").open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    backbone=build_model(copy.deepcopy(state));apply_lora(params,backbone)
                    model=CustomCLIP(params,t['class_names'],backbone,params).cuda().train().requires_grad_(False)
                names={n for n,p in model.named_parameters() if base.adaptation_group(n) is not None};assert names==set(adapters['initial'])
                current=dict(model.named_parameters())
                for n in names:
                    torch.testing.assert_close(current[n].detach().cpu(),adapters['initial'][n],atol=0,rtol=0)
                    if n.endswith('lora_B'):assert not torch.count_nonzero(current[n])
                features=[]
                def hook(_m,_i,output):features.append(F.normalize(output.detach().float(),dim=-1).cpu().numpy())
                handle=model.image_encoder.register_forward_hook(hook)
                try:scores=base.predict(model,params,x,cfg['budget']['batch']).numpy()
                finally:handle.remove()
                z=np.concatenate(features);assert z.shape==(len(keys),512)
                np.testing.assert_allclose(np.linalg.norm(z,axis=1),1,atol=2e-6,rtol=0)
                if stage=='smoke':
                    np.testing.assert_array_equal(scores,base.predict(model,params,x,cfg['budget']['batch']).numpy())
                    features=[];handle=model.image_encoder.register_forward_hook(hook)
                    try:again=base.predict(model,params,x,cfg['budget']['batch']).numpy()
                    finally:handle.remove()
                    np.testing.assert_array_equal(np.concatenate(features),z);np.testing.assert_array_equal(again,scores)
                p=out/(t['task_id']+'.npz');np.savez_compressed(p,frozen_F=z,initial_logits=scores)
                torch.cuda.synchronize();record={'task_id':t['task_id'],'dataset':t['dataset'],'output':str(p.relative_to(run)),
                    'output_sha256':sha(p),'initial_adapter_tensor_parity':True,'zero_effective_LoRA':True,'frozen':True,
                    'query_labels_passed_to_model':False,'new_fits':0,'peak_GPU_reserved_bytes':torch.cuda.max_memory_reserved(),'seconds':time.monotonic()-begin}
                assert record['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(record)+'\n');stream.flush();rec['completed_tasks']+=1;save()
                del model,backbone,current,adapters,x;torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps({'stage':stage,'status':'completed','tasks':rec['completed_tasks'],'seconds':rec['elapsed_seconds']}),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append({'stage':stage,'type':type(e).__name__,'message':str(e)});save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
