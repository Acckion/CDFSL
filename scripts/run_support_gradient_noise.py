"""Extract per-image visual LoRA gradients while keeping all target queries sealed."""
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
import torch.nn.functional as F
import compare_adaptation as base
from run_atha_specificity import new_model,state_hash
from source_donor_influence import gradient

ROOT=base.ROOT
CONFIG=ROOT/'experiments/configs/support_gradient_noise.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited' and read(parent/'audit.json')['status']=='passed'
    tasks=read(parent/'tasks.json');lookup={r['task_id']:r for r in rows(parent/'full_tasks.jsonl')};images=read(parent/'images.json');selected={}
    assert len(tasks)==8
    for t in tasks:
        old=lookup[t['task_id']];assert base.sha256(parent/old['output'])==old['output_sha256']
        t['parent_gradient']=dict(output=str(parent/old['output']),output_sha256=old['output_sha256'],visual_parameter_names=old['visual_parameter_names'],visual_parameter_shapes=old['visual_parameter_shapes'])
        for key in t['support_keys'][:25]:
            item=images[key];assert base.sha256(item['path'])==item['sha256']
            with Image.open(item['path']) as image:image.verify()
            selected[key]=item
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_gradient_noise');run.mkdir()
    files=['scripts/support_gradient_noise.py','scripts/run_support_gradient_noise.py','scripts/audit_support_gradient_noise.py','scripts/source_donor_influence.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py',str(CONFIG.relative_to(ROOT)),'docs/literature/support_gradient_noise_20261019.json'];hashes={}
    for p in files:hashes[p]=base.sha256(ROOT/p);shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',selected)
    for name,cmd in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git.diff',['git','diff','--no-ext-diff','HEAD']),('git-status.txt',['git','status','--short'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=hashes,tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),parent_metadata_sha256=base.sha256(parent/'metadata.json'),parent_audit_sha256=base.sha256(parent/'audit.json'),
           source_provenance=pm['source_provenance'],imported_source_sha256=pm['imported_source_sha256'],weights=pm['weights'],weights_sha256=pm['weights_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-begin,
           stages={},failures=[],original_query_observations_used=False,new_neural_fits=0)
    assert m['CPU_prepare_seconds']<=90;write(run/'metadata.json',m);print(run,flush=True)


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=cfg['budget']['GPU_total_seconds_including_smoke']-sum(s['elapsed_seconds'] for s in m['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed600secondGPUtotalcapincludingsmoke')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h==base.sha256(run/Path(p).name)
        for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        assert base.sha256(ROOT/m['weights'])==m['weights_sha256'];clip_state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json')[:1] if stage=='smoke' else read(run/'tasks.json');images=read(run/'images.json');out=run/(stage+'_outputs');out.mkdir()
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for t in tasks:
                begin=time.monotonic();torch.cuda.reset_peak_memory_stats();xs=[]
                for key in t['support_keys'][:25]:
                    item=images[key];assert base.sha256(item['path'])==item['sha256']
                    with Image.open(item['path']) as image:xs.append(transform(image.convert('RGB')))
                x=torch.stack(xs).cuda();old=t['cached'];assert base.sha256(old['adapters'])==old['adapters_sha256'];archive=torch.load(old['adapters'],map_location='cpu',weights_only=True)
                with (run/(stage+'_'+t['task_id']+'.log')).open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(t,clip_state)
                assert state_hash(initial,names)==old['initial_adapters_sha256']
                with torch.no_grad():
                    for n,p in model.named_parameters():
                        if n in names:p.copy_(archive['trained'][n])
                native=base.predict(model,params,torch.cat([x,x[20:25]]),10).numpy()[:25]
                with np.load(old['output']) as z:np.testing.assert_array_equal(native,z['native_logits'][:25])
                model.train();base.restore(model,initial)
                with torch.no_grad():
                    for n,p in model.named_parameters():
                        if n in names:p.copy_(archive['trained'][n])
                model.float();model.dtype=torch.float32;model.text_encoder.dtype=torch.float32;model.requires_grad_(False)
                for module in model.modules():module.training=False
                lora=[v for v in model.image_encoder.modules() if hasattr(v,'w_lora_A')];assert len(lora)==36 and all(not v.merged for v in lora)
                named=[(n,p) for n,p in model.named_parameters() if n.startswith('image_encoder.') and 'lora_' in n];assert len(named)==72
                assert [n for n,_ in named]==t['parent_gradient']['visual_parameter_names']
                for _,p in named:p.requires_grad_(True)
                before={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
                with torch.no_grad():
                    params.aux_container={};text=F.normalize(model.text_encoder(model.prompt_learner(),model.tokenized_prompts,params=params).float(),dim=1).cpu().numpy()
                gp=t['parent_gradient'];assert base.sha256(gp['output'])==gp['output_sha256']
                with np.load(gp['output']) as z:
                    np.testing.assert_array_equal(text,z['fixed_target_text']);parent_mean=z['gradient_target_self'].copy()
                count=5 if stage=='smoke' else 25;y=np.repeat(np.arange(5),5)[:count];individual=[]
                for i in range(count):individual.append(gradient(model,params,x[i:i+1],text,y[i:i+1],named).astype('float32'))
                individual=np.stack(individual);mean=individual.astype('float64').mean(0)
                if stage=='smoke':reference=gradient(model,params,x[:count],text,y,named)
                else:reference=parent_mean
                error=float(np.linalg.norm(mean-reference)/np.linalg.norm(reference));assert error<.001
                assert all(torch.equal(p.detach().cpu(),before[n]) for n,p in model.named_parameters()) and all(p.grad is None for _,p in named)
                path=out/(t['task_id']+'.npz');np.savez_compressed(path,individual_gradients=individual,labels=y,fixed_text=text,mean_gradient=mean)
                row=dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],output=str(path.relative_to(run)),output_sha256=base.sha256(path),
                         parameter_names=[n for n,_ in named],parameter_shapes=[list(p.shape) for _,p in named],relative_mean_gradient_error=error,
                         native_support_replay_bitexact=True,parameters_unchanged=True,no_assigned_gradients=True,original_query_observations_used=False,
                         seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_tasks']+=1;save()
                del model,params,initial,before,individual,mean,reference,x,archive;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=rec['completed_tasks'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
