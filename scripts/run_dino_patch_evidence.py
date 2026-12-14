"""Bounded extraction and fixed class-local reconstruction diagnosis."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from dino_patch_evidence import evaluate,smoke,summarize
from run_dino_visual_replication import model_hash
ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/dino_patch_evidence.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed DINO localcap{seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)
def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);source=ROOT/cfg['source_run'];old=read(source/'metadata.json');assert old['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    assert sha(ROOT/cfg['weights'])==cfg['weights_sha256'];tasks=[t for t in read(source/'tasks.json') if t['episode_id'] in cfg['episode_ids']];assert len(tasks)==8
    all_images=read(source/'images.json');images={k:all_images[k] for t in tasks for k in t['image_keys']}
    for image in images.values():assert sha(image['path'])==image['sha256']
    parents=[source/p for p in ['metadata.json','audit.json','tasks.json','images.json','summary.json','feature_records.json','score_records.json']]
    for t in tasks:
        tid=t['task_id'];assert sha(t['cached']['output'])==t['cached']['output_sha256'];parents += [Path(t['cached']['output']),source/'features'/f'{tid}.npz',source/'scores'/f'{tid}.npz']
    paths=['scripts/dino_patch_evidence.py','scripts/run_dino_patch_evidence.py','scripts/audit_dino_patch_evidence.py','scripts/run_observer_readout_match.py','scripts/run_dino_visual_replication.py',str(CONFIG.relative_to(ROOT)),'docs/literature/dino_patch_evidence_20261019.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_dino_patch_evidence');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},tasks_sha256=sha(run/'tasks.json'),images_sha256=sha(run/'images.json'),
          source_provenance=old['source_provenance'],imported_source_sha256=old['imported_source_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],new_neural_fits=0))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)
def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
def extract(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='registered';cfg=m['config'];limit(cfg['budget']['GPU_total_seconds']);stage=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['extract']=stage;write(run/'metadata.json',m)
    try:
        check(run,m);assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
        import torch
        import timm
        from safetensors.torch import load_file
        from PIL import Image
        from torchvision.transforms import functional as vf,InterpolationMode
        torch.set_num_threads(2);torch.manual_seed(83556);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        assert timm.__version__=='1.0.22';assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        stage.update(torch=torch.__version__,timm=timm.__version__,python=sys.version,CUDA_build=torch.version.cuda,GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/'extract-pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','--disable-pip-version-check','freeze']));(run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        model=timm.create_model(cfg['model'],pretrained=False);model.load_state_dict(load_file(str(ROOT/cfg['weights'])),strict=True);model.rope.periods=model.rope.periods.to(torch.bfloat16).to(torch.float32);model=model.cuda().eval().requires_grad_(False);assert model.num_prefix_tokens==5
        stage['model_hash_before']=model_hash(model);stage['independent_pool_max_error']=0.;tasks=read(run/'tasks.json');images=read(run/'images.json');records=[];batches=[];checks=[];(run/'features').mkdir();source=ROOT/cfg['source_run']
        def infer(task,keys,verify=False):
            pixels=[]
            for key in keys:
                image=images[key];assert sha(image['path'])==image['sha256']
                with Image.open(image['path']) as im:
                    crop=vf.center_crop(vf.resize(im.convert('RGB'),[257,257],InterpolationMode.BILINEAR),[224,224]);assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()==image['crop224_sha256'];pixels.append(vf.normalize(vf.to_tensor(crop),[.485,.456,.406],[.229,.224,.225]))
            tensors=torch.stack(pixels);p=[];g=[];c=[]
            for off in range(0,len(keys),8):
                b=tensors[off:off+8];gpu=b.cuda()
                with torch.inference_mode():
                    tokens=model.forward_features(gpu);patches=tokens[:,5:];pooled=patches.reshape(len(b),7,2,7,2,768).mean((2,4)).reshape(len(b),49,768)
                    global_feature=torch.nn.functional.normalize(model.forward_head(tokens).float(),dim=-1);cls=torch.nn.functional.normalize(tokens[:,0].float(),dim=-1)
                    if verify:
                        torch.testing.assert_close(model.forward_head(tokens),patches.mean(1),atol=0,rtol=0);torch.testing.assert_close(tokens,model.forward_features(gpu),atol=0,rtol=0)
                        np.testing.assert_allclose(pooled.cpu().numpy().mean(1),patches.cpu().numpy().mean(1),atol=2e-6,rtol=2e-6)
                independent=patches.cpu().numpy().reshape(len(b),7,2,7,2,768).mean(axis=(2,4)).reshape(len(b),49,768);observed=pooled.cpu().numpy()
                np.testing.assert_allclose(observed,independent,atol=1e-5,rtol=1e-6);stage['independent_pool_max_error']=max(stage['independent_pool_max_error'],float(np.max(abs(observed-independent))))
                p.append(observed);g.append(global_feature.cpu().numpy());c.append(cls.cpu().numpy());batches.append(dict(task_id=task['task_id'],image_keys=keys[off:off+8],input_sha256=hashlib.sha256(b.numpy().tobytes()).hexdigest(),smoke=verify))
            return dict(tokens=np.concatenate(p),global_features=np.concatenate(g),cls=np.concatenate(c))
        for ti in [0,2,4,6]:
            task=tasks[ti];out=infer(task,task['image_keys'][:8],True)
            with np.load(source/'features'/f"{task['task_id']}.npz") as old:
                np.testing.assert_array_equal(out['global_features'],old['dino_avg'][:8]);np.testing.assert_array_equal(out['cls'],old['dino'][:8])
            checks.append(dict(task_id=task['task_id'],archived_global_CLS_bit_exact=True))
        write(run/'smoke.json',dict(status='passed',archived_checks=checks,repeat_forward_bit_exact=True,pool_identity=True,math=smoke()))
        for task in tasks:
            out=infer(task,task['image_keys']);tid=task['task_id']
            with np.load(source/'features'/f'{tid}.npz') as old:np.testing.assert_array_equal(out['global_features'],old['dino_avg']);np.testing.assert_array_equal(out['cls'],old['dino'])
            path=run/'features'/f'{tid}.npz';np.savez_compressed(path,**out);records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)));write(run/'feature_records.json',records)
        torch.cuda.synchronize();stage.update(model_hash_after=model_hash(model),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated());assert stage['model_hash_before']==stage['model_hash_after'] and stage['peak_GPU_reserved_bytes']<=5*1024**3
        write(run/'batch_records.json',batches);stage.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='features_completed';write(run/'metadata.json',m);print(json.dumps(stage),flush=True)
    except BaseException as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
def analyze(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='features_completed';cfg=m['config'];limit(cfg['budget']['CPU_analysis_max_seconds']);stage=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['analysis']=stage;write(run/'metadata.json',m)
    try:
        check(run,m);tasks=read(run/'tasks.json');records=read(run/'feature_records.json');rows=[];outputs=[];(run/'scores').mkdir();truth=np.repeat(np.arange(5),15);maximum=0.
        for task,record in zip(tasks,records):
            tid=task['task_id'];assert tid==record['task_id'] and sha(run/record['path'])==record['sha256']
            with np.load(task['cached']['output']) as z:j=z['native_logits'][25:].copy()
            with np.load(ROOT/cfg['source_run']/'scores'/f'{tid}.npz') as old:qwen=old['J_V'][25:].copy();expected=old['J_DINO_avg'][25:].copy()
            with np.load(run/record['path']) as z:scores,extra=evaluate(z['tokens'],z['global_features'],j,qwen)
            error=float(np.max(abs(scores['J_G']-expected)));maximum=max(maximum,error);assert error<1e-9
            pred={k:s.argmax(1) for k,s in scores.items()};path=run/'scores'/f'{tid}.npz';np.savez_compressed(path,**scores,**{'full_'+k:v for k,v in extra.items()});outputs.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
            rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],counts={k:int(sum(p==truth)) for k,p in pred.items()},predictions={k:p.tolist() for k,p in pred.items()}))
        s=summarize(rows,cfg);s.update(status='pending_independent_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=rows,archived_max_error=maximum,new_neural_fits=0);write(run/'score_records.json',outputs);write(run/'summary.json',s);stage.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='completed_pending_audit';write(run/'metadata.json',m);print(json.dumps({k:v for k,v in s.items() if k not in ['config','episodes']}),flush=True)
    except BaseException as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['extract','analysis']);a=p.parse_args()
    if a.prepare:prepare()
    else:(extract if a.stage=='extract' else analyze)(a.run.resolve())
