"""Bounded fixed DINO feature replication; imported adaptation remains cached."""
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
from run_observer_readout_match import evaluate as pilot_evaluate,smoke
ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/dino_visual_replication.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def timer(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed cap {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)
def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_max_seconds']);q=ROOT/cfg['qwen_run'];pilot=ROOT/cfg['pilot_run'];d=ROOT/cfg['dino_run']
    assert read(pilot/'metadata.json')['status']==read(q/'metadata.json')['status']=='completed_audited';assert read(pilot/'audit.json')['status']==read(q/'audit.json')['status']=='passed'
    assert read(pilot/'summary.json')['generic_observer_gate_passed'];assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
    tasks=read(q/'tasks.json');assert len(tasks)==80;images=read(q/'images.json')
    for t in tasks:assert sha(t['cached']['output'])==t['cached']['output_sha256']
    for image in images.values():assert sha(image['path'])==image['sha256']
    parents=[p/f for p,files in [(q,['metadata.json','audit.json','tasks.json','images.json','summary.json','feature_records.json']),
             (d,['metadata.json','audit.json','tasks.json','full_tasks.jsonl']), (pilot,['metadata.json','audit.json','summary.json'])] for f in files]
    for t in tasks:
        tid=t['task_id'];parents += [q/'features'/f'{tid}.npz',q/'scores'/f'{tid}.npz']
        if t['episode_id'] in cfg['descriptive_episode_ids']:parents += [d/'full_outputs'/f'{tid}.npz',pilot/'outputs'/f'{tid}.npz']
    paths=['scripts/run_dino_visual_replication.py','scripts/audit_dino_visual_replication.py','scripts/run_observer_readout_match.py','scripts/audit_observer_readout_match.py',str(CONFIG.relative_to(ROOT)),
           'docs/literature/observer_identity_20261019.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_dino_visual_replication');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    qm=read(q/'metadata.json')
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},tasks_sha256=sha(run/'tasks.json'),images_sha256=sha(run/'images.json'),
          source_provenance=qm['source_provenance'],imported_source_sha256=qm['imported_source_sha256'],Qwen_manifest_sha256=qm['model_manifest_sha256'],
          git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],new_neural_fits=0))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)
def checked_sources(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
def model_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().contiguous().reshape(-1).view(__import__('torch').uint8).numpy().tobytes())
    h.update(model.rope.periods.detach().cpu().contiguous().numpy().tobytes());return h.hexdigest()
def extract(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='registered';cfg=m['config'];timer(cfg['budget']['GPU_total_seconds']);stage=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['extract']=stage;write(run/'metadata.json',m)
    try:
        checked_sources(run,m);assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
        import torch
        import timm
        from safetensors.torch import load_file
        from PIL import Image
        from torchvision.transforms import functional as vf,InterpolationMode
        torch.set_num_threads(2);torch.manual_seed(83536);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        assert timm.__version__=='1.0.22';assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        stage.update(torch=torch.__version__,timm=timm.__version__,python=sys.version,CUDA_build=torch.version.cuda,GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/'extract_pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','--disable-pip-version-check','freeze']));(run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        model=timm.create_model(cfg['model'],pretrained=False);model.load_state_dict(load_file(str(ROOT/cfg['weights'])),strict=True)
        model.rope.periods=model.rope.periods.to(torch.bfloat16).to(torch.float32);model=model.cuda().eval().requires_grad_(False);assert model.num_prefix_tokens==5 and model.num_features==768
        stage['model_hash_before']=model_hash(model);tasks=read(run/'tasks.json');images=read(run/'images.json');dino=ROOT/cfg['dino_run'];(run/'features').mkdir();records=[];smoke_rows=[];batch_records=[]
        def infer(task,keys,verify=False):
            tensors=[]
            for key in keys:
                imeta=images[key];assert sha(imeta['path'])==imeta['sha256']
                with Image.open(imeta['path']) as im:
                    crop=vf.center_crop(vf.resize(im.convert('RGB'),[257,257],InterpolationMode.BILINEAR),[224,224]);assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()==imeta['crop224_sha256']
                    tensors.append(vf.normalize(vf.to_tensor(crop),[.485,.456,.406],[.229,.224,.225]))
            pixels=torch.stack(tensors);cs=[];av=[]
            for offset in range(0,len(keys),8):
                b=pixels[offset:offset+8];gpu=b.cuda()
                with torch.inference_mode():
                    tokens=model.forward_features(gpu);cls=torch.nn.functional.normalize(tokens[:,0].float(),dim=-1);avg=torch.nn.functional.normalize(model.forward_head(tokens).float(),dim=-1)
                    if verify:
                        torch.testing.assert_close(model.forward_head(tokens),tokens[:,5:].mean(1),atol=0,rtol=0);again=model.forward_features(gpu)
                        torch.testing.assert_close(tokens,again,atol=0,rtol=0)
                cs.append(cls.cpu().numpy());av.append(avg.cpu().numpy());batch_records.append(dict(task_id=task['task_id'],image_keys=keys[offset:offset+8],input_sha256=hashlib.sha256(b.numpy().tobytes()).hexdigest(),smoke=verify))
            return dict(dino=np.concatenate(cs),dino_avg=np.concatenate(av))
        for ti in [0,20,40,60]:
            task=tasks[ti];features=infer(task,task['image_keys'][:8],True)
            with np.load(dino/'full_outputs'/f"{task['task_id']}.npz") as old:
                for key,value in features.items():np.testing.assert_array_equal(value,old[key][:8])
            smoke_rows.append(dict(task_id=task['task_id'],archived_bit_exact=True))
        write(run/'smoke.json',dict(status='passed',pool_identity=True,repeated_forward_bit_exact=True,archived_checks=smoke_rows,math=smoke()))
        for task in tasks:
            tid=task['task_id'];path=run/'features'/f'{tid}.npz';reused=task['episode_id'] in cfg['descriptive_episode_ids']
            if reused:shutil.copy2(dino/'full_outputs'/f'{tid}.npz',path)
            else:np.savez_compressed(path,**infer(task,task['image_keys']))
            records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path),reused=reused));write(run/'feature_records.json',records)
        torch.cuda.synchronize();stage.update(model_hash_after=model_hash(model),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        assert stage['model_hash_before']==stage['model_hash_after'] and stage['peak_GPU_reserved_bytes']<=5*1024**3
        write(run/'batch_records.json',batch_records);stage.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='features_completed';write(run/'metadata.json',m);print(json.dumps(stage),flush=True)
    except BaseException as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
def summary(rows,cfg):
    rows=[r for r in rows if r['episode_id'] in cfg['analysis_episode_ids']];assert len(rows)==72
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
    def stat(fn):
        a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],int);boot=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/5400
        return dict(mean_pp=float(a.sum()*100/5400),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].sum()*100/1350) for i,d in enumerate(cfg['datasets'])})
    accuracy={k:stat(lambda r:r['counts'][k]) for k in rows[0]['counts']}
    delta={ref:stat(lambda r:r['counts'][cfg['primary']]-r['counts'][ref]) for ref in ['native','J_F0','J_V','DINO_avg_jointkernel','A_DINO_avg_late']}
    g=cfg['gates'];gates={}
    for ref,t in [('native',g['primary_minus_native_min_pp']),('J_F0',g['primary_minus_J_F0_min_pp'])]:gates['gain_'+ref]=delta[ref]['mean_pp']>=t;gates['CI_'+ref]=delta[ref]['CI95_pp'][0]>0
    values=list(delta['native']['by_dataset_pp'].values());gates['positive_domains']=sum(v>0 for v in values)>=g['positive_domains_vs_native_min'];gates['worst_domain']=min(values)>=g['worst_domain_vs_native_min_pp']
    corrections={k:sum(r['corrections'][k] for r in rows) for k in rows[0]['corrections']}
    return dict(accuracy=accuracy,deltas=delta,gates={k:bool(v) for k,v in gates.items()},continue_gate_met=all(gates.values()),corrections=corrections)
def analyze(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['status']=='features_completed';cfg=m['config'];timer(cfg['budget']['CPU_analysis_max_seconds']);stage=dict(status='running',command=[sys.executable,*sys.argv]);m['stages']['analysis']=stage;write(run/'metadata.json',m)
    try:
        checked_sources(run,m);tasks=read(run/'tasks.json');records=read(run/'feature_records.json');rows=[];scores_records=[];(run/'scores').mkdir();truth=np.repeat(np.arange(5),15);maximum=0.
        for task,record in zip(tasks,records):
            tid=task['task_id'];assert tid==record['task_id'] and sha(run/record['path'])==record['sha256']
            with np.load(task['cached']['output']) as z:banks=dict(A=z['adapted_F'].copy(),F0=z['frozen_F'].copy());native=z['native_logits'].copy()
            with np.load(run/record['path']) as z:banks.update(DINO_avg=z['dino_avg'].copy(),DINO_CLS=z['dino'].copy())
            with np.load(ROOT/cfg['qwen_run']/'features'/f'{tid}.npz') as z:banks['V']=z['V'].copy()
            scores=pilot_evaluate(banks,native,np.zeros_like(native));scores.pop('old_archived_DINO_CLS_concat')
            with np.load(ROOT/cfg['qwen_run']/'scores'/f'{tid}.npz') as old:
                for key,ref in [('J_V','J_V_ridge'),('J_F0','J_F0_ridge')]:error=float(np.max(abs(scores[key][25:]-old[ref])));maximum=max(maximum,error);assert error<1e-9
            if record['reused']:
                with np.load(ROOT/cfg['pilot_run']/'outputs'/f'{tid}.npz') as old:
                    for key,value in scores.items():np.testing.assert_array_equal(value,old[key])
            predictions={k:v[25:].argmax(1) for k,v in scores.items()};base=predictions['native']==truth;d=predictions['J_DINO_avg']==truth;q=predictions['J_V']==truth
            corrections=dict(DINO_corrects=int(sum(~base&d)),DINO_breaks=int(sum(base&~d)),Qwen_corrects=int(sum(~base&q)),Qwen_breaks=int(sum(base&~q)),both_correct_same_native_error=int(sum(~base&d&q)),DINO_only_correction=int(sum(~base&d&~q)),Qwen_only_correction=int(sum(~base&~d&q)))
            path=run/'scores'/f'{tid}.npz';np.savez_compressed(path,**scores);scores_records.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
            rows.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],counts={k:int(sum(p==truth)) for k,p in predictions.items()},predictions={k:p.tolist() for k,p in predictions.items()},corrections=corrections))
        result=summary(rows,cfg);result.update(status='pending_independent_audit',config=cfg,run=str(run.relative_to(ROOT)),episodes=rows,archived_max_error=maximum,new_neural_fits=0)
        write(run/'summary.json',result);write(run/'score_records.json',scores_records);stage.update(status='completed',elapsed_seconds=time.monotonic()-start);m['status']='completed_pending_audit';write(run/'metadata.json',m)
        print(json.dumps({k:v for k,v in result.items() if k not in ['episodes','config']}),flush=True)
    except BaseException as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['extract','analysis']);a=p.parse_args()
    if a.prepare:prepare()
    else:(extract if a.stage=='extract' else analyze)(a.run.resolve())
