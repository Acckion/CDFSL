"""Frozen DINO global evidence on the exact matched CLIP episodes and pixels."""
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
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as VF,InterpolationMode
from layer_information import linear_ridge

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def prepare():
    started=time.monotonic();cfg=read(ROOT/'experiments/configs/independent_visual_evidence.json');source=ROOT/cfg['source_run'];old=read(source/'metadata.json')
    assert read(source/'audit.json')['status']=='passed';assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
    rows={r['task_id']:r for r in [json.loads(l) for l in (source/'full_conditions.jsonl').read_text().splitlines()]}
    tasks=[t for t in read(source/'tasks.json') if t['episode_id'] in cfg['episodes']];assert len(tasks)==8
    for t in tasks:
        t['cached']=rows[t['task_id']];assert sha(t['cached']['output'])==t['cached']['output_sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_independent_visual_evidence');run.mkdir(exist_ok=False)
    hashes={}
    for name in ['scripts/probe_independent_visual_evidence.py','scripts/layer_information.py','experiments/configs/independent_visual_evidence.json']:
        hashes[name]=sha(ROOT/name);shutil.copy2(ROOT/name,run/Path(name).name)
    write(run/'tasks.json',tasks)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    meta={'status':'frozen','config':cfg,'source_hashes':hashes,'tasks_sha256':sha(run/'tasks.json'),
          'source_metadata_sha256':sha(source/'metadata.json'),'source_images_sha256':sha(source/'images.json'),
          'source_provenance':old['sources'],'source_CLIP_weight_sha256':old['config']['weights_sha256'],
          'imported_source_sha256':old['imported_source_sha256'],'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'stages':{},'failures':[],
          'CPU_prepare_seconds':time.monotonic()-started,'prepare_command':[sys.executable,*sys.argv]}
    meta['prior_attempts']=[]
    for name in cfg.get('prior_attempts',[]):
        pm=read(ROOT/name/'metadata.json');meta['prior_attempts'].append({'run':name,'metadata_sha256':sha(ROOT/name/'metadata.json'),
            'GPU_seconds':sum(s['elapsed_seconds'] for s in pm['stages'].values()),'CPU_prepare_seconds':pm['CPU_prepare_seconds'],'failures':pm['failures']})
    write(run/'metadata.json',meta);print(json.dumps({'run':str(run),'CPU_prepare_seconds':meta['CPU_prepare_seconds']}),flush=True)


def execute(run,stage):
    started=time.monotonic();meta=read(run/'metadata.json');cfg=meta['config'];source=ROOT/cfg['source_run'];assert stage not in meta['stages']
    if stage=='full':assert meta['stages']['smoke']['status']=='completed'
    remaining=300-sum(s['elapsed_seconds'] for s in meta['stages'].values())-sum(s['GPU_seconds'] for s in meta['prior_attempts']);assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed300second GPU budget')
    signal.signal(signal.SIGTERM,timeout);signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,min(remaining,90) if stage=='smoke' else remaining)
    record={'status':'running','completed_tasks':0,'command':[sys.executable,*sys.argv]};meta['stages'][stage]=record
    def save():record['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',meta)
    save()
    try:
        for p,h in meta['source_hashes'].items():assert sha(ROOT/p)==h
        assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
        assert sha(source/'metadata.json')==meta['source_metadata_sha256'];assert sha(source/'images.json')==meta['source_images_sha256']
        import timm
        from safetensors.torch import load_file
        assert timm.__version__==cfg['timm'];record['timm']=timm.__version__
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        record.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        model=timm.create_model(cfg['dino_model'],pretrained=False)
        model.load_state_dict(load_file(str(ROOT/cfg['weights'])),strict=True)
        model.rope.periods=model.rope.periods.to(torch.bfloat16).to(torch.float32)
        model=model.cuda().eval().requires_grad_(False)
        assert model.num_prefix_tokens==5 and model.num_features==768
        tasks=read(run/'tasks.json');tasks=tasks[:1] if stage=='smoke' else tasks
        imeta=read(source/'images.json');out=run/f'{stage}_outputs';out.mkdir(exist_ok=False)
        with (run/f'{stage}_tasks.jsonl').open('x') as stream:
            for task in tasks:
                begin=time.monotonic();torch.cuda.reset_peak_memory_stats();keys=task['image_keys'][:8] if stage=='smoke' else task['image_keys'];tensors=[]
                for k in keys:
                    d=imeta[k];assert sha(d['path'])==d['sha256']
                    with Image.open(d['path']) as im:
                        x=VF.center_crop(VF.resize(im.convert('RGB'),[257,257],InterpolationMode.BILINEAR),[224,224])
                        tensors.append(VF.normalize(VF.to_tensor(x),[.485,.456,.406],[.229,.224,.225]))
                images=torch.stack(tensors);features=[];averages=[]
                for b in images.split(cfg['budget']['batch']):
                    with torch.inference_mode():
                        gpu=b.cuda();tokens=model.forward_features(gpu);z=F.normalize(tokens[:,0].float(),dim=-1)
                        avg=F.normalize(model.forward_head(tokens).float(),dim=-1)
                        if stage=='smoke':
                            torch.testing.assert_close(model.forward_head(tokens),tokens[:,model.num_prefix_tokens:].mean(1),atol=0,rtol=0)
                            torch.testing.assert_close(model.pool(tokens,pool_type='token'),tokens[:,0],atol=0,rtol=0)
                            again=F.normalize(model.forward_features(gpu)[:,0].float(),dim=-1)
                            torch.testing.assert_close(z,again,atol=0,rtol=0)
                        features.append(z.cpu().numpy());averages.append(avg.cpu().numpy())
                z=np.concatenate(features);assert z.shape==(len(keys),768) and np.isfinite(z).all()
                p=out/(task['task_id']+'.npz');np.savez_compressed(p,dino=z,dino_avg=np.concatenate(averages))
                torch.cuda.synchronize();row={'task_id':task['task_id'],'dataset':task['dataset'],'output':str(p.relative_to(run)),
                    'output_sha256':sha(p),'source_output_sha256':task['cached']['output_sha256'],
                    'frozen':True,'query_labels_passed_to_encoder':False,'new_fits':0,
                    'peak_GPU_reserved_bytes':torch.cuda.max_memory_reserved(),'seconds':time.monotonic()-begin}
                assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();record['completed_tasks']+=1;save()
                print(json.dumps({'stage':stage,'task':task['task_id'],'seconds':row['seconds']}),flush=True)
        record['status']='completed';meta['status']=stage+'_completed';save();print(json.dumps({'stage':stage,'status':'completed','seconds':record['elapsed_seconds']}),flush=True)
    except BaseException as e:
        record['status']='failed';meta['status']='failed';meta['failures'].append({'stage':stage,'type':type(e).__name__,'message':str(e)});save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summarize(run):
    started=time.monotonic();meta=read(run/'metadata.json');cfg=meta['config'];assert meta['stages']['full']['status']=='completed'
    rows=[json.loads(l) for l in (run/'full_tasks.jsonl').read_text().splitlines()];tasks=read(run/'tasks.json');episodes=[];labels=np.repeat(np.arange(5),5);y=np.repeat(np.arange(5),15)
    for task,row in zip(tasks,rows):
        assert sha(task['cached']['output'])==task['cached']['output_sha256'] and sha(run/row['output'])==row['output_sha256']
        with np.load(run/row['output']) as f:d=f['dino'].astype(float);avg=f['dino_avg'].astype(float)
        with np.load(task['cached']['output']) as f:a,b,j=f['adapted_F'].astype(float),f['frozen_F'].astype(float),f['native_logits']
        scores={'joint':j,'CLIP_ridge':linear_ridge(a,labels),'DINO_ridge':linear_ridge(d,labels),
                'DINO_avg_ridge':linear_ridge(avg,labels),'DINO_both_ridge':linear_ridge(np.concatenate([d,avg],1)/np.sqrt(2),labels),
                'joint_DINO':linear_ridge(np.concatenate([a,d],1)/np.sqrt(2),labels),
                'frozenCLIP_DINO':linear_ridge(np.concatenate([b,d],1)/np.sqrt(2),labels),
                'duplicate_DINO':linear_ridge(np.concatenate([d,d],1)/np.sqrt(2),labels)}
        np.testing.assert_allclose(scores['duplicate_DINO'],scores['DINO_ridge'],atol=1e-10,rtol=0)
        metrics={k:{'accuracy':float(100*np.mean(v[25:].argmax(1)==y)),'predictions':v[25:].argmax(1).tolist()} for k,v in scores.items()}
        np.savez_compressed(run/(task['task_id']+'_scores.npz'),**scores);episodes.append({'task_id':task['task_id'],'dataset':task['dataset'],'metrics':metrics})
    rng=np.random.default_rng(2090);groups={};draws={}
    for dom in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(episodes) if e['dataset']==dom]);assert len(ids)==2
        groups[dom]=ids;draws[dom]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    def stat(x):
        x=np.asarray(x);return {d:{'mean':round(float(x[ids].mean()),12),'paired95':np.round(np.quantile(x[draws[d]].mean(1),[.025,.975]),12).tolist()} for d,ids in groups.items()}
    stats={k:stat([e['metrics'][k]['accuracy'] for e in episodes]) for k in episodes[0]['metrics']}
    comparisons={ref:stat([e['metrics']['joint_DINO']['accuracy']-e['metrics'][ref]['accuracy'] for e in episodes]) for ref in ['joint','CLIP_ridge','DINO_ridge','DINO_avg_ridge','DINO_both_ridge']}
    gates={}
    for ref,t in [('joint',1),('CLIP_ridge',1),('DINO_ridge',.5),('DINO_avg_ridge',.5),('DINO_both_ridge',.5)]:
        m=comparisons[ref]['macro'];gates['beats_'+ref]=m['mean']>=t and m['paired95'][0]>0
    gates['positive_domains']=sum(comparisons['joint'][d]['mean']>0 for d in cfg['datasets'])>=2
    gates['worst_domain']=min(comparisons['joint'][d]['mean'] for d in cfg['datasets'])>=-1
    result={'status':'summarized','config':cfg,'run':str(run),'episodes':episodes,'statistics':stats,'comparisons':comparisons,
            'gate_components':{k:bool(v) for k,v in gates.items()},'continue_gate_met':bool(all(gates.values())),
            'CPU_summary_seconds':time.monotonic()-started,'new_fits':0,'query_label_tuning':False}
    write(run/'results.json',result)
    table=['| 数据集 | '+' | '.join(stats)+' |','|---|'+'---:|'*len(stats)]
    for d in [*cfg['datasets'],'macro']:table.append('| '+d+' | '+' | '.join(f"{stats[k][d]['mean']:.2f}" for k in stats)+' |')
    (run/'table.md').write_text('\n'.join(table)+'\n')
    print(json.dumps({'gate':result['continue_gate_met'],'gate_components':gates,'macro':{k:v['macro'] for k,v in stats.items()},'comparisons':comparisons},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summarize(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
