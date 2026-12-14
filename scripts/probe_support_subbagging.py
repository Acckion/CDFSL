"""Replay cached support-subset adapters; no network training or query-label input."""
import argparse
import contextlib
import copy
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
import torch
from PIL import Image
import compare_adaptation as base

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return base.sha256(p)
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def prob(x):
    z=np.asarray(x,dtype=float);z=np.exp(z-z.max(-1,keepdims=True));return z/z.sum(-1,keepdims=True)


def prepare():
    started=time.monotonic();cfg=read(ROOT/'experiments/configs/support_subbagging.json')
    fold=ROOT/cfg['fold_source'];seed=ROOT/cfg['seed_source'];fm=read(fold/'metadata.json')
    assert read(fold/'audit.json')['status']=='passed'
    # Historical seed source has a separately curated audit; exact arrays are rechecked here.
    assert read(ROOT/'experiments/results/same_support_ensemble_20261019.json')['audit']['status']=='passed'
    assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
    tasks=read(fold/'tasks.json');stasks=read(seed/'tasks.json');frows=rows(fold/'full_conditions.jsonl');srows=rows(seed/'full_conditions.jsonl')
    assert len(tasks)==8
    for t in tasks:
        s=next(x for x in stasks if x['dataset']==t['dataset'] and x['episode_id']==t['episode_id'])
        assert s['class_ids']==t['assignments']['class_ids'] and s['supports']['A']==t['assignments']['support'] and s['query']==t['assignments']['query']
        t['fold_rows']=[x for x in frows if x['task_id']==t['task_id'] and x['fold'] in cfg['folds']]
        t['seed_rows']=[x for x in srows if x['task_id']==s['task_id'] and x['support_group']=='A']
        t['fold_rows'].sort(key=lambda x:x['fold']);t['seed_rows'].sort(key=lambda x:x['training_seed'])
        assert [x['fold'] for x in t['fold_rows']]==cfg['folds']
        assert [x['training_seed'] for x in t['seed_rows']]==cfg['training_seeds']
        union=set()
        for r in t['fold_rows']:
            assert r['initialization_seed']==t['initialization_seed'] and r['optimizer_seed']==t['optimizer_seed']
            union.update(r['training_support_indices'])
            assert sha(fold/r['adapters'])==r['adapters_sha256'] and sha(fold/r['output'])==r['output_sha256']
        assert union==set(range(25))
        for r in t['seed_rows']:assert sha(seed/r['logits'])==r['logits_sha256']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_subbagging');run.mkdir(exist_ok=False)
    hashes={}
    for name in ['scripts/probe_support_subbagging.py','scripts/compare_adaptation.py','experiments/configs/support_subbagging.json']:
        hashes[name]=sha(ROOT/name);shutil.copy2(ROOT/name,run/Path(name).name)
    write(run/'tasks.json',tasks);shutil.copy2(fold/'images.json',run/'images.json')
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    m={'status':'frozen','config':cfg,'source_hashes':hashes,'imported_source_sha256':fm['imported_source_sha256'],
       'source_provenance':fm['prior_dataset_sources'],'tasks_sha256':sha(run/'tasks.json'),'images_sha256':sha(run/'images.json'),
       'source_metadata_sha256':{str(p):sha(p) for p in [fold/'metadata.json',seed/'metadata.json']},
       'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
       'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'stages':{},'failures':[],
       'CPU_prepare_seconds':time.monotonic()-started,'prepare_command':[sys.executable,*sys.argv]}
    m['prior_attempts']=[]
    for name in cfg.get('prior_attempts',[]):
        pm=read(ROOT/name/'metadata.json');m['prior_attempts'].append({'run':name,'metadata_sha256':sha(ROOT/name/'metadata.json'),
            'GPU_seconds':sum(s['elapsed_seconds'] for s in pm['stages'].values()),'CPU_prepare_seconds':pm['CPU_prepare_seconds'],'failures':pm['failures']})
    write(run/'metadata.json',m);print(str(run),flush=True)


def execute(run,stage):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];fold=ROOT/cfg['fold_source'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=300-sum(s['elapsed_seconds'] for s in m['stages'].values())-sum(s['GPU_seconds'] for s in m.get('prior_attempts',[]));assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed300second GPU budget')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec={'status':'running','completed_models':0,'command':[sys.executable,*sys.argv]};m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',m)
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
        tasks=read(run/'tasks.json');images=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in cfg['datasets']]
        out=run/f'{stage}_outputs';out.mkdir(exist_ok=False)
        with (run/f'{stage}_models.jsonl').open('x') as stream:
            for t in tasks:
                for row in (t['fold_rows'][:1] if stage=='smoke' else t['fold_rows']):
                    begin=time.monotonic();torch.cuda.reset_peak_memory_stats();held=row['held_support_indices'];assert len(held)==5
                    inds=held if stage=='smoke' else held+list(range(25,100));tensors=[]
                    for idx in inds:
                        im=images[t['image_keys'][idx]];assert sha(im['path'])==im['sha256']
                        with Image.open(im['path']) as image:tensors.append(transform(image.convert('RGB')))
                    x=torch.stack(tensors).cuda();cp=fold/row['adapters'];assert sha(cp)==row['adapters_sha256']
                    adapters=torch.load(cp,map_location='cpu',weights_only=True);base.set_seed(t['initialization_seed'])
                    params=base.baseline_options(5)
                    with (run/f"{stage}_{t['task_id']}_fold{row['fold']}.log").open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        backbone=build_model(copy.deepcopy(state));apply_lora(params,backbone)
                        model=CustomCLIP(params,t['class_names'],backbone,params).cuda().train()
                    names={n for n,p in model.named_parameters() if base.adaptation_group(n) is not None}
                    assert names==set(adapters['initial'])==set(adapters['trained'])
                    model.requires_grad_(False)
                    current=dict(model.named_parameters())
                    for n in names:
                        torch.testing.assert_close(current[n].detach().cpu(),adapters['initial'][n],atol=0,rtol=0)
                        assert base.adaptation_group(n) is not None
                    loaded=model.load_state_dict(adapters['trained'],strict=False);assert not loaded.unexpected_keys
                    for n in names:torch.testing.assert_close(current[n].detach().cpu(),adapters['trained'][n],atol=0,rtol=0)
                    # Same5held-image batch as the archived strict-support audit, before querying.
                    h=base.predict(model,params,x[:5],cfg['budget']['batch']).numpy()
                    with np.load(fold/row['output']) as f:expected=f['J4_held_scores']
                    np.testing.assert_allclose(h,expected,atol=1e-6,rtol=1e-5)
                    if stage=='smoke':
                        np.testing.assert_array_equal(h,base.predict(model,params,x[:5],cfg['budget']['batch']).numpy());q=np.empty((0,5))
                    else:q=base.predict(model,params,x[5:],cfg['budget']['batch']).numpy()
                    target=out/f"{t['task_id']}_fold{row['fold']}.npz";np.savez_compressed(target,held_logits=h,query_logits=q)
                    torch.cuda.synchronize();r={'task_id':t['task_id'],'dataset':t['dataset'],'fold':row['fold'],
                        'output':str(target.relative_to(run)),'output_sha256':sha(target),'source_adapters_sha256':row['adapters_sha256'],
                        'initial_and_trained_parameters_exact':True,'held_logit_max_error':float(np.max(np.abs(h-expected))),
                        'query_labels_passed_to_model':False,'new_fits':0,'peak_GPU_reserved_bytes':torch.cuda.max_memory_reserved(),
                        'seconds':time.monotonic()-begin}
                    assert r['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(r)+'\n');stream.flush();rec['completed_models']+=1;save()
                    del model,backbone,current,adapters,x;torch.cuda.empty_cache()
            rec['status']='completed';m['status']=stage+'_completed';save()
        print(json.dumps({'stage':stage,'status':'completed','models':rec['completed_models'],'seconds':rec['elapsed_seconds']}),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append({'stage':stage,'type':type(e).__name__,'message':str(e)});save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summarize(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['stages']['full']['status']=='completed'
    seed=ROOT/cfg['seed_source'];fs=rows(run/'full_models.jsonl');episodes=[];truth=np.repeat(np.arange(5),15)
    for t in read(run/'tasks.json'):
        subset=[];full=[]
        for row in t['fold_rows']:
            r=next(x for x in fs if x['task_id']==t['task_id'] and x['fold']==row['fold']);assert sha(run/r['output'])==r['output_sha256']
            with np.load(run/r['output']) as f:subset.append(f['query_logits'].astype(float))
        for row in t['seed_rows']:
            assert sha(seed/row['logits'])==row['logits_sha256']
            with np.load(seed/row['logits']) as f:full.append(f['adapted'][75:].astype(float))
        subset=np.stack(subset);full=np.stack(full);assert subset.shape==full.shape==(3,75,5)
        with np.load(t['source_output']) as f:np.testing.assert_allclose(full[0],f['native_logits'][25:],atol=1e-6,rtol=1e-5)
        sprob=prob(subset);fprob=prob(full)
        scores={'primary':sprob.mean(0),'full_seed0':fprob[0],'full_seed_ensemble':fprob.mean(0),
                'duplicate_subset':np.stack([sprob[0]]*3).mean(0),'secondary_mean_logits':subset.mean(0)}
        for i in range(3):scores[f'subset_member{i}']=sprob[i];scores[f'full_member{i}']=fprob[i]
        np.testing.assert_allclose(scores['duplicate_subset'],scores['subset_member0'],atol=1e-15,rtol=0)
        metric={k:float(100*np.mean(v.argmax(1)==truth)) for k,v in scores.items()}
        for kind in ['subset','full']:metric[kind+'_mean_member']=float(np.mean([metric[f'{kind}_member{i}'] for i in range(3)]))
        disagreement={kind:float(np.mean([np.mean(x[i].argmax(1)!=x[j].argmax(1)) for i,j in [(0,1),(0,2),(1,2)]])) for kind,x in [('subset',subset),('full',full)]}
        p=run/(t['task_id']+'_scores.npz');np.savez_compressed(p,**scores,subset_logits=subset,full_logits=full)
        episodes.append({'task_id':t['task_id'],'dataset':t['dataset'],'accuracy':metric,'disagreement':disagreement,'scores_sha256':sha(p)})
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(episodes) if e['dataset']==d]);assert len(ids)==2
        groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    def stat(x):
        x=np.asarray(x);return {d:{'mean':round(float(x[ids].mean()),12),'paired95':np.round(np.quantile(x[draws[d]].mean(1),[.025,.975]),12).tolist()} for d,ids in groups.items()}
    stats={k:stat([e['accuracy'][k] for e in episodes]) for k in episodes[0]['accuracy']}
    comp={ref:stat([e['accuracy']['primary']-e['accuracy'][ref] for e in episodes]) for ref in ['full_seed0','full_seed_ensemble','subset_mean_member']}
    gates={}
    for ref,threshold in [('full_seed0',1),('full_seed_ensemble',1),('subset_mean_member',.5)]:
        v=comp[ref]['macro'];gates['beats_'+ref]=v['mean']>=threshold and v['paired95'][0]>0
    gates['positive_domains']=sum(comp['full_seed0'][d]['mean']>0 for d in cfg['datasets'])>=2
    gates['worst_domain']=min(comp['full_seed0'][d]['mean'] for d in cfg['datasets'])>=-1
    result={'status':'summarized','run':str(run),'config':cfg,'episodes':episodes,'statistics':stats,'comparisons':comp,
            'gate_components':{k:bool(v) for k,v in gates.items()},'continue_gate_met':bool(all(gates.values())),
            'CPU_summary_seconds':time.monotonic()-started,'new_fits':0,'query_label_tuning':False}
    write(run/'results.json',result)
    names=['full_seed0','full_mean_member','full_seed_ensemble','subset_mean_member','primary','secondary_mean_logits']
    table=['| 数据集 | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
    for d in [*cfg['datasets'],'macro']:table.append('| '+d+' | '+' | '.join(f"{stats[k][d]['mean']:.2f}" for k in names)+' |')
    (run/'table.md').write_text('\n'.join(table)+'\n');print(json.dumps({'gate':result['continue_gate_met'],'components':gates,'comparisons':comp},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summarize(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
