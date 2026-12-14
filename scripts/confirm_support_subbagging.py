"""Matched new-episode fits with frozen settings and an explicit45minute ceiling."""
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
import compare_adaptation as base
from probe_support_subbagging import prob

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def sha(p):return base.sha256(p)
def name(c):return f"{c['kind']}_{c.get('seed',c.get('fold'))}"


def prepare():
    start=time.monotonic();cfg=read(ROOT/'experiments/configs/support_subbagging_confirmation.json')
    dev=read(ROOT/cfg['development_result']);assert dev['continue_gate_met'] and dev['audit']['status']=='passed'
    assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
    tasks=[];images={};sources={}
    for dataset,disk in cfg['datasets'].items():
        folder=ROOT/'datasets'/disk;index,manifest=base.load_manifest(folder/'novel.json',folder/cfg['manifest'])
        prompts=base.EUROSAT_PROMPTS if disk=='EuroSAT' else base.ISIC_PROMPTS if disk=='ISIC' else index['label_names']
        sources[dataset]={'disk':disk,'index_sha256':sha(folder/'novel.json'),'manifest_sha256':sha(folder/cfg['manifest']),'class_prompts':prompts}
        for eid in cfg['episode_ids']:
            ep=manifest['episodes'][eid];ids=[i for split in ['support','query'] for row in ep[split] for i in row]
            assert len(ids)==len(set(ids))==100
            keys=[f'{disk}:{i}' for i in ids]
            tasks.append({'task_id':f'{disk}_ep{eid}','dataset':dataset,'disk':disk,'episode_id':eid,'assignments':ep,
                          'image_keys':keys,'class_names':[prompts[c] for c in ep['class_ids']]})
            for k,i in zip(keys,ids):
                if k in images:continue
                p=Path(index['image_names'][i])
                with Image.open(p) as im:im.verify()
                with Image.open(p) as im:im.convert('RGB').load()
                images[k]={'path':str(p),'sha256':sha(p),'image_id':i,'disk':disk}
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_subbagging_confirmation');run.mkdir(exist_ok=False)
    hashes={}
    for f in ['scripts/confirm_support_subbagging.py','scripts/probe_support_subbagging.py','scripts/compare_adaptation.py','scripts/run_frozen_evidence_audit.py',
              'scripts/audit_support_subbagging_confirmation.py','experiments/configs/support_subbagging_confirmation.json','docs/EXPERIMENT_RULES.md']:
        hashes[f]=sha(ROOT/f);shutil.copy2(ROOT/f,run/Path(f).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images)
    for filename,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/filename).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    imported={p:sha(ROOT/'clip_baseline'/p) for p in read(ROOT/dev['config']['fold_source']/'metadata.json')['imported_source_sha256']}
    m={'status':'frozen','config':cfg,'source_hashes':hashes,'imported_source_sha256':imported,
       'development_result_sha256':sha(ROOT/cfg['development_result']),'sources':sources,'tasks_sha256':sha(run/'tasks.json'),
       'images_sha256':sha(run/'images.json'),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
       'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'stages':{},'failures':[],
       'CPU_prepare_seconds':time.monotonic()-start,'prepare_command':[sys.executable,*sys.argv]}
    write(run/'metadata.json',m);print(str(run),flush=True)


def fit(task,condition,images,cfg,state,smoke):
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    seed=1000000*condition.get('seed',0)+task['episode_id'];base.set_seed(seed)
    params=base.baseline_options(5);params.total_epoch=cfg['budget']['smoke_steps'] if smoke else cfg['steps']
    backbone=build_model(copy.deepcopy(state));apply_lora(params,backbone)
    model=CustomCLIP(params,task['class_names'],backbone,params).cuda().train();initial=base.snapshot(model)
    train=np.arange(25)
    if condition['kind']=='subset':train=train[train%5!=condition['fold']]
    held=np.array([condition.get('fold',0)+5*c for c in range(5)])
    labels=torch.as_tensor(train//5,device='cuda',dtype=torch.long);idx=torch.as_tensor(train,device='cuda')
    info=base.train_support(model,params,images[idx],labels,'joint',params.total_epoch,seed+100000000)
    trained=base.snapshot(model);names=[n for n,p in model.named_parameters() if p.requires_grad]
    for n in initial:
        if base.adaptation_group(n) is None:torch.testing.assert_close(initial[n],trained[n],atol=0,rtol=0)
    assert 'prompt_learner.ctx' in names and any('image_encoder' in n for n in names) and any('text_encoder' in n for n in names)
    from run_frozen_evidence_audit import parameter_hash
    h=base.predict(model,params,images[torch.as_tensor(held,device='cuda')],cfg['budget']['batch']).numpy()
    if smoke:
        np.testing.assert_array_equal(h,base.predict(model,params,images[torch.as_tensor(held,device='cuda')],cfg['budget']['batch']).numpy())
        base.restore(model,trained);np.testing.assert_allclose(h,base.predict(model,params,images[torch.as_tensor(held,device='cuda')],cfg['budget']['batch']).numpy(),atol=1e-6,rtol=1e-5)
        q=np.empty((0,5))
    else:q=base.predict(model,params,images[25:],cfg['budget']['batch']).numpy()
    info.update(training_support_indices=train.tolist(),held_support_indices=held.tolist(),kind=condition['kind'],condition=name(condition),
                initialization_seed=seed,optimizer_seed=seed+100000000,initial_adapters_sha256=parameter_hash(initial,names),
                trained_adapters_sha256=parameter_hash(trained,names),fresh_model_and_optimizers=True,frozen_parameters_exact=True,
                query_labels_passed_to_model=False,query_images_passed_to_training=False,actual_training_images=len(train),
                original_logit_scale=4,SDR=False,trainable_names=names)
    adapters={'initial':{n:initial[n] for n in names},'trained':{n:trained[n] for n in names}}
    del model,backbone,initial,trained;torch.cuda.empty_cache();return h,q,adapters,info


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=2700-sum(s['elapsed_seconds'] for s in m['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed45minute GPU ceiling')
    signal.signal(signal.SIGTERM,timeout);signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,min(180,remaining) if stage=='smoke' else remaining)
    rec={'status':'running','completed_fits':0,'command':[sys.executable,*sys.argv]};m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h
        for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256'] and sha(ROOT/cfg['weights'])==cfg['weights_sha256']
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/cfg['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json');imeta=read(run/'images.json');conditions=cfg['conditions']
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ISIC 2018 Task 3']];conditions=[cfg['conditions'][0],cfg['conditions'][3]]
        out=run/f'{stage}_outputs';out.mkdir(exist_ok=False)
        with (run/f'{stage}_conditions.jsonl').open('x') as stream:
            for t in tasks:
                tensors=[]
                for k in (t['image_keys'][:25] if stage=='smoke' else t['image_keys']):
                    im=imeta[k];assert sha(im['path'])==im['sha256']
                    with Image.open(im['path']) as image:tensors.append(transform(image.convert('RGB')))
                x=torch.stack(tensors).cuda();common_init=None
                for c in conditions:
                    torch.cuda.reset_peak_memory_stats();begin=time.monotonic();prefix=t['task_id']+'_'+name(c)
                    with (run/(stage+'_'+prefix+'.log')).open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        h,q,adapters,info=fit(t,c,x,cfg,state,stage=='smoke')
                    if c.get('seed',0)==0:
                        if common_init is None:common_init=info['initial_adapters_sha256']
                        assert common_init==info['initial_adapters_sha256']
                    p=out/(prefix+'.npz');np.savez_compressed(p,held_logits=h,query_logits=q)
                    cp=out/(prefix+'_adapters.pt');torch.save(adapters,cp);del adapters
                    torch.cuda.synchronize();info.update(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],
                        output=str(p.relative_to(run)),output_sha256=sha(p),adapters=str(cp.relative_to(run)),adapters_sha256=sha(cp),
                        peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-begin)
                    assert info['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(info)+'\n');stream.flush();rec['completed_fits']+=1;save()
                del x;torch.cuda.empty_cache()
                print(json.dumps({'stage':stage,'completed_tasks':rec['completed_fits']//len(conditions),'fits':rec['completed_fits']}),flush=True)
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps({'stage':stage,'status':'completed','seconds':rec['elapsed_seconds']}),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append({'stage':stage,'type':type(e).__name__,'message':str(e)});save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summarize(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['stages']['full']['status']=='completed'
    rs=rows(run/'full_conditions.jsonl');assert len(rs)==48;episodes=[];truth=np.repeat(np.arange(5),15)
    for t in read(run/'tasks.json'):
        logits={}
        for row in rs:
            if row['task_id']!=t['task_id']:continue
            assert sha(run/row['output'])==row['output_sha256']
            with np.load(run/row['output']) as f:logits[row['condition']]=f['query_logits'].astype(float)
        full=np.stack([logits[f'full_{i}'] for i in range(3)]);subset=np.stack([logits[f'subset_{i}'] for i in range(3)])
        fp,sp=prob(full),prob(subset);scores={'primary':sp.mean(0),'full_seed0':fp[0],'full_seed_ensemble':fp.mean(0),
                'duplicate_subset':np.stack([sp[0]]*3).mean(0),'secondary_mean_logits':subset.mean(0)}
        for i in range(3):scores[f'full_member{i}']=fp[i];scores[f'subset_member{i}']=sp[i]
        metric={k:float(100*np.mean(v.argmax(1)==truth)) for k,v in scores.items()}
        for kind in ['full','subset']:metric[kind+'_mean_member']=float(np.mean([metric[f'{kind}_member{i}'] for i in range(3)]))
        p=run/(t['task_id']+'_scores.npz');np.savez_compressed(p,**scores)
        episodes.append({'task_id':t['task_id'],'dataset':t['dataset'],'accuracy':metric,'scores_sha256':sha(p)})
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
    r={'status':'summarized','run':str(run),'config':cfg,'episodes':episodes,'statistics':stats,'comparisons':comp,
       'gate_components':{k:bool(v) for k,v in gates.items()},'continue_gate_met':bool(all(gates.values())),
       'CPU_summary_seconds':time.monotonic()-start,'query_label_tuning':False}
    write(run/'results.json',r);names=['full_seed0','full_mean_member','full_seed_ensemble','subset_mean_member','primary','secondary_mean_logits']
    table=['| 数据集 | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
    for d in [*cfg['datasets'],'macro']:table.append('| '+d+' | '+' | '.join(f"{stats[k][d]['mean']:.2f}" for k in names)+' |')
    (run/'table.md').write_text('\n'.join(table)+'\n');print(json.dumps({'gate':r['continue_gate_met'],'components':gates,'comparisons':comp},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summarize(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
