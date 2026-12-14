"""Actual frozen Qwen source-opportunity check, with source/target pixel parity."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_observer_readout_match import processed,ridge,unit
from run_nonwinner_score_evidence import variants

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/qwen_source_comparison.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def timer(seconds):
    def timeout(*_):raise TimeoutError(f'Fixed cap {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)

def prepare():
    started=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_max_seconds'])
    source=ROOT/cfg['source_features_run'];previous=ROOT/cfg['source_tasks_run'];observer=ROOT/cfg['observer_run']
    for folder in [source,previous,observer]:assert read(folder/'metadata.json')['status']=='completed_audited' and read(folder/'audit.json')['status']=='passed'
    old=read(source/'metadata.json');om=read(observer/'metadata.json');assert sha(source/'source_features.npz')==old['feature_sha256']
    tasks=[dict(task_id=t['task_id'],split=t['split'],episode_id=t['episode_id'],focal_class=t['focal_class'],assignments=t['uniform']) for t in read(previous/'tasks.json')]
    assert len(tasks)==224
    all_target=read(observer/'tasks.json');smoke_tasks=[next(t for t in all_target if t['dataset']==d and t['episode_id']==0) for d in cfg['datasets']]
    registry=read(observer/'images.json');images={k:registry[k] for t in smoke_tasks for k in t['image_keys'][:5]}
    parents=[f/p for f,ps in [(source,['metadata.json','audit.json','source_images.json','source_features.npz']),
             (previous,['metadata.json','audit.json','tasks.json','cohorts.json']),
             (observer,['metadata.json','audit.json','tasks.json','images.json'])] for p in ps]
    for task in smoke_tasks:parents.append(observer/'features'/f"{task['task_id']}.npz")
    specs=read(source/'source_images.json')
    for spec in specs.values():
        assert sha(spec['index'])==spec['index_sha256'] and sha(spec['array_path'])==spec['array_sha256'];parents += [Path(spec['index']),Path(spec['array_path'])]
    folder=ROOT/cfg['model_folder'];manifest=read(folder/'download_manifest.json');assert manifest['revision']==cfg['model_revision']
    assert sha(folder/'download_manifest.json')==om['model_manifest_sha256']
    for file in manifest['files']:assert sha(folder/file['name'])==file['sha256']
    paths=['scripts/run_qwen_source_comparison.py','scripts/audit_qwen_source_comparison.py','scripts/run_observer_readout_match.py','scripts/run_nonwinner_score_evidence.py',
           'scripts/run_multiimage_support.py','scripts/multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/qwen_source_comparison_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_qwen_source_comparison');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'source_images.json',specs);write(run/'target_smoke_tasks.json',smoke_tasks);write(run/'target_smoke_images.json',images)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={str(p):sha(p) for p in parents},
          manifest_hashes={p:sha(run/p) for p in ['tasks.json','source_images.json','target_smoke_tasks.json','target_smoke_images.json']},
          model_files=manifest['files'],model_manifest_sha256=om['model_manifest_sha256'],expected_parameter_hash=om['expected_parameter_hash'],
          source_provenance=om['source_provenance'],source_feature_config=old['config'],imported_source_sha256=om['imported_source_sha256'],
          git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],
          CPU_prepare_seconds=time.monotonic()-started,stages={},failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def check(run,m,weights=False):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['manifest_hashes'].items():assert sha(run/p)==h
    if weights:
        folder=ROOT/m['config']['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for f in m['model_files']:assert sha(folder/f['name'])==f['sha256']

def extract(run,m):
    check(run,m,True)
    import torch
    import bitsandbytes as bnb
    from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
    from PIL import Image
    from torchvision.transforms import functional as vf,InterpolationMode
    from run_multiimage_support import processor,parameter_hash
    cfg=m['config'];torch.set_num_threads(2);torch.manual_seed(2122);torch.cuda.manual_seed_all(2122)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    assert importlib.metadata.version('transformers')=='4.57.1'
    torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
    stage=m['stages']['extract'];stage.update(torch=torch.__version__,CUDA_build=torch.version.cuda,GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
          initial_free_bytes=free,environment={p:importlib.metadata.version(p) for p in ['transformers','accelerate','bitsandbytes','numpy']})
    (run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']));(run/'extract-pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    folder=ROOT/cfg['model_folder'];quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
    model=Qwen3VLForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval().requires_grad_(False)
    assert not any(isinstance(x,bnb.nn.Linear4bit) for x in model.model.visual.modules())
    before=parameter_hash(model);assert before==m['expected_parameter_hash'];p=processor(folder)
    specs=read(run/'source_images.json');arrays={k:np.load(v['array_path'],mmap_mode='r') for k,v in specs.items()};indices={k:read(v['index']) for k,v in specs.items()};images=read(run/'target_smoke_images.json');batches=[]
    def image_for(key):
        if key.startswith('miniImageNet:'):
            _,split,sid=key.split(':');i=int(sid);arr=arrays[split][i];assert hashlib.sha256(arr.tobytes()).hexdigest()==indices[split]['image_sha256'][i];im=Image.fromarray(arr).convert('RGB')
        else:
            row=images[key];assert sha(row['path'])==row['sha256']
            with Image.open(row['path']) as f:im=f.convert('RGB').copy()
        crop=vf.center_crop(vf.resize(im,[257,257],InterpolationMode.BILINEAR),[224,224])
        if key in images:assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()==images[key]['crop224_sha256']
        return crop
    def encode(keys,smoke=False):
        inputs=p.image_processor(images=[image_for(k) for k in keys],return_tensors='pt');assert inputs['image_grid_thw'].tolist()==[[1,14,14]]*len(keys)
        def forward():
            with torch.inference_mode():
                out=model.model.visual(inputs['pixel_values'].to('cuda',dtype=model.model.visual.dtype),grid_thw=inputs['image_grid_thw'].to('cuda'))
                return out[0].reshape(len(keys),49,2048).float().mean(1).cpu().numpy().copy()
        result=forward();assert result.shape==(len(keys),2048) and np.isfinite(result).all() and np.all(np.linalg.norm(result,axis=1)>0)
        if smoke:np.testing.assert_array_equal(result,forward())
        batches.append(dict(image_keys=keys,pixel_values_sha256=hashlib.sha256(inputs['pixel_values'].float().numpy().tobytes()).hexdigest(),smoke=smoke))
        return result
    smoke=[]
    for task in read(run/'target_smoke_tasks.json'):
        value=encode(task['image_keys'][:5],True)
        with np.load(ROOT/cfg['observer_run']/'features'/f"{task['task_id']}.npz") as z:np.testing.assert_array_equal(value,z['V'][:5])
        smoke.append(dict(task_id=task['task_id'],archived_and_repeat_bitexact=True))
    for split,spec in specs.items():encode([f'miniImageNet:{split}:{i}' for i in spec['array_ids'][:5]],True)
    write(run/'smoke.json',dict(status='passed',target=smoke,source_repeated_forward=True))
    values={}
    for split,spec in specs.items():
        chunks=[]
        for lo in range(0,len(spec['array_ids']),5):chunks.append(encode([f'miniImageNet:{split}:{i}' for i in spec['array_ids'][lo:lo+5]]))
        values[split+'_V']=np.concatenate(chunks)
    np.savez_compressed(run/'source_qwen_features.npz',**values);write(run/'batch_records.json',batches)
    torch.cuda.synchronize();after=parameter_hash(model);assert before==after
    stage.update(parameter_hash_before=before,parameter_hash_after=after,source_images_completed=sum(len(s['array_ids']) for s in specs.values()),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
    assert stage['peak_GPU_reserved_bytes']<=5*1024**3 and stage['source_images_completed']==2304
    m['feature_sha256']=sha(run/'source_qwen_features.npz');m['batch_records_sha256']=sha(run/'batch_records.json')
    return 'features_completed'

def summarize(rows,cfg):
    cohorts={}
    for si,split in enumerate(['train','validation']):
        rr=[r for r in rows if r['split']==split];c,rep=(64,2) if si==0 else (16,6)
        draws=np.random.default_rng(np.random.SeedSequence([83641,si])).integers(0,c,(4000,c))
        def stat(fn,queries=25):
            sums=np.array([sum(fn(r) for r in rr if r['focal_class']==k) for k in range(c)],np.int64);samples=sums[draws].mean(1)*100/(rep*queries*24)
            return dict(mean_pp=float(sums.mean()*100/(rep*queries*24)),CI95_pp=np.quantile(samples,[.025,.975]).tolist())
        accuracy={k:stat(lambda r:r['count24'][k]) for k in rr[0]['count24']}
        focal={k:stat(lambda r:r['focal_count24'][k],5) for k in rr[0]['focal_count24']}
        delta={k:stat(fn) for k,fn in {
            'Qwen_fusion_gain':lambda r:r['count24']['Qwen_FUSION']-r['count24']['CLIP'],
            'Qwen_nonwinner_effect':lambda r:r['count24']['Qwen_FUSION']-r['count24']['Qwen_PERMUTED'],
            'Qwen_minus_DINO_fusion':lambda r:r['count24']['Qwen_FUSION']-r['count24']['DINO_FUSION']}.items()}
        cohorts[split]=dict(accuracy=accuracy,focal_secondary=focal,deltas=delta)
    gates={}
    for key,threshold in [('Qwen_fusion_gain',.5),('Qwen_nonwinner_effect',.25)]:
        value=cohorts['validation']['deltas'][key];gates['validation_'+key+'_gain']=value['mean_pp']+1e-10>=threshold;gates['validation_'+key+'_CI']=value['CI95_pp'][0]>1e-10
    gates['train_fusion_positive']=cohorts['train']['deltas']['Qwen_fusion_gain']['mean_pp']>1e-10;gates['train_nonwinner_available']=cohorts['train']['deltas']['Qwen_nonwinner_effect']['mean_pp']+1e-10>=.25
    return dict(cohorts=cohorts,gates=gates,continue_gate_met=all(gates.values()))

def analyze(run,m):
    check(run,m);assert sha(run/'source_qwen_features.npz')==m['feature_sha256'];cfg=m['config']
    with np.load(ROOT/cfg['source_features_run']/'source_features.npz') as z:banks={k:z[k].copy() for k in z.files}
    with np.load(run/'source_qwen_features.npz') as z:banks.update({k:z[k].copy() for k in z.files})
    (run/'outputs').mkdir();rows=[];records=[];truth=np.repeat(np.arange(5),5)
    for task in read(run/'tasks.json'):
        split=task['split'];t=task['assignments'];ids=t['rows'];scores={k:ridge(processed(banks[split+'_'+v][ids])) for k,v in [('CLIP','X'),('DINO','T'),('Qwen','V')]};a=unit(scores['CLIP'])[25:];out={};count={};fcount={};focal=np.arange(t['focal_local']*5,t['focal_local']*5+5)
        p=scores['CLIP'][25:].argmax(1);count['CLIP']=int(sum(p==truth))*24;fcount['CLIP']=int(sum(p[focal]==truth[focal]))*24
        for name in ['Qwen','DINO']:
            aux=unit(scores[name])[25:];fusion=.5*(a+aux);pred=scores[name][25:].argmax(1);jp=fusion.argmax(1);permuted=[]
            for qi in range(25):
                v,_=variants(aux[qi],1);assert np.all(v.argmax(1)==aux[qi].argmax());np.testing.assert_array_equal(np.sort(v,axis=1),np.repeat(np.sort(aux[qi])[None],24,0));permuted.append((a[qi]+v).argmax(1))
            pp=np.stack(permuted,axis=1)
            for key,value in [(name,pred),(name+'_FUSION',jp)]:count[key]=int(sum(value==truth))*24;fcount[key]=int(sum(value[focal]==truth[focal]))*24
            count[name+'_PERMUTED']=int(np.sum(pp==truth));fcount[name+'_PERMUTED']=int(np.sum(pp[:,focal]==truth[focal]))
            out[name+'_FUSION_scores']=fusion;out[name+'_PERMUTED_predictions']=pp
        out.update({k+'_scores':v for k,v in scores.items()});path=run/'outputs'/f"{task['task_id']}.npz";np.savez_compressed(path,**out);records.append(dict(task_id=task['task_id'],path=str(path.relative_to(run)),sha256=sha(path)))
        rows.append(dict(task_id=task['task_id'],split=split,episode_id=task['episode_id'],focal_class=task['focal_class'],count24=count,focal_count24=fcount))
    result=summarize(rows,cfg);result.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=rows)
    write(run/'summary.json',result);write(run/'records.json',records);print(json.dumps({k:v for k,v in result.items() if k not in ['config','episodes']}),flush=True)
    return 'completed_pending_audit'

def execute(run,stage):
    m=read(run/'metadata.json');assert m['status']=={'extract':'registered','analysis':'features_completed'}[stage];cfg=m['config'];timer(cfg['budget']['GPU_total_seconds' if stage=='extract' else 'CPU_analysis_max_seconds']);started=time.monotonic()
    m['stages'][stage]=dict(status='running',command=[sys.executable,*sys.argv]);write(run/'metadata.json',m)
    try:
        m['status']=(extract if stage=='extract' else analyze)(run,m);m['stages'][stage].update(status='completed',elapsed_seconds=time.monotonic()-started);write(run/'metadata.json',m);print(json.dumps(m['stages'][stage]),flush=True)
    except BaseException as e:
        m['status']='technical_failure';m['stages'][stage].update(status='failed',elapsed_seconds=time.monotonic()-started);m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['extract','analysis']);a=p.parse_args();prepare() if a.prepare else execute(a.run.resolve(),a.stage)
