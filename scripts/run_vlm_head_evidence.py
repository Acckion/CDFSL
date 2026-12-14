"""Frozen Qwen head readouts; separate support and conditional-query stages."""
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
from PIL import Image
import torch
from multiimage_support import sha,geometry
from run_multiimage_support import processor,parameter_hash
from vlm_head_evidence import support_diagnostic,query_diagnostic

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/vlm_head_evidence.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Predeclared wall cap {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)


def message(image,prompt):
    return [dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=prompt)])]


def verify(run,m):
    for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
    for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
    for name in ['tasks','images']:assert sha(run/(name+'.json'))==m[name+'_sha256']
    for name,h in m['reference_hashes'].items():assert sha(run/'reference'/name)==h
    source=ROOT/m['config']['source_run']
    for name,h in m['source_run_hashes'].items():assert sha(source/name)==h


def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds'])
    source=ROOT/cfg['source_run'];old=read(source/'metadata.json');assert old['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    folder=ROOT/cfg['model_folder'];manifest=read(folder/'download_manifest.json');assert manifest['revision']==cfg['model_revision']
    for item in manifest['files']:assert sha(folder/item['name'])==item['sha256']
    for name,version in [('transformers','4.57.1'),('accelerate','1.11.0'),('bitsandbytes','0.48.1')]:assert importlib.metadata.version(name)==version
    tasks=read(source/'tasks.json');images=read(source/'images.json');assert len(tasks)==8
    from torchvision import transforms
    native=transforms.Compose([transforms.Resize([257,257],interpolation=transforms.InterpolationMode.BILINEAR),transforms.CenterCrop(224)])
    for task in tasks:
        assert task['dataset'] in cfg['datasets'] and task['episode_id'] in cfg['episode_ids']
        assert len(task['image_keys'])==len(set(task['image_keys']))==100
        for key in ['output','adapters']:assert sha(task['cached'][key])==task['cached'][key+'_sha256']
        for key in task['image_keys']:
            item=images[key];assert sha(item['path'])==item['sha256']
            with Image.open(item['path']) as im:im.verify()
            im=geometry(item['path'])
            with Image.open(item['path']) as original:np.testing.assert_array_equal(np.asarray(im),np.asarray(native(original.convert('RGB'))))
            assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==item['crop224_sha256']
    p=processor(folder);p.tokenizer.padding_side='left';dummy=Image.new('RGB',(224,224),(120,130,140))
    inp=p.apply_chat_template([message(dummy,cfg['prompt_views']['TC'])]*5,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True)
    assert inp['image_grid_thw'].tolist()==[[1,14,14]]*5 and int((inp['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum())==245
    assert inp['attention_mask'][:,-1].tolist()==[1]*5
    from audit_vlm_head_evidence import official_parity
    rng=np.random.default_rng(83457);syn=rng.normal(size=(25,8,128));syn[:,0]=0
    math_smoke=official_parity(syn,np.repeat(np.arange(5),5),syn[:3],cfg,Path('/tmp/cdfsl_hec_20261019/classifier.py'))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_vlm_head_evidence');run.mkdir();(run/'reference').mkdir()
    reference={}
    for name in ['classifier.py','HEC_V.yaml','tree.json']:
        src=Path('/tmp/cdfsl_hec_20261019')/name;shutil.copy2(src,run/'reference'/name);reference[name]=sha(src)
    tree=read(run/'reference/tree.json');assert tree['sha']==cfg['HEC']['official_reference_tree']
    paths=['scripts/vlm_head_evidence.py','scripts/run_vlm_head_evidence.py','scripts/audit_vlm_head_evidence.py','scripts/semantic_compatibility_evidence.py','scripts/task_scale.py','scripts/multiimage_support.py','scripts/run_multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/vlm_head_evidence_20261019.json'];hashes={}
    for path in paths:hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images)
    for name,args in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff'])]:(run/name).write_bytes(subprocess.check_output(args,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=hashes,reference_hashes=reference,tasks_sha256=sha(run/'tasks.json'),images_sha256=sha(run/'images.json'),source_run_hashes={n:sha(source/n) for n in ['metadata.json','audit.json','images.json','tasks.json']},source_provenance=old['source_provenance'],imported_source_sha256=old['imported_source_sha256'],model_files=manifest['files'],model_manifest_sha256=sha(folder/'download_manifest.json'),python=sys.version,torch=torch.__version__,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),stages={},failures=[],new_neural_fits=0,extra_downloads=0,query_images_inferred=0,baseline_parameters_changed=False,model_seed=2122)
    write(run/'CPU_smoke.json',dict(status='passed',geometry_all_images_exact=True,batch_grid=inp['image_grid_thw'].tolist(),official_math=math_smoke));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def capture(model,p,batch,hooks=True):
    cpu=p.apply_chat_template(batch,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True)
    n=len(batch);assert cpu['image_grid_thw'].tolist()==[[1,14,14]]*n and cpu['attention_mask'][:,-1].tolist()==[1]*n
    assert int((cpu['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum())==n*49
    data={};handles=[]
    def head_hook(i):
        def hook(_module,args):data[i]=args[0][:,-1,:].detach().float().cpu().numpy().copy()
        return hook
    def visual_hook(_module,_args,out):data['V']=out[0].reshape(n,49,2048).float().mean(1).detach().cpu().numpy().copy()
    if hooks:
        assert len(model.model.language_model.layers)==28
        for i,layer in enumerate(model.model.language_model.layers):handles.append(layer.self_attn.o_proj.register_forward_pre_hook(head_hook(i)))
        handles.append(model.model.visual.register_forward_hook(visual_hook))
    try:
        with torch.inference_mode():out=model.model(**cpu.to('cuda'),use_cache=False,return_dict=True)
        data['L']=out.last_hidden_state[:,-1,:].detach().float().cpu().numpy().copy()
    finally:
        for h in handles:h.remove()
    if hooks:data['H']=np.stack([data[i] for i in range(28)],1).reshape(n,448,128)
    prompts=p.apply_chat_template(batch,tokenize=False,add_generation_prompt=True)
    note=dict(prompts=prompts,prompt_sha256=[hashlib.sha256(v.encode()).hexdigest() for v in prompts],pixel_values_sha256=hashlib.sha256(cpu['pixel_values'].float().cpu().numpy().tobytes()).hexdigest())
    # BatchFeature.to mutates the container; integer/float input snapshots are identical on CPU after transfer.
    for key in ['input_ids','attention_mask','image_grid_thw']:data[key]=cpu[key].cpu().numpy()
    for key in ['H','V','L']:
        if key in data:assert np.isfinite(data[key]).all()
    return {k:v for k,v in data.items() if not isinstance(k,int)},note


def load_features(run,split='support'):
    tasks=read(run/'tasks.json');m=read(run/'metadata.json');out={}
    for task in tasks:
        parts={}
        for phase in (['support','query'] if split=='query' else ['support']):
            rows=read(run/(phase+'_features.json'))
            for view in ['TC','DC']:
                rr=sorted([r for r in rows if r['task_id']==task['task_id'] and r['view']==view],key=lambda r:r['positions'][0])
                for r in rr:
                    assert sha(run/r['output'])==r['output_sha256']
                    with np.load(run/r['output']) as z:
                        for key in ['H','V','L']:parts.setdefault(view+'_'+key,[]).append(z[key].copy())
        out[task['task_id']]={k:np.concatenate(v) for k,v in parts.items()}
        np.testing.assert_array_equal(out[task['task_id']]['TC_V'],out[task['task_id']]['DC_V'])
        assert out[task['task_id']]['TC_H'].shape==((100 if split=='query' else 25),448,128)
    return out


def extract(run,phase):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];b=cfg['budget'];name=phase+'_GPU';assert name not in m['stages']
    if phase=='support':assert m['status']=='registered'
    else:assert read(run/'support_screen.json')['passed'] and m['stages']['support_analysis']['status']=='completed'
    used=sum(s['elapsed_seconds'] for k,s in m['stages'].items() if k.endswith('_GPU'));remaining=b['GPU_total_seconds_including_all_loads_smokes_hashes']-used;assert remaining>0;limit(remaining)
    st=dict(status='running',command=[sys.executable,*sys.argv],images_completed=0,feature_rows_completed=0,elapsed_seconds=0);m['stages'][name]=st
    def save():st['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        verify(run,m);folder=ROOT/cfg['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for item in m['model_files']:assert sha(folder/item['name'])==item['sha256']
        torch.set_num_threads(2);torch.manual_seed(2122);torch.cuda.manual_seed_all(2122);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        st.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/(phase+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        import bitsandbytes as bnb
        from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa');model.eval();model.requires_grad_(False)
        assert not any(isinstance(x,bnb.nn.Linear4bit) for x in model.model.visual.modules());st['quantized_language_linear_layers']=sum(isinstance(x,bnb.nn.Linear4bit) for x in model.model.language_model.modules());assert st['quantized_language_linear_layers']==196
        p=processor(folder);p.tokenizer.padding_side='left';tasks=read(run/'tasks.json');reg=read(run/'images.json');pictures={};output=run/(phase+'_outputs');output.mkdir()
        def picture(key):
            if key not in pictures:
                item=reg[key];assert sha(item['path'])==item['sha256'];im=geometry(item['path']);assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==item['crop224_sha256'];pictures[key]=im
            return pictures[key]
        before=parameter_hash(model);st['all_parameter_hash_before']=before
        if phase=='query':assert before==m['stages']['support_GPU']['all_parameter_hash_before']
        smoke_batch=[message(picture(k),cfg['prompt_views']['TC']) for k in tasks[0]['image_keys'][:5]]
        plain,_=capture(model,p,smoke_batch,False);hooked,_=capture(model,p,smoke_batch);repeat,_=capture(model,p,smoke_batch)
        np.testing.assert_array_equal(plain['L'],hooked['L'])
        for key in ['H','V','L']:np.testing.assert_array_equal(hooked[key],repeat[key])
        np.savez_compressed(output/'smoke.npz',plain_L=plain['L'],**hooked)
        write(run/(phase+'_smoke.json'),dict(status='passed',nonmutating_hooks_exact=True,repeat_captures_exact=True,head_shape=list(hooked['H'].shape),output=str((output/'smoke.npz').relative_to(run)),output_sha256=sha(output/'smoke.npz')))
        records=[];positions=range(0,25,5) if phase=='support' else range(25,100,5)
        for task in tasks:
            visual={}
            for view in ['TC','DC']:
                prompt=cfg['prompt_views']['TC'] if view=='TC' else cfg['prompt_views']['DC'][task['dataset']]
                for i in positions:
                    pos=list(range(i,i+5));batch=[message(picture(task['image_keys'][j]),prompt) for j in pos];data,note=capture(model,p,batch)
                    if view=='TC':visual[i]=data['V']
                    else:np.testing.assert_array_equal(visual[i],data['V'])
                    path=output/(task['task_id']+'_'+view+f'_{i:03d}.npz');np.savez_compressed(path,**data)
                    records.append(dict(task_id=task['task_id'],dataset=task['dataset'],split=phase,view=view,positions=pos,image_keys=[task['image_keys'][j] for j in pos],output=str(path.relative_to(run)),output_sha256=sha(path),**note))
                    st['feature_rows_completed']+=5
                save()
            st['images_completed']+=25 if phase=='support' else 75
            if phase=='query':m['query_images_inferred']+=75
            save()
        write(run/(phase+'_features.json'),records);after=parameter_hash(model);assert after==before;st.update(status='completed',all_parameter_hash_after=after,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved());assert st['peak_GPU_reserved_bytes']<=5*1024**3
        m['status']=phase+'_features_ready';save();print(json.dumps(dict(phase=phase,images=st['images_completed'],GPU_seconds=st['elapsed_seconds'],peak_GiB=st['peak_GPU_reserved_bytes']/1024**3)),flush=True)
    except BaseException as error:
        st.update(status='failed',peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None);m['status']='technical_or_execution_failure';m['failures'].append(dict(stage=name,type=type(error).__name__,message=str(error)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def analyze(run,phase):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];name=phase+'_analysis';assert name not in m['stages'];limit(cfg['budget']['CPU_'+phase+'_analysis_max_seconds']);st=dict(status='running',command=[sys.executable,*sys.argv]);m['stages'][name]=st
    write(run/'metadata.json',m)
    try:
        verify(run,m);tasks=read(run/'tasks.json');features=load_features(run,phase)
        if phase=='support':
            from audit_vlm_head_evidence import official_parity
            checks=[];ids=[0,64,128,192,256,320,384,447]
            for task in tasks:
                for view in ['TC','DC']:
                    h=features[task['task_id']][view+'_H'];checks.append(official_parity(h[:,ids],np.repeat(np.arange(5),5),h[:3,ids],cfg,run/'reference/classifier.py'))
            write(run/'real_math_smoke.json',checks)
            result=support_diagnostic(tasks,features,cfg);write(run/'support_screen.json',result)
            m['status']='support_gate_passed' if result['passed'] else 'completed_pending_audit'
        else:
            assert read(run/'support_screen.json')['passed'];result=query_diagnostic(tasks,features,cfg,read(run/'support_screen.json'));write(run/'query_screen.json',result);m['status']='completed_pending_audit'
        st.update(status='completed',elapsed_seconds=time.monotonic()-start);write(run/'metadata.json',m)
        if m['status']=='completed_pending_audit':
            q=read(run/'query_screen.json') if (run/'query_screen.json').exists() else None
            summary=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,support_screen=read(run/'support_screen.json'),query_screen=q,continue_gate_met=bool(q and q['passed']),query_images_inferred=m['query_images_inferred'],GPU_seconds=sum(s['elapsed_seconds'] for k,s in m['stages'].items() if k.endswith('_GPU')),new_neural_fits=0,extra_downloads=0)
            write(run/'summary.json',summary)
        print(json.dumps(dict(phase=phase,passed=result['passed'],branches=result['branches'],CPU_seconds=st['elapsed_seconds'])),flush=True)
    except BaseException as error:
        st.update(status='failed',elapsed_seconds=time.monotonic()-start);m['status']='technical_or_execution_failure';m['failures'].append(dict(stage=name,type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',type=Path);ap.add_argument('--stage',choices=['support_GPU','support_analysis','query_GPU','query_analysis']);a=ap.parse_args()
    if a.prepare:prepare()
    elif a.stage.endswith('_GPU'):extract(a.run.resolve(),a.stage.split('_')[0])
    else:analyze(a.run.resolve(),a.stage.split('_')[0])
