"""Bounded unary evidence diagnosis: support gate precedes any query inference."""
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
from semantic_compatibility_evidence import TOKENS,message,logsumexp,contrast,support_screen,query_summary

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/semantic_compatibility_evidence.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Predeclared wall cap {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)


def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);source=ROOT/cfg['source_run'];old=read(source/'metadata.json')
    assert read(source/'audit.json')['status']=='passed';oldmodel=ROOT/cfg['previous_model_run'];assert read(oldmodel/'audit.json')['status']=='passed'
    folder=ROOT/cfg['model_folder'];manifest=read(folder/'download_manifest.json');assert manifest['revision']==cfg['model_revision']
    for item in manifest['files']:assert sha(folder/item['name'])==item['sha256']
    for name,version in [('transformers','4.57.1'),('accelerate','1.11.0'),('bitsandbytes','0.48.1')]:assert importlib.metadata.version(name)==version
    rows={v['task_id']:v for v in [json.loads(line) for line in (source/'full_conditions.jsonl').read_text().splitlines()]}
    tasks=[t for t in read(source/'tasks.json') if t['episode_id'] in cfg['episode_ids']];assert len(tasks)==8
    registry=read(source/'images.json');images={}
    from torchvision import transforms
    native=transforms.Compose([transforms.Resize([257,257],interpolation=transforms.InterpolationMode.BILINEAR),transforms.CenterCrop(224)])
    for task in tasks:
        task['cached']=rows[task['task_id']]
        for key in ['output','adapters']:assert sha(task['cached'][key])==task['cached'][key+'_sha256']
        assert len(task['image_keys'])==len(set(task['image_keys']))==100 and len(task['class_names'])==5
        for key in task['image_keys']:
            if key in images:continue
            item=registry[key];assert sha(item['path'])==item['sha256']
            with Image.open(item['path']) as im:im.verify()
            im=geometry(item['path'])
            with Image.open(item['path']) as original:np.testing.assert_array_equal(np.asarray(im),np.asarray(native(original.convert('RGB'))))
            images[key]=dict(**item,crop224_sha256=hashlib.sha256(np.asarray(im).tobytes()).hexdigest())
    p=processor(folder);p.tokenizer.padding_side='left';ids=[p.tokenizer.encode(v,add_special_tokens=False) for v in TOKENS]
    assert all(len(v)==1 for v in ids) and len({v[0] for v in ids})==4
    dummy=Image.new('RGB',(224,224),(120,130,140));batch=[message(dummy,c,cfg) for c in tasks[0]['class_names']]
    inp=p.apply_chat_template(batch,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True)
    assert inp['image_grid_thw'].tolist()==[[1,14,14]]*5 and int((inp['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum())==245
    assert inp['attention_mask'][:,-1].tolist()==[1]*5
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_semantic_compatibility_evidence');run.mkdir()
    paths=['scripts/semantic_compatibility_evidence.py','scripts/run_semantic_compatibility_evidence.py','scripts/audit_semantic_compatibility_evidence.py','scripts/task_scale.py','scripts/multiimage_support.py','scripts/run_multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/semantic_compatibility_evidence_20261019.json'];hashes={}
    for path in paths:hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images)
    for name,args in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff'])]:
        (run/name).write_bytes(subprocess.check_output(args,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=hashes,tasks_sha256=sha(run/'tasks.json'),images_sha256=sha(run/'images.json'),
           source_metadata_sha256=sha(source/'metadata.json'),source_audit_sha256=sha(source/'audit.json'),source_images_sha256=sha(source/'images.json'),
           source_provenance=old['sources'],imported_source_sha256=old['imported_source_sha256'],previous_model_metadata_sha256=sha(oldmodel/'metadata.json'),previous_model_audit_sha256=sha(oldmodel/'audit.json'),
           model_files=manifest['files'],model_manifest_sha256=sha(folder/'download_manifest.json'),binary_token_ids=[v[0] for v in ids],python=sys.version,torch=torch.__version__,numpy=np.__version__,
           CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           stages={},failures=[],new_neural_fits=0,extra_downloads=0,query_images_inferred=0,baseline_parameters_changed=False)
    write(run/'CPU_smoke.json',dict(status='passed',geometry_matches_native=True,binary_token_ids=m['binary_token_ids'],batch5_input_shapes={k:list(v.shape) for k,v in inp.items()},merged_tokens=245,padding_side='left'))
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def infer_batch(model,p,msg,ids):
    prompts=p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    cpu=p.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True)
    n=len(msg);assert n==5 and cpu['attention_mask'][:,-1].tolist()==[1]*5
    grids=cpu.get('image_grid_thw',torch.empty((0,3),dtype=torch.int64));count=len(grids)
    assert count in [0,5] and grids.tolist()==[[1,14,14]]*count
    assert int((cpu['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum())==49*count
    note=dict(prompts=prompts,prompt_sha256=[hashlib.sha256(v.encode()).hexdigest() for v in prompts],input_ids=cpu['input_ids'].numpy(),attention_mask=cpu['attention_mask'].numpy(),image_grid_thw=grids.numpy(),pixel_values_sha256=hashlib.sha256(cpu['pixel_values'].numpy().tobytes()).hexdigest() if count else None)
    with torch.inference_mode():logits=model(**cpu.to('cuda'),use_cache=False,logits_to_keep=1,return_dict=True).logits[:,-1].float().cpu().numpy()
    assert logits.shape[0]==5 and np.isfinite(logits).all()
    note.update(top_token_ids=logits.argmax(1).tolist(),top_token_texts=[p.tokenizer.decode([int(v)]) for v in logits.argmax(1)])
    return logits,note


def save_output(path,logits,note,ids,full=False):
    selected=logits[:,ids];lognorm=logsumexp(logits)
    data=dict(selected_logits=selected,full_vocabulary_logsumexp=lognorm,input_ids=note.pop('input_ids'),attention_mask=note.pop('attention_mask'),image_grid_thw=note.pop('image_grid_thw'))
    if full:data['logits']=logits
    np.savez_compressed(path,**data)
    mass=np.exp(logsumexp(selected)-lognorm)
    return selected,mass


def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];b=cfg['budget'];assert m['status']=='registered' and not m['stages'];limit(b['GPU_total_seconds_including_load_smoke_and_hashes'])
    st=dict(status='running',command=[sys.executable,*sys.argv],support_images_completed=0,query_images_completed=0);m['stages']['diagnostic']=st
    def save():st['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
        folder=ROOT/cfg['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for item in m['model_files']:assert sha(folder/item['name'])==item['sha256']
        torch.set_num_threads(2);torch.manual_seed(2122);torch.cuda.manual_seed_all(2122);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        st.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        import bitsandbytes as bnb
        from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa');model.eval();model.requires_grad_(False)
        assert not any(isinstance(x,bnb.nn.Linear4bit) for x in model.model.visual.modules());st['quantized_language_linear_layers']=sum(isinstance(x,bnb.nn.Linear4bit) for x in model.model.language_model.modules());assert st['quantized_language_linear_layers']>0
        p=processor(folder);p.tokenizer.padding_side='left';ids=m['binary_token_ids'];tasks=read(run/'tasks.json');reg=read(run/'images.json');pictures={};output=run/'outputs';output.mkdir()
        def picture(key):
            if key not in pictures:
                item=reg[key];assert sha(item['path'])==item['sha256'];im=geometry(item['path']);assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==item['crop224_sha256'];pictures[key]=im
            return pictures[key]
        before=parameter_hash(model);st['all_parameter_hash_before']=before
        smoke=[];expected=['yes','no','yes','no','yes'];im=picture(tasks[0]['image_keys'][0])
        for kind in ['text','image']:
            batch=[]
            for word in expected:
                content=[] if kind=='text' else [dict(type='image',image=im)]
                content.append(dict(type='text',text=f'Reply exactly with the single lowercase word {word}.'));batch.append([dict(role='user',content=content)])
            logits,note=infer_batch(model,p,batch,ids)
            assert all(v in [ids[0],ids[1]] if word=='yes' else v in [ids[2],ids[3]] for v,word in zip(logits.argmax(1),expected)),('Binary technical smoke',kind,note['top_token_texts'])
            path=output/('smoke_'+kind+'.npz');save_output(path,logits,note,ids,True);smoke.append(dict(kind=kind,output=str(path.relative_to(run)),output_sha256=sha(path),**note))
        first=[message(im,c,cfg) for c in tasks[0]['class_names']];logits,_=infer_batch(model,p,first,ids);replay,_=infer_batch(model,p,first,ids);np.testing.assert_array_equal(logits,replay)
        reversed_logits,_=infer_batch(model,p,list(reversed(first)),ids);err=float(np.max(abs(logits[:,ids]-reversed_logits[::-1,ids])));assert err<=.03125
        write(run/'smoke.json',dict(status='passed',cases=smoke,repeated_semantic_batch_exact=True,class_batch_reversal_selected_logit_max_error=err));st['smoke_passed']=True;save()
        records=[]
        with (run/'predictions.jsonl').open('x') as stream:
            def run_positions(split):
                positions=range(25) if split=='support' else range(25,100)
                for task in tasks:
                    for i in positions:
                        batch=[message(picture(task['image_keys'][i]),c,cfg) for c in task['class_names']];logits,note=infer_batch(model,p,batch,ids)
                        path=output/(task['task_id']+f'_{i:03d}.npz');sel,mass=save_output(path,logits,note,ids,full=i==0)
                        row=dict(task_id=task['task_id'],dataset=task['dataset'],split=split,position=i,image_key=task['image_keys'][i],contrast=contrast(sel).tolist(),binary_mass=mass.tolist(),output=str(path.relative_to(run)),output_sha256=sha(path),**note)
                        stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();records.append(row);st[split+'_images_completed']+=1
                        if split=='query':m['query_images_inferred']+=1
                        if (st['support_images_completed']+st['query_images_completed'])%25==0:save()
            run_positions('support');gate=support_screen(records,tasks,cfg);write(run/'support_screen.json',gate);st['support_gate_passed']=gate['passed'];save()
            if gate['passed']:run_positions('query')
        result=dict(scope=cfg['scope'],support_screen=gate,query_screen=query_summary(records,tasks,cfg) if gate['passed'] else None,
                    continue_gate_met=gate['passed'] and False,query_images_inferred=m['query_images_inferred'],new_neural_fits=0,extra_downloads=0,config=cfg,run=str(run.relative_to(ROOT)))
        if result['query_screen'] is not None:result['continue_gate_met']=result['query_screen']['passed']
        after=parameter_hash(model);assert before==after;st.update(status='completed',all_parameter_hash_after=after,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved());assert st['peak_GPU_reserved_bytes']<=5*1024**3
        m['status']='completed_pending_audit';save();result.update(status='pending_independent_audit',GPU_seconds=st['elapsed_seconds']);write(run/'summary.json',result)
        print(json.dumps(dict(support_gate=gate['passed'],support_LOO=gate['by_dataset_VLM_LOO_accuracy'],query_images=m['query_images_inferred'],continue_gate_met=result['continue_gate_met'],GPU_seconds=st['elapsed_seconds'])),flush=True)
    except BaseException as error:
        st.update(status='failed',peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None);m['status']='technical_or_execution_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',type=Path);a=ap.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve())
