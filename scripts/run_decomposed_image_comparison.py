"""One bounded frozen observer job; support gate precedes original queries."""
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
from decomposed_image_comparison import representative,unit,logsum,pair_scores,screen,query_summary

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/decomposed_image_comparison.json'
TOKENS=['yes','Yes','no','No']
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Predeclared wall cap {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)


def message(a,b,prompt):
    return [dict(role='user',content=[dict(type='image',image=a),dict(type='image',image=b),dict(type='text',text=prompt)])]


def pairs(case,task):
    result=[];query=task['image_keys'][case['position']]
    for medoid in case['representatives']:
        ref=task['image_keys'][medoid];result.extend([(ref,query),(query,ref)])
    return result


def inputs(p,ordered,prompt,pixels):
    dummy=Image.new('RGB',(224,224));msgs=[message(dummy,dummy,prompt) for _ in ordered];prompts=p.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    expanded=[s.replace('<|image_pad|>','<|image_pad|>'*49) for s in prompts];cpu=p.tokenizer(expanded,padding=True,return_tensors='pt');cpu['pixel_values']=torch.from_numpy(np.concatenate([pixels[k] for pair in ordered for k in pair]));cpu['image_grid_thw']=torch.tensor([[1,14,14]]*(2*len(ordered)))
    assert cpu['attention_mask'][:,-1].tolist()==[1]*len(ordered) and int((cpu['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum())==98*len(ordered)
    return cpu,prompts


def visual_cache(source,task):
    data=[]
    for phase in ['support','query']:
        rows=sorted([r for r in read(source/(phase+'_features.json')) if r['task_id']==task['task_id'] and r['view']=='DC'],key=lambda r:r['positions'][0])
        for r in rows:
            assert sha(source/r['output'])==r['output_sha256']
            with np.load(source/r['output']) as z:data.append(z['V'].copy())
    out=np.concatenate(data);assert out.shape==(100,2048);return out


def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds']);source=ROOT/cfg['source_run'];old=read(source/'metadata.json');previous=read(source/'summary.json');assert old['status']==previous['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    for path,h in old['source_hashes'].items():assert sha(ROOT/path)==h
    for path,h in old['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
    folder=ROOT/cfg['model_folder'];manifest=read(folder/'download_manifest.json');assert manifest['revision']==cfg['model_revision']
    for item in manifest['files']:assert sha(folder/item['name'])==item['sha256']
    for name,version in [('transformers','4.57.1'),('accelerate','1.11.0'),('bitsandbytes','0.48.1')]:assert importlib.metadata.version(name)==version
    tasks=read(source/'tasks.json');assert len(tasks)==8 and {t['dataset'] for t in tasks}==set(cfg['datasets']);registry=read(source/'images.json');images={};plans=[];features={};pictures={};pixels={}
    p=processor(folder);p.tokenizer.padding_side='left';ids=[p.tokenizer.encode(x,add_special_tokens=False) for x in TOKENS];assert all(len(x)==1 for x in ids) and len({x[0] for x in ids})==4
    for task in tasks:
        tid=task['task_id'];features[tid]=visual_cache(source,task)
        for key in ['output','adapters']:assert sha(task['cached'][key])==task['cached'][key+'_sha256']
        for split,positions in [('support',range(25)),('query',cfg['conditional_query']['positions'])]:
            for i in positions:
                reps=representative(features[tid],i);v=unit(features[tid]);plans.append(dict(case_id=tid+f'_{split}_{i:03d}',task_id=tid,dataset=task['dataset'],split=split,position=i,representatives=reps,cosine_scores=(v[reps]@v[i]).tolist()))
                key=task['image_keys'][i]
                if key in images:continue
                item=registry[key];assert sha(item['path'])==item['sha256']
                with Image.open(item['path']) as im:im.verify()
                im=geometry(item['path']);assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==item['crop224_sha256'];images[key]=item;pictures[key]=im;pixels[key]=p.image_processor(images=[im],return_tensors='pt')['pixel_values'].numpy()
    # Every task, both support/query sampled inputs: full native processor equality.
    checks=[]
    for task in tasks:
        for split in ['support','query']:
            case=next(c for c in plans if c['task_id']==task['task_id'] and c['split']==split);ordered=pairs(case,task);prompt=cfg['prompts'][task['dataset']];cached,_=inputs(p,ordered,prompt,pixels)
            native=p.apply_chat_template([message(pictures[a],pictures[b],prompt) for a,b in ordered],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',padding=True)
            assert set(cached)==set(native)
            for key in native:np.testing.assert_array_equal(cached[key].numpy(),native[key].numpy())
            checks.append(dict(case_id=case['case_id'],all_native_input_keys_exact=list(native.keys())))
    # Global execution order: all support, then conditional original query cases.
    plans.sort(key=lambda c:(c['split']=='query',next(i for i,t in enumerate(tasks) if t['task_id']==c['task_id']),c['position']))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_decomposed_image_comparison');run.mkdir();(run/'pixels').mkdir()
    for j,(key,pix) in enumerate(pixels.items()):
        path=run/'pixels'/f'{j:04d}.npy';np.save(path,pix);images[key]=dict(**images[key],pixel_cache=str(path.relative_to(run)),pixel_cache_sha256=sha(path))
    for tid,v in features.items():np.savez_compressed(run/(tid+'_visual.npz'),V=v)
    paths=['scripts/decomposed_image_comparison.py','scripts/run_decomposed_image_comparison.py','scripts/audit_decomposed_image_comparison.py','scripts/multiimage_support.py','scripts/run_multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/decomposed_image_comparison_20261019.json'];hashes={}
    for path in paths:hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images);write(run/'plan.json',plans);write(run/'CPU_smoke.json',dict(status='passed',native_input_parity_cases=checks))
    for name,args in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff'])]:(run/name).write_bytes(subprocess.check_output(args,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=hashes,registry_hashes={n:sha(run/n) for n in ['tasks.json','images.json','plan.json']},visual_hashes={t['task_id']:sha(run/(t['task_id']+'_visual.npz')) for t in tasks},source_run_hashes={n:sha(source/n) for n in ['metadata.json','audit.json','tasks.json','images.json','summary.json','support_features.json','query_features.json']},source_provenance=old['source_provenance'],imported_source_sha256=old['imported_source_sha256'],source_model_parameter_hash=old['stages']['support_GPU']['all_parameter_hash_before'],model_manifest_sha256=sha(folder/'download_manifest.json'),model_files=manifest['files'],binary_token_ids=[x[0] for x in ids],python=sys.version,torch=torch.__version__,numpy=np.__version__,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],query_images_inferred=0,new_neural_fits=0,extra_model_downloads=0,baseline_parameters_changed=False)
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def infer(model,p,ordered,prompt,pixels):
    cpu,prompts=inputs(p,ordered,prompt,pixels);note=dict(prompts=prompts,prompt_sha256=[hashlib.sha256(x.encode()).hexdigest() for x in prompts],input_ids=cpu['input_ids'].numpy(),attention_mask=cpu['attention_mask'].numpy(),image_grid_thw=cpu['image_grid_thw'].numpy(),pixel_values_sha256=hashlib.sha256(cpu['pixel_values'].numpy().tobytes()).hexdigest())
    with torch.inference_mode():out=model(**cpu.to('cuda'),use_cache=False,logits_to_keep=1,return_dict=True).logits[:,-1].float().cpu().numpy()
    assert out.shape[0]==10 and np.isfinite(out).all();return out,note


def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered';limit(cfg['budget']['GPU_total_seconds_including_load_smokes_hashes_and_support_analysis']);st=dict(status='running',command=[sys.executable,*sys.argv],support_cases_completed=0,query_cases_completed=0);m['stages']['diagnostic']=st
    def save():st['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        for name,h in m['registry_hashes'].items():assert sha(run/name)==h
        for name,h in m['source_run_hashes'].items():assert sha(ROOT/cfg['source_run']/name)==h
        folder=ROOT/cfg['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for item in m['model_files']:assert sha(folder/item['name'])==item['sha256']
        tasks=read(run/'tasks.json');lookup={t['task_id']:t for t in tasks};plan=read(run/'plan.json');reg=read(run/'images.json');pixels={}
        for key,item in reg.items():assert sha(item['path'])==item['sha256'] and sha(run/item['pixel_cache'])==item['pixel_cache_sha256'];pixels[key]=np.load(run/item['pixel_cache'])
        torch.set_num_threads(2);torch.manual_seed(2122);torch.cuda.manual_seed_all(2122);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        st.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        import bitsandbytes as bnb
        from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa');model.eval();model.requires_grad_(False)
        assert not any(isinstance(x,bnb.nn.Linear4bit) for x in model.model.visual.modules());assert sum(isinstance(x,bnb.nn.Linear4bit) for x in model.model.language_model.modules())==196
        before=parameter_hash(model);assert before==m['source_model_parameter_hash'];st['all_parameter_hash_before']=before;p=processor(folder);p.tokenizer.padding_side='left';ids=m['binary_token_ids'];output=run/'outputs';output.mkdir()
        first=plan[0];task=lookup[first['task_id']];ordered=pairs(first,task);prompt=cfg['prompts'][task['dataset']]
        forced,_=infer(model,p,ordered,'Reply with exactly one lowercase word: yes.',pixels);assert all(int(v) in ids[:2] for v in forced.argmax(1))
        actual,note=infer(model,p,ordered,prompt,pixels);repeat,_=infer(model,p,ordered,prompt,pixels);np.testing.assert_array_equal(actual,repeat)
        np.savez_compressed(output/'smoke.npz',logits=actual,input_ids=note['input_ids'],attention_mask=note['attention_mask'],image_grid_thw=note['image_grid_thw']);write(run/'smoke.json',dict(status='passed',native_forced_binary_format=True,repeated_semantic_batch_bit_exact=True,batch_size=10,image_count=20,image_tokens=980,output_sha256=sha(output/'smoke.npz')));st['smoke_passed']=True;save()
        records=[];previous=read(ROOT/cfg['source_run']/'summary.json')
        with (run/'predictions.jsonl').open('x') as stream:
            def run_split(split):
                for case in [c for c in plan if c['split']==split]:
                    task=lookup[case['task_id']];logits,note=infer(model,p,pairs(case,task),cfg['prompts'][task['dataset']],pixels);selected=logits[:,ids];norm=logsum(logits);pair,raw=pair_scores(selected);mass=np.exp(logsum(selected)-norm);path=output/(case['case_id']+'.npz');data=dict(selected_logits=selected,full_vocabulary_logsumexp=norm)
                    for key in ['input_ids','attention_mask','image_grid_thw']:data[key]=note.pop(key)
                    if case['position'] in [0,25]:data['logits']=logits
                    np.savez_compressed(path,**data);row=dict(**case,pair_scores=pair.tolist(),raw_yes_scores=raw.tolist(),binary_mass=mass.tolist(),output=str(path.relative_to(run)),output_sha256=sha(path),**note);records.append(row);stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();st[split+'_cases_completed']+=1
                    if split=='query':m['query_images_inferred']+=1
                    if (st['support_cases_completed']+st['query_cases_completed'])%25==0:save()
            run_split('support');support=screen(records,tasks,previous,cfg);write(run/'support_screen.json',support);st['support_gate_passed']=support['passed'];save()
            if support['passed']:run_split('query')
        query=query_summary(records,tasks,previous,cfg) if support['passed'] else None;after=parameter_hash(model);assert before==after;st.update(status='completed',all_parameter_hash_after=after,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved());assert st['peak_GPU_reserved_bytes']<=5*1024**3;m['status']='completed_pending_audit';save()
        summary=dict(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,support_screen=support,query_screen=query,continue_gate_met=bool(query and query['passed']),query_images_inferred=m['query_images_inferred'],GPU_seconds=st['elapsed_seconds'],new_neural_fits=0,extra_model_downloads=0);write(run/'summary.json',summary);print(json.dumps(dict(support_passed=support['passed'],support_accuracy=support['by_dataset_accuracy'],query_cases=m['query_images_inferred'],continue_gate_met=summary['continue_gate_met'],GPU_seconds=st['elapsed_seconds'])),flush=True)
    except BaseException as error:
        st.update(status='failed',peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None);m['status']='technical_or_execution_failure';m['failures'].append(dict(type=type(error).__name__,message=str(error)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',type=Path);a=ap.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve())
