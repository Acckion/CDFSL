"""One bounded, predeclared synthetic criterion-composition diagnosis."""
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
from PIL import Image,ImageDraw
import torch
from multiimage_support import sha,geometry,probability
from run_multiimage_support import processor,infer,parameter_hash
from controlled_criterion_binding import render,registry,plan,probe_messages,measured_features,summarize

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/controlled_criterion_binding.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def limit(seconds):
    def timeout(*_):raise TimeoutError(f'Predeclared wall cap {seconds}s')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)


def prepare():
    start=time.monotonic();cfg=read(CONFIG);limit(cfg['budget']['CPU_prepare_max_seconds'])
    old=read(ROOT/cfg['previous_model_run']/'metadata.json');assert read(ROOT/cfg['previous_model_run']/'audit.json')['status']=='passed'
    folder=ROOT/cfg['model_folder'];manifest=read(folder/'download_manifest.json');assert manifest['revision']==cfg['model_revision']
    for item in manifest['files']:assert sha(folder/item['name'])==item['sha256']
    for name,version in [('transformers','4.57.1'),('accelerate','1.11.0'),('bitsandbytes','0.48.1')]:assert importlib.metadata.version(name)==version
    reg=registry(cfg);probes=plan(reg);p=processor(folder);ids=[p.tokenizer.encode(x,add_special_tokens=False) for x in 'ABCDE']
    assert all(len(v)==1 for v in ids) and len({v[0] for v in ids})==5
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_controlled_criterion_binding');run.mkdir();(run/'images').mkdir()
    pictures={};sheet=Image.new('RGB',(5*140,5*164),'white');draw=ImageDraw.Draw(sheet)
    for i,item in enumerate(reg['images']):
        path=run/'images'/(item['id']+'.png');render(item['color'],item['shape'],cfg).save(path)
        item.update(path=str(path),sha256=sha(path));pictures[item['id']]=geometry(path)
        item['crop224_sha256']=hashlib.sha256(np.asarray(pictures[item['id']]).tobytes()).hexdigest()
        x=(i%5)*140;y=(i//5)*164;sheet.paste(pictures[item['id']].resize((140,140)),(x,y));draw.text((x+3,y+142),item['id']+' '+item['split'],fill='black')
    sheet.save(run/'contact_sheet.png')
    assert len(reg['support_order'])==20 and len(reg['query_order'])==5 and not set(reg['support_order'])&set(reg['query_order'])
    lookup={v['id']:v for v in reg['images']}
    for attr in ['color','shape']:assert np.bincount([lookup[k][attr] for k in reg['support_order']]).tolist()==[4]*5
    shapes={}
    for kind in ['single_fact','context_fact','oracle_table','visual_icl']:
        sample=next(v for v in probes if v['kind']==kind);msg=probe_messages(sample,reg,pictures,cfg)
        native=p.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
        grids=native.get('image_grid_thw',torch.empty((0,3),dtype=torch.int64));n=1 if kind=='single_fact' else 0 if kind=='oracle_table' else 21
        assert grids.tolist()==[[1,14,14]]*n
        assert int((native['input_ids']==p.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum())==n*49
        shapes[kind]={k:list(v.shape) for k,v in native.items()}
    paths=['scripts/controlled_criterion_binding.py','scripts/run_controlled_criterion_binding.py','scripts/audit_controlled_criterion_binding.py','scripts/multiimage_support.py','scripts/run_multiimage_support.py',str(CONFIG.relative_to(ROOT)),'docs/literature/controlled_evidence_interface_20261019.json']
    hashes={}
    for path in paths:hashes[path]=sha(ROOT/path);shutil.copy2(ROOT/path,run/Path(path).name)
    write(run/'registry.json',reg);write(run/'probes.json',probes)
    for name,args in [('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze']),('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff'])]:
        (run/name).write_bytes(subprocess.check_output(args,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes=hashes,registry_sha256=sha(run/'registry.json'),probes_sha256=sha(run/'probes.json'),
           previous_metadata_sha256=sha(ROOT/cfg['previous_model_run']/'metadata.json'),previous_audit_sha256=sha(ROOT/cfg['previous_model_run']/'audit.json'),
           imported_source_sha256=old['imported_source_sha256'],model_files=manifest['files'],model_manifest_sha256=sha(folder/'download_manifest.json'),
           code_token_ids=[v[0] for v in ids],python=sys.version,torch=torch.__version__,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],
           CPU_prepare_seconds=time.monotonic()-start,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
           new_neural_fits=0,extra_downloads=0,target_domain_images_or_labels_used=False,baseline_parameters_changed=False,stages={},failures=[])
    write(run/'CPU_smoke.json',dict(status='passed',input_shapes=shapes,images=25,support=20,queries=5,code_token_ids=m['code_token_ids']))
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def execute(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];budget=cfg['budget'];assert m['status']=='registered' and not m['stages'];limit(budget['GPU_total_seconds_including_model_load_smoke_and_parameter_hashes'])
    stage=dict(status='running',command=[sys.executable,*sys.argv],completed_forwards=0);m['stages']['diagnostic']=stage
    def save():stage['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for path,h in m['source_hashes'].items():assert sha(ROOT/path)==h==sha(run/Path(path).name)
        for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h
        assert sha(run/'registry.json')==m['registry_sha256'] and sha(run/'probes.json')==m['probes_sha256']
        folder=ROOT/cfg['model_folder'];assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for item in m['model_files']:assert sha(folder/item['name'])==item['sha256']
        torch.set_num_threads(2);torch.manual_seed(cfg['model_seed']);torch.cuda.manual_seed_all(cfg['model_seed'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(budget['GPU_memory_limit_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=budget['minimum_free_GiB']*1024**3
        stage.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        import bitsandbytes as bnb
        from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        model.eval();model.requires_grad_(False)
        assert not any(isinstance(x,bnb.nn.Linear4bit) for x in model.model.visual.modules())
        stage['quantized_language_linear_layers']=sum(isinstance(x,bnb.nn.Linear4bit) for x in model.model.language_model.modules());assert stage['quantized_language_linear_layers']>0
        p=processor(folder);ids=m['code_token_ids'];reg=read(run/'registry.json');pictures={}
        for item in reg['images']:
            assert sha(item['path'])==item['sha256'];pictures[item['id']]=geometry(item['path'])
            assert hashlib.sha256(np.asarray(pictures[item['id']]).tobytes()).hexdigest()==item['crop224_sha256']
        output=run/'outputs';output.mkdir();before=parameter_hash(model);stage['all_parameter_hash_before']=before
        smoke=[]
        for name,content in [('text',[dict(type='text',text='Reply exactly with the single capital letter A.')]),('image',[dict(type='image',image=next(iter(pictures.values()))),dict(type='text',text='Reply exactly with the single capital letter A.')])]:
            msg=[dict(role='user',content=content)];logits,note=infer(model,p,msg,ids)
            assert int(logits.argmax())==ids[0],('Technical single-letter output smoke',name,note['top_token_text'])
            path=output/('smoke_'+name+'.npz');np.savez_compressed(path,logits=logits,input_ids=note.pop('input_ids'),attention_mask=note.pop('attention_mask'),image_grid_thw=note.pop('image_grid_thw'))
            smoke.append(dict(kind=name,output=str(path.relative_to(run)),output_sha256=sha(path),**note))
            if name=='image':
                replay,_=infer(model,p,msg,ids);np.testing.assert_array_equal(logits,replay)
        write(run/'smoke.json',dict(status='passed',cases=smoke,repeated_image_logits_exact=True));stage['smoke_passed']=True;save()
        records=[]
        with (run/'predictions.jsonl').open('x') as stream:
            for probe in read(run/'probes.json'):
                msg=probe_messages(probe,reg,pictures,cfg);logits,note=infer(model,p,msg,ids);mapping=cfg['label_maps'][probe['map_index']]
                probs,mass=probability(logits,ids,mapping);path=output/(probe['probe_id']+'.npz')
                np.savez_compressed(path,logits=logits,input_ids=note.pop('input_ids'),attention_mask=note.pop('attention_mask'),image_grid_thw=note.pop('image_grid_thw'))
                row=dict(**probe,canonical_probabilities=probs.tolist(),canonical_prediction=int(probs.argmax()),native_code_probability_mass=mass,
                         output=str(path.relative_to(run)),output_sha256=sha(path),**note)
                stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();records.append(row);stage['completed_forwards']+=1
                if stage['completed_forwards']%10==0:save()
        np.savez_compressed(run/'measured_facts.npz',features=measured_features(records,reg))
        result=summarize(records,reg,cfg);after=parameter_hash(model);assert after==before
        stage.update(status='completed',all_parameter_hash_after=after,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved());assert stage['peak_GPU_reserved_bytes']<=budget['GPU_memory_limit_GiB']*1024**3
        m['status']='completed_pending_audit';save();result.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),GPU_seconds=stage['elapsed_seconds'],config=cfg)
        write(run/'summary.json',result);print(json.dumps({k:result[k] for k in ['accuracy','measured_fact_ridge_accuracy','continue_gate_met','GPU_seconds']}),flush=True)
    except BaseException as error:
        stage.update(status='failed',peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None)
        m['failures'].append(dict(stage='diagnostic',type=type(error).__name__,message=str(error)));m['status']='technical_or_execution_failure';save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',type=Path);args=ap.parse_args()
    if args.prepare:prepare()
    else:execute(args.run.resolve())
