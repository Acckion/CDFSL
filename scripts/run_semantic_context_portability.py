"""Bounded cache-reuse text-interface diagnosis; no new adaptation fits."""
import argparse
import contextlib
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import compare_adaptation as base
from run_atha_specificity import new_model,state_hash
from semantic_context_portability import VIEWS,prompt_strings,prompt_buffers,install,extract_text,readouts,ridge,gram_change,summarize

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/semantic_context_portability.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def prepare():
    start=time.monotonic();cfg=read(CONFIG);parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json')
    assert read(parent/'audit.json')['status']=='passed'
    assert base.sha256(ROOT/cfg['weights'])==cfg['weights_sha256']
    tasks=read(parent/'tasks.json');rows={r['task_id']:r for r in map(json.loads,(parent/'full_conditions.jsonl').read_text().splitlines())}
    second=cfg.get('technical_second_attempt');reuse={}
    if second:
        reuse={r['task_id']:r for r in map(json.loads,(ROOT/second['run']/'full_tasks.jsonl').read_text().splitlines())};assert len(reuse)==second['reuse_completed_extractions']
    assert len(tasks)==len(rows)==80
    for t in tasks:
        r=rows[t['task_id']];t['cached']={k:r[k] for k in ['output','output_sha256','adapters','adapters_sha256','initial_adapters_sha256','trained_adapters_sha256']}
        for k in ['output','adapters']:assert base.sha256(r[k])==r[k+'_sha256']
        t['prompts']=prompt_strings(t,cfg)
        if t['task_id'] in reuse:
            record=reuse[t['task_id']]
            for key in ['texts','raw_features']:assert base.sha256(record[key])==record[key+'_sha256']
            t['reuse_record']=record
        assert len(set(t['image_keys']))==100
    for d,disk in cfg['datasets'].items():
        s=pm['sources'][d];ip=ROOT/'datasets'/disk/'novel.json';mp=ip.with_name(pm['config']['manifest'])
        index,manifest=base.load_manifest(ip,mp)
        assert base.sha256(ip)==s['index_sha256'] and base.sha256(mp)==s['manifest_sha256']
        for t in [t for t in tasks if t['dataset']==d]:assert t['assignments']==manifest['episodes'][t['episode_id']]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_semantic_context_portability');run.mkdir()
    write(run/'tasks.json',tasks);shutil.copy2(parent/'images.json',run/'images.json')
    files=['scripts/run_semantic_context_portability.py','scripts/semantic_context_portability.py','scripts/audit_semantic_context_portability.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py','scripts/layer_information.py','experiments/configs/semantic_context_portability.json','docs/literature/semantic_context_portability_20261019.json']
    hashes={}
    for f in files:hashes[f]=base.sha256(ROOT/f);shutil.copy2(ROOT/f,run/Path(f).name)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=40))
    for f,h in pm['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/f)==h
    prior=cfg.get('technical_prior_attempt');prior_meta=read(ROOT/prior['run']/'metadata.json') if prior else None
    if prior:assert sum(s['seconds'] for s in prior_meta['stages'].values())==prior['GPU_seconds']
    prior_seconds=prior['GPU_seconds'] if prior else 0
    if second:
        second_meta=read(ROOT/second['run']/'metadata.json');assert sum(s['seconds'] for s in second_meta['stages'].values())==second['GPU_seconds'];prior_seconds+=second['GPU_seconds']
    meta=dict(status='frozen',config=cfg,command=[sys.executable,*sys.argv],source_hashes=hashes,imported_source_sha256=pm['imported_source_sha256'],sources=pm['sources'],parent_metadata_sha256=base.sha256(parent/'metadata.json'),parent_audit_sha256=base.sha256(parent/'audit.json'),tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],query_label_tuning=False,target_unlabeled_adaptation=False,neural_training_fits=0,prior_GPU_seconds=prior_seconds,prior_metadata_sha256=base.sha256(ROOT/prior['run']/'metadata.json') if prior else None,second_metadata_sha256=base.sha256(ROOT/second['run']/'metadata.json') if second else None)
    assert meta['CPU_prepare_seconds']<cfg['budget']['CPU_prepare_max_seconds'];write(run/'metadata.json',meta)
    print(json.dumps(dict(run=str(run),tasks=80,seconds=meta['CPU_prepare_seconds'])),flush=True)

def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    spent=sum(r['seconds'] for r in m['stages'].values())+m['prior_GPU_seconds'];remaining=cfg['budget']['GPU_total_seconds_max']-spent;assert remaining>0
    start=time.monotonic();rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    def timeout(*_):raise TimeoutError('Registered GPU wall-time cap')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(int(remaining));save()
    try:
        for f,h in m['source_hashes'].items():assert base.sha256(ROOT/f)==h==base.sha256(run/Path(f).name)
        for f,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/f)==h
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        b=cfg['budget'];torch.cuda.set_per_process_memory_fraction(b['gpu_memory_limit_gib']*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=b['minimum_free_memory_gib']*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        assert base.sha256(ROOT/cfg['weights'])==cfg['weights_sha256'];cs=torch.jit.load(str(ROOT/cfg['weights']),map_location='cpu').state_dict()
        tasks=read(run/'tasks.json');images=read(run/'images.json')
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        if stage=='smoke':tasks=[next(t for t in tasks if t['task_id']==tid) for tid in ['CropDiseases_ep00','ISIC_ep09']]
        out=run/(stage+'_outputs');out.mkdir();agreement={'initial':[0,0],'native':[0,0]}
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for t in tasks:
                tick=time.monotonic();torch.cuda.reset_peak_memory_stats();old=t['cached']
                for key in ['output','adapters']:assert base.sha256(old[key])==old[key+'_sha256']
                if stage=='full' and 'reuse_record' in t:
                    result=dict(t['reuse_record']);result['checks']=dict(result['checks']);result['checks']['native_arithmetic_base_scores_bitexact']=False
                    for key in ['texts','raw_features']:assert base.sha256(result[key])==result[key+'_sha256']
                    with np.load(result['texts']) as z:texts={k:z[k] for k in z.files}
                    with np.load(result['raw_features']) as z:raw={k:z[k] for k in z.files}
                    with np.load(old['output']) as z:cache={k:z[k] for k in ['initial_logits','native_logits','frozen_F','adapted_F']}
                    scores=readouts(raw,texts)
                    for corner,ref in [('F0_T0_base','initial'),('Ft_Tt_base','native')]:
                        np.testing.assert_array_equal(scores[corner],cache[ref+'_logits']);agreement[ref][0]+=100;agreement[ref][1]+=100
                    result['checks']['native_arithmetic_base_scores_bitexact']=True
                    scores.update(native=cache['native_logits'],initial=cache['initial_logits'],F0_ridge=ridge(cache['frozen_F']),Ft_ridge=ridge(cache['adapted_F']))
                    p=out/(t['task_id']+'_scores.npz');np.savez(p,**scores)
                    result.update(scores=str(p),scores_sha256=base.sha256(p),reused_extraction_from=cfg['technical_second_attempt']['run'],seconds=time.monotonic()-tick,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    stream.write(json.dumps(result,ensure_ascii=False)+'\n');stream.flush();rec['completed_tasks']+=1;save();del raw,texts,scores,cache;continue
                archive=torch.load(old['adapters'],map_location='cpu',weights_only=True)
                with np.load(old['output']) as cache:cache={k:cache[k] for k in ['frozen_F','adapted_F','initial_logits','native_logits']}
                with (run/(stage+'_'+t['task_id']+'_model.log')).open('w') as log,contextlib.redirect_stdout(log):model,params,initial,names=new_model(t,cs)
                assert state_hash(initial,names)==state_hash(archive['initial'],names)==old['initial_adapters_sha256']
                assert state_hash(archive['trained'],names)==old['trained_adapters_sha256'] and len(names)==145
                buffers={v:prompt_buffers(t['prompts'][v],cs['token_embedding.weight'],4) for v in VIEWS}
                tokens,prefix,suffix=buffers['base'];assert torch.equal(tokens,model.tokenized_prompts.cpu())
                assert torch.equal(prefix,initial['prompt_learner.token_prefix']) and torch.equal(suffix,initial['prompt_learner.token_suffix'])
                texts={};raw_features={};checks=dict(base_token_buffers_bitexact=True,adapter_hashes_verified=True,query_labels_passed_to_model=False,no_new_training=True)
                xs=[]
                for key in t['image_keys']:
                    item=images[key];assert base.sha256(item['path'])==item['sha256']
                    with Image.open(item['path']) as im:im.verify()
                    with Image.open(item['path']) as im:xs.append(transform(im.convert('RGB')))
                x=torch.stack(xs)
                x=x.cuda();count=100
                for state,member in [('T0','initial'),('Tt','trained')]:
                    base.restore(model,initial)
                    with torch.no_grad():
                        for name,p in model.named_parameters():
                            if name in names:p.copy_(archive[member][name])
                    assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==old[member+'_adapters_sha256']
                    install(model,buffers['base']);model.eval()
                    captured=[];captured_unit=[]
                    def capture(_m,_i,z):
                        captured.append(z.detach().cpu());captured_unit.append(F.normalize(z.detach().float(),dim=-1).cpu())
                    h=model.image_encoder.register_forward_hook(capture)
                    try:z=base.predict(model,params,x,10).numpy()[:count]
                    finally:h.remove()
                    raw_features['F0' if state=='T0' else 'Ft']=torch.cat(captured).numpy()
                    ref='initial_logits' if state=='T0' else 'native_logits';fref='frozen_F' if state=='T0' else 'adapted_F'
                    np.testing.assert_array_equal(z,cache[ref][:count]);np.testing.assert_array_equal(torch.cat(captured_unit).numpy()[:count],cache[fref][:count])
                    checks[state+'_cached_logits_and_F_bitexact']=True
                    for view in VIEWS:
                        install(model,buffers[view]);texts[state+'_'+view]=extract_text(model,params).numpy()
                    install(model,buffers['base']);np.testing.assert_array_equal(extract_text(model,params).numpy(),texts[state+'_base'])
                features={'F0':cache['frozen_F'],'Ft':cache['adapted_F']};scores={k:v[:count] for k,v in readouts(raw_features,texts).items()}
                for corner,reference in [('F0_T0_base','initial'),('Ft_Tt_base','native')]:
                    np.testing.assert_array_equal(scores[corner],cache[reference+'_logits'][:count])
                    a=scores[corner].argmax(1);bref=cache[reference+'_logits'][:count].argmax(1);agreement[reference][0]+=int((a==bref).sum());agreement[reference][1]+=len(a)
                checks['native_arithmetic_base_scores_bitexact']=True
                result=dict(task_id=t['task_id'],dataset=t['dataset'],checks=checks,token_lengths={v:buffers[v][0].argmax(-1).tolist() for v in VIEWS},seconds=time.monotonic()-tick,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                assert result['peak_GPU_reserved_bytes']<=cfg['budget']['gpu_memory_limit_gib']*1024**3
                if stage=='full':
                    scores.update(native=cache['native_logits'],initial=cache['initial_logits'],F0_ridge=ridge(features['F0']),Ft_ridge=ridge(features['Ft']))
                    for name,a in scores.items():assert a.shape==(100,5) and np.isfinite(a).all()
                    for name,data in [('texts',texts),('raw_features',raw_features),('scores',scores)]:
                        p=out/(t['task_id']+'_'+name+'.npz');np.savez(p,**data);result[name]=str(p);result[name+'_sha256']=base.sha256(p)
                    result['text_gram_change']={s:{v:gram_change(texts,s,v) for v in VIEWS[1:]} for s in ['T0','Tt']}
                stream.write(json.dumps(result,ensure_ascii=False)+'\n');stream.flush();rec['completed_tasks']+=1;save()
                del model,initial,archive,texts,scores,buffers,cache,features,raw_features,x;params.aux_container={};gc.collect();torch.cuda.empty_cache()
        rec['base_prediction_agreement']={k:n/total for k,(n,total) in agreement.items()}
        assert min(rec['base_prediction_agreement'].values())>=cfg['technical']['base_prediction_agreement_with_cached_native_and_initial_min']
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,seconds=rec['seconds'],tasks=rec['completed_tasks'],agreement=rec['base_prediction_agreement'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.alarm(0)

def summary(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['stages']['full']['status']=='completed';tasks=read(run/'tasks.json');rows=[]
    records=list(map(json.loads,(run/'full_tasks.jsonl').read_text().splitlines()));assert len(records)==len(tasks)==80
    # Label access occurs here, after all80 fixed-view outputs are frozen.
    for t,r in zip(tasks,records):
        assert t['task_id']==r['task_id'] and base.sha256(r['scores'])==r['scores_sha256']
        with np.load(r['scores']) as z:acc={k:float((z[k][25:].argmax(1)==np.repeat(np.arange(5),15)).mean()) for k in z.files}
        rows.append(dict(task_id=t['task_id'],dataset=t['dataset'],accuracy=acc,text_gram_change=r['text_gram_change']))
    write(run/'per_episode.json',rows);s=summarize(rows,m['config']);s['CPU_summary_seconds']=time.monotonic()-start;write(run/'summary.json',s)
    print(json.dumps(dict(primary_deltas=s['primary_deltas'],gate=s['utility_gate_passed'],secondary=s['secondary_excess_generic_penalty'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summary(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
