"""Bounded same-teacher input probe. GPU construction never receives query labels."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from run_kd_readout_replication import ROOT,read,write,sha,timer

CONFIG=ROOT/'experiments/configs/teacher_contrast_replication.json'


def heads(features):
    x=features.astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True)
    mus=[];scales=[];weights=[];scores=[]
    for f in range(5):
        train=np.array([i for i in range(25) if i%5!=f]);mu=x[train].mean(0)
        scale=np.sqrt(np.mean(np.sum((x[train]-mu)**2,axis=1)))
        a=(x[train]-mu)/scale;y=np.eye(5)[train//5]-.2
        w=a.T@np.linalg.solve(a@a.T+.8*np.eye(20),y)
        mus.append(mu);scales.append(scale);weights.append(w);scores.append((x-mu)/scale@w+.2)
    return np.array(mus),np.array(scales),np.array(weights),np.array(scores)


def active(scores):
    z=scores.mean(0)
    for i in range(25):z[i]=scores[i%5,i]
    return z


def select_pairs(native,z):
    a=native.argmax(1);other=z.copy();other[np.arange(len(z)),a]=-np.inf
    b=other.argmax(1);pair=np.stack([a,b],1)
    direction=np.where(z[np.arange(len(z)),a]>=z[np.arange(len(z)),b],1.,-1.)
    return pair,direction


def contributions(tokens,global_feature,mu,scale,w,z,pair,direction):
    maps=[]
    for i in range(len(tokens)):
        a,b=pair[i];folds=[i%5] if i<25 else list(range(5))
        coefficient=np.mean([(w[f,:,a]-w[f,:,b])/scale[f] for f in folds],axis=0)
        value=tokens[i].astype(float)@coefficient*direction[i]/(49*np.linalg.norm(global_feature[i].astype(float)))
        target=direction[i]*(z[i,a]-z[i,b])
        value+=(target-value.sum())/49
        assert abs(value.sum()-target)<1e-11
        maps.append(value)
    return np.array(maps)


def mask_view(image,positions,alpha,mean):
    out=image.astype(np.float32).copy()
    for j in positions:
        r,c=divmod(int(j),7);block=out[r*32:(r+1)*32,c*32:(c+1)*32]
        block[:]=(1-alpha)*block+alpha*mean
    return out


def interventions(image,values):
    high=np.argsort(-values,kind='stable')[:4];low=np.argsort(values,kind='stable')[:4]
    mean=image.astype(float).mean((0,1)).astype(np.float32)
    energies=[]
    for positions in [high,low]:
        energy=0.
        for j in positions:
            r,c=divmod(int(j),7);block=image[r*32:(r+1)*32,c*32:(c+1)*32].astype(float)
            energy+=float(np.sum((block-mean)**2))
        energies.append(energy)
    common=min(energies);alphas=[float(np.sqrt(common/e)) if common>0 else 0. for e in energies]
    views=[mask_view(image,p,a,mean) for p,a in zip([high,low],alphas)]
    actual=[float(np.sum((v.astype(float)-image)**2)) for v in views]
    assert abs(actual[0]-actual[1])/max(common,1)<1e-5
    for positions,v in zip([high,low],views):
        mask=np.zeros((224,224),bool)
        for j in positions:
            r,c=divmod(int(j),7);mask[r*32:(r+1)*32,c*32:(c+1)*32]=True
        assert mask.sum()==4096 and np.array_equal(v[~mask],image[~mask])
    return views,dict(high=high.tolist(),low=low.tolist(),mean=mean.tolist(),alphas=alphas,
                      intended_common_RGB_energy=common,actual_RGB_energy=actual,
                      overlap_blocks=len(set(high)&set(low)),zero_energy=common==0)


def calibrate_once(image,views,record,original_pixels,processor):
    def energy(view):
        q=processor.image_processor(images=[view],return_tensors='pt')['pixel_values']
        return float(((q.bfloat16().float()-original_pixels.bfloat16().float()).double()**2).sum())
    values=[energy(view) for view in views]
    record['initial_alphas']=list(record['alphas']);record['initial_actual_RGB_energy']=list(record['actual_RGB_energy'])
    calibration=dict(triggered=abs(values[0]-values[1])/max(max(values),1)>.02,initial_BF16_energy=values,candidates=[])
    if calibration['triggered']:
        k=int(np.argmax(values));target=min(values);start=record['alphas'][k]
        candidates=[(0.,0.),(start,values[k])];lo=0.;hi=start
        if target>0:
            for _ in range(16):
                alpha=(lo+hi)/2
                value=energy(mask_view(image,record[['high','low'][k]],alpha,np.asarray(record['mean'],np.float32)))
                candidates.append((alpha,value))
                if value>target:hi=alpha
                else:lo=alpha
        alpha,value=min(candidates,key=lambda t:(abs(t[1]-target),t[0]))
        record['alphas'][k]=alpha
        views[k]=mask_view(image,record[['high','low'][k]],alpha,np.asarray(record['mean'],np.float32))
        values[k]=value
        calibration.update(adjusted_view=k,target_BF16_energy=target,candidates=[list(v) for v in candidates],iterations=16 if target>0 else 0)
    record['actual_RGB_energy']=[float(np.sum((v.astype(float)-image)**2)) for v in views]
    calibration['final_BF16_energy']=values
    record['calibration']=calibration
    assert abs(values[0]-values[1])/max(max(values),1)<=.02
    return views,record


def calibrate(image,views,record,original_pixels,processor):
    try:
        return calibrate_once(image,views,record,original_pixels,processor)
    except AssertionError:
        values=record.get('calibration',{}).get('final_BF16_energy')
        if values is None or abs(values[0]-values[1])/max(max(values),1)<=.02:
            raise
        from probe_energy_calibration import recover_calibration
        return recover_calibration(image,views,record,original_pixels,processor)


def verify(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h


def prepare():
    started=time.monotonic();timer(360);cfg=read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from multiimage_support import geometry
    from run_multiimage_support import processor
    import torch
    teacher=ROOT/cfg['teacher_run'];features=ROOT/cfg['feature_run']
    tm=read(teacher/'metadata.json');fm=read(features/'metadata.json')
    assert tm['status']=='completed_audited' and read(teacher/'audit.json')['status']=='passed'
    assert sha(teacher/'audit.json')==tm['audit_sha256'] and read(features/'audit.json')['status']=='passed'
    baseline=ROOT/tm['config']['source_run']/'metadata.json';bm=read(baseline)
    assert bm['status']=='completed_audited'
    tasks=[t for t in read(teacher/'tasks.json') if t['episode_id'] in cfg['episode_ids']]
    assert len(tasks)==64
    images=read(features/'images.json');selected={k:images[k] for t in tasks for k in t['image_keys']}
    for item in selected.values():
        assert sha(item['path'])==item['sha256']
        array=np.asarray(geometry(item['path']))
        assert hashlib.sha256(array.tobytes()).hexdigest()==item['crop224_sha256']
    folder=ROOT/fm['config']['model_folder'];p=processor(folder)
    version={k:importlib.metadata.version(k) for k in ['transformers','torch','accelerate','bitsandbytes']}
    for k,v in version.items():assert v==cfg['model_environment'][k]
    sample=geometry(next(iter(selected.values()))['path']);array=np.asarray(sample).astype(np.float32)
    pil=p.image_processor(images=[sample],return_tensors='pt');flo=p.image_processor(images=[array],return_tensors='pt')
    assert torch.equal(pil['pixel_values'],flo['pixel_values']) and pil['image_grid_thw'].tolist()==[[1,14,14]]
    synthetic=np.random.default_rng(84292).integers(0,256,(224,224,3),dtype=np.uint8)
    interventions(synthetic,np.arange(49,dtype=float))
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_contrast_replication');run.mkdir();(run/'heads').mkdir()
    inputmap={e['task_id']:e for e in read(teacher/'inputs.json')}
    parents=[baseline]+[r/n for r in [teacher,features] for n in ['metadata.json','audit.json','tasks.json','images.json'] if (r/n).exists()]
    maximum=0.;inputs=[]
    for t in tasks:
        tid=t['task_id'];item=inputmap[tid];src=Path(item['features']);score=teacher/'scores'/(tid+'.npz');native=Path(t['cached']['output'])
        assert sha(src)==tm['parent_hashes'][str(src)]
        assert sha(score)==tm['artifacts'][str(score.relative_to(teacher))] and sha(native)==t['cached']['output_sha256']
        with np.load(src) as z:v=z['V']
        mu,scale,w,z=heads(v)
        with np.load(score) as archived:maximum=max(maximum,float(np.max(abs(z-archived['folds4']))))
        assert maximum<3e-12
        with np.load(native) as archived:pair,direction=select_pairs(archived['native_logits'].astype(float),active(z))
        path=run/'heads'/(tid+'.npz');np.savez_compressed(path,mu=mu,scale=scale,w=w,z=z,pair=pair,direction=direction,V=v)
        inputs.append(dict(task_id=tid,features=str(src),teacher_scores=str(score),native=str(native),head_path=str(path.relative_to(run)),head_sha256=sha(path)))
        parents += [src,score,native]
    sources=['scripts/teacher_contrast_replication.py','scripts/audit_teacher_contrast_replication.py','scripts/probe_energy_calibration.py','scripts/run_kd_readout_replication.py',
             'scripts/run_multiimage_support.py','scripts/multiimage_support.py',str(CONFIG.relative_to(ROOT)),
             'docs/EXPERIMENT_RULES.md','docs/literature/probe_readout_replication_20261021.json']
    for name in sources:
        dest=run/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    for name,obj in [('tasks.json',tasks),('images.json',selected),('inputs.json',inputs),('CPU_smoke.json',dict(status='passed',PIL_float_processor_bitexact=True,teacher_head_max_error=maximum,equal_energy_and_outside_pixel_checks=True))]:write(run/name,obj)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    m=dict(status='registered',config=cfg,source_hashes={n:sha(ROOT/n) for n in sources},parent_hashes={str(n):sha(n) for n in parents},
           artifacts={n:sha(run/n) for n in ['tasks.json','images.json','inputs.json','CPU_smoke.json']},
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,versions=version,
           teacher_revision=fm['config']['model_revision'],model_folder=str(folder),model_manifest_sha256=fm['model_manifest_sha256'],model_files=fm['model_files'],
           expected_parameter_hash=fm['expected_parameter_hash'],model_seed=fm['config']['seeds']['model'],
           imported_source_sha256=bm['imported_source_sha256'],source_provenance=tm['source_provenance'],CLIP_weights_sha256=tm['weights_sha256'],
           CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv],stages={},failures=[])
    assert m['CPU_prepare_seconds']<=120
    write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(dict(run=str(run.relative_to(ROOT)),status='registered',CPU_prepare_seconds=m['CPU_prepare_seconds']),flush=True)


def extract(run):
    m=read(run/'metadata.json');cfg=m['config'];assert m['status'] in ['registered','registered_resume']
    used=sum(s['elapsed_seconds'] for s in m.get('GPU_history',[]))
    timer(cfg['budget']['GPU_phase_wall_seconds_including_load_smoke']-used);started=time.monotonic()
    previous_outputs=read(run/'outputs.json') if (run/'outputs.json').exists() else []
    completed_ids={o['task_id'] for o in previous_outputs}
    for o in previous_outputs:assert sha(run/o['path'])==o['sha256'] and sha(run/o['inputs_path'])==o['inputs_sha256']
    stage=dict(status='running',command=[sys.executable,*sys.argv],completed_tasks=len(completed_ids),images_forwarded=0,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),previous_GPU_seconds=used)
    m['stages']['GPU']=stage;write(run/'metadata.json',m)
    try:
        verify(run,m)
        import torch
        import bitsandbytes as bnb
        from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
        from run_multiimage_support import processor,parameter_hash
        from multiimage_support import geometry
        torch.set_num_threads(2);torch.manual_seed(m['model_seed']);torch.cuda.manual_seed_all(m['model_seed'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,total=torch.cuda.mem_get_info();assert free>=3.1*1024**3
        stage.update(initial_free_bytes=free,GPU_name=torch.cuda.get_device_name(),torch=torch.__version__,CUDA_build=torch.version.cuda)
        (run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        folder=Path(m['model_folder']);assert sha(folder/'download_manifest.json')==m['model_manifest_sha256']
        for item in m['model_files']:assert sha(folder/item['name'])==item['sha256']
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        model.eval().requires_grad_(False)
        assert not any(isinstance(layer,bnb.nn.Linear4bit) for layer in model.model.visual.modules())
        before=parameter_hash(model);assert before==m['expected_parameter_hash'];stage['parameter_hash_before']=before
        p=processor(folder);registry=read(run/'images.json');inputs={e['task_id']:e for e in read(run/'inputs.json')};outputs=list(previous_outputs)
        (run/'outputs').mkdir(exist_ok=True)
        def infer(images,dense=False):
            q=p.image_processor(images=images,return_tensors='pt');assert q['image_grid_thw'].tolist()==[[1,14,14]]*len(images)
            with torch.inference_mode():
                incoming=q['pixel_values'].to('cuda',dtype=model.model.visual.dtype)
                if stage['images_forwarded']==0:
                    assert torch.equal(incoming.cpu(),q['pixel_values'].bfloat16());stage['CPU_GPU_BF16_cast_bitexact']=True
                raw=model.model.visual(incoming,grid_thw=q['image_grid_thw'].to('cuda'))[0].reshape(len(images),49,2048).float()
                mean=raw.mean(1).cpu().numpy().copy();tokens=raw.cpu().numpy().copy() if dense else None
            pixels=q['pixel_values'].reshape(len(images),196,1536).cpu()
            stage['images_forwarded']+=len(images)
            return mean,tokens,pixels
        for task in read(run/'tasks.json'):
            tid=task['task_id'];item=inputs[tid]
            if tid in completed_ids:continue
            assert sha(run/item['head_path'])==item['head_sha256']
            h=np.load(run/item['head_path']);images=[]
            for key in task['image_keys']:
                r=registry[key];assert sha(r['path'])==r['sha256'];img=geometry(r['path'])
                assert hashlib.sha256(np.asarray(img).tobytes()).hexdigest()==r['crop224_sha256'];images.append(img)
            vv=[];tt=[];pp=[]
            for j in range(0,100,5):
                v,t,pixels=infer(images[j:j+5],True)
                np.testing.assert_array_equal(v,h['V'][j:j+5]);vv.append(v);tt.append(t);pp.append(pixels)
                if stage['images_forwarded']==5 and not (run/'GPU_smoke.json').exists():write(run/'GPU_smoke.json',dict(status='passed',canonical_first5_bitexact=True,unquantized_visual=True,grid=[1,14,14],query_labels_received=False))
            v=np.concatenate(vv);tokens=np.concatenate(tt);original_pixels=torch.cat(pp)
            maps=contributions(tokens,v,h['mu'],h['scale'],h['w'],active(h['z']),h['pair'],h['direction'])
            views=[];records=[]
            for i,(image,values) in enumerate(zip(images,maps)):
                changed,record=interventions(np.asarray(image),values)
                changed,record=calibrate(np.asarray(image),changed,record,original_pixels[i],p)
                views+=changed;records.append(record)
            features=[];energy=[];bfenergy=[];pixelhash=[]
            for j in range(0,200,5):
                value,_,pixels=infer(views[j:j+5]);features.append(value)
                for k in range(len(value)):
                    index=(j+k)//2;orig=original_pixels[index]
                    energy.append(float(((pixels[k]-orig).double()**2).sum()))
                    bfenergy.append(float(((pixels[k].bfloat16().float()-orig.bfloat16().float()).double()**2).sum()))
                    pixelhash.append(hashlib.sha256(pixels[k].numpy().tobytes()).hexdigest())
            changed=np.concatenate(features).reshape(100,2,2048)
            energy=np.array(energy).reshape(100,2);bfenergy=np.array(bfenergy).reshape(100,2)
            rel=abs(energy[:,0]-energy[:,1])/np.maximum(energy.max(1),1)
            bfrel=abs(bfenergy[:,0]-bfenergy[:,1])/np.maximum(bfenergy.max(1),1)
            assert bfrel.max()<=.02
            path=run/'outputs'/(tid+'.npz');np.savez_compressed(path,V=v,tokens=tokens,maps=maps,changed=changed,energy=energy,bfenergy=bfenergy)
            info=run/'outputs'/(tid+'_inputs.json');write(info,dict(interventions=records,processed_view_hashes=pixelhash))
            outputs.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path),inputs_path=str(info.relative_to(run)),inputs_sha256=sha(info),max_energy_relative_error=float(rel.max()),max_bfloat_energy_relative_error=float(bfrel.max())))
            write(run/'outputs.json',outputs);stage['completed_tasks']+=1;stage['elapsed_seconds']=time.monotonic()-started
            stage['peak_host_RSS_GiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
            assert stage['peak_host_RSS_GiB']<=cfg['budget']['GPU_host_memory_GiB']
            write(run/'metadata.json',m)
            print(dict(completed_tasks=stage['completed_tasks'],elapsed_seconds=stage['elapsed_seconds']),flush=True)
            h.close()
        after=parameter_hash(model);assert after==before
        stage.update(status='completed',elapsed_seconds=time.monotonic()-started,parameter_hash_after=after,
                     peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
                     peak_host_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
        assert used+stage['elapsed_seconds']<=2100 and stage['peak_GPU_reserved_bytes']<=3*1024**3 and stage['completed_tasks']==64 and stage['images_forwarded']==(64-len(completed_ids))*300
        m.update(status='GPU_completed',outputs_sha256=sha(run/'outputs.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
        print(dict(status=m['status'],GPU_seconds=stage['elapsed_seconds'],peak_GPU_reserved_bytes=stage['peak_GPU_reserved_bytes']),flush=True)
    except Exception as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-started);m['status']='GPU_failed';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise


def evaluate(h,features):
    x=features.astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True)
    return np.array([(x-h['mu'][f])/h['scale'][f]@h['w'][f]+.2 for f in range(5)])


def responses(h,z):
    out=[]
    for i,(a,b) in enumerate(h['pair']):
        folds=[i%5] if i<25 else list(range(5))
        margin=np.array([4*h['direction'][i]*(z[f,i,a]-z[f,i,b]) for f in folds])
        out.append([float(np.mean(1/(1+np.exp(-margin)))),float(margin.mean())])
    return np.array(out)


def analyze(run):
    started=time.monotonic();timer(180);m=read(run/'metadata.json');assert m['status']=='GPU_completed';verify(run,m)
    inputs={e['task_id']:e for e in read(run/'inputs.json')};outputs={e['task_id']:e for e in read(run/'outputs.json')};episodes=[]
    for task in read(run/'tasks.json'):
        tid=task['task_id'];o=outputs[tid];assert sha(run/o['path'])==o['sha256']
        with np.load(run/inputs[tid]['head_path']) as h,np.load(run/o['path']) as z:
            values=[responses(h,h['z'])]+[responses(h,evaluate(h,z['changed'][:,v])) for v in [0,1]]
            gap=values[2]-values[1];pref=np.where(h['direction']>0,h['pair'][:,0],h['pair'][:,1])
            truth=np.arange(75)//15;correct=pref[25:]==truth;covered=(h['pair'][25:]==truth[:,None]).any(1)
            rows=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],support_gap_probability=float(gap[:25,0].mean()),query_gap_probability=float(gap[25:,0].mean()),
                      query_gap_margin=float(gap[25:,1].mean()),query_high_reduction=float((values[0][25:,0]-values[1][25:,0]).mean()),query_low_reduction=float((values[0][25:,0]-values[2][25:,0]).mean()),
                      query_pair_trueclass_coverage=int(covered.sum()),preferred_class_correct=int(correct.sum()),
                      query_strata={name:dict(n=int(mask.sum()),gap_probability=float(gap[25:,0][mask].mean()) if mask.any() else None) for name,mask in [('preferred_correct',correct),('preferred_wrong',~correct)]},
                      query_positive_gap_count=int((gap[25:,0]>0).sum()))
            episodes.append(rows)
            path=run/'outputs'/(tid+'_responses.npz');np.savez_compressed(path,original=values[0],high=values[1],low=values[2],gap=gap)
            o['response_path']=str(path.relative_to(run));o['response_sha256']=sha(path)
    cfg=m['config'];datasets=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(16,size=(8000,4,16))
    def stats(key):
        v=np.array([[e[key] for e in episodes if e['dataset']==d] for d in datasets]);boot=np.array([v[np.arange(4)[:,None],sample].mean() for sample in draws])
        return dict(mean=float(v.mean()),descriptive_CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(v[i].mean()) for i,d in enumerate(datasets)})
    result=dict(status='completed_pending_audit',primary=stats('query_gap_probability'),support=stats('support_gap_probability'),raw_margin=stats('query_gap_margin'),
                query_high_reduction=stats('query_high_reduction'),query_low_reduction=stats('query_low_reduction'),episodes=episodes,
                classification_gain_claimed=False,query_labels_used_in_probe_construction=False,data_role=cfg['data_role'])
    write(run/'outputs.json',list(outputs.values()));write(run/'summary.json',result)
    m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-started,analysis_command=[sys.executable,*sys.argv],summary_sha256=sha(run/'summary.json'),outputs_sha256=sha(run/'outputs.json'));write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(dict(primary=result['primary'],support=result['support'],status=m['status']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['GPU','analyze']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='GPU':extract(a.run.resolve())
    else:analyze(a.run.resolve())
