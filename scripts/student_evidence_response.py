"""Read-only checkpoint replay and finite-response analysis; no new training."""
import argparse
import contextlib
import copy
from datetime import datetime,timezone
import gc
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
from torchvision.transforms import functional as VF
import compare_adaptation as base
from run_atha_specificity import new_model,state_hash
from run_kd_readout_replication import ROOT,read,write,sha,timer
from resolution_information import MEAN,STD

CONFIG=ROOT/'experiments/configs/student_evidence_response.json'


def npdata(path,keys=None):
    with np.load(path) as archive:return {k:archive[k] for k in (archive.files if keys is None else keys)}


def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines()]


def softmax(z):
    x=np.asarray(z,float);p=np.exp(x-x.max(axis=-1,keepdims=True));return p/p.sum(axis=-1,keepdims=True)


def response(original,changed):
    delta=changed-original[:,None,:];delta-=delta.mean(axis=-1,keepdims=True)
    return delta.reshape(len(original),-1)


def cosines(s,t):
    sn=np.linalg.norm(s,axis=-1);tn=np.linalg.norm(t,axis=-1);den=sn*tn
    return np.divide(np.sum(s*t,axis=-1),den,out=np.zeros_like(den,dtype=float),where=(sn>1e-12)&(tn>1e-12))


def metric_arrays(original,changed,teacher):
    s=response(original,changed)
    ts=np.array([response(v,w) for v,w in zip(teacher['original'],teacher['changed'])])
    p=softmax(original);pc=softmax(changed)
    sp=response(p,pc);tp=softmax(teacher['original']);tpc=softmax(teacher['changed'])
    tpr=np.array([response(v,w) for v,w in zip(tp,tpc)])
    pairs=teacher['pair'];ii=np.arange(100);a,b=pairs.T
    pair_s=(changed[ii,:,a]-changed[ii,:,b])-(original[ii,a]-original[ii,b])[:,None]
    pair_t=np.array([v[ii,:,a]-v[ii,:,b] for v in teacher['changed']])-(teacher['original'][:,ii,a]-teacher['original'][:,ii,b])[:,:,None]
    all_cos=cosines(s[None],ts);pair_cos=cosines(pair_s[None],pair_t);prob_cos=cosines(sp[None],tpr)
    mse=((ts-s[None])**2).mean(-1);kl=(tp*(np.log(tp)-np.log(p)[None])).sum(-1)
    unit=np.divide(ts,np.linalg.norm(ts,axis=-1,keepdims=True),out=np.zeros_like(ts),where=np.linalg.norm(ts,axis=-1,keepdims=True)>1e-12)
    result={k:np.empty(100) for k in ['direction_cosine','pair_cosine','probability_cosine','response_MSE','teacher_point_KL','teacher_coherence','student_zero_response','teacher_zero_response']}
    for i in range(100):
        fs=[i%5] if i<25 else list(range(5))
        for key,array in [('direction_cosine',all_cos),('pair_cosine',pair_cos),('probability_cosine',prob_cos),('response_MSE',mse),('teacher_point_KL',kl)]:result[key][i]=float(array[fs,i].mean())
        result['teacher_coherence'][i]=float(np.linalg.norm(unit[fs,i].mean(0)))
        result['student_zero_response'][i]=float(np.linalg.norm(s[i])<=1e-12)
        result['teacher_zero_response'][i]=float(np.mean(np.linalg.norm(ts[fs,i],axis=1)<=1e-12))
    return result


def image_tensors(task,registry,records):
    tensors=[];rgb_hash=[];tensor_hash=[]
    for i,key in enumerate(task['image_keys']):
        item=registry[key];assert sha(item['path'])==item['sha256']
        with Image.open(item['path']) as im:canonical=im.convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
        original=np.array(canonical);assert hashlib.sha256(original.tobytes()).hexdigest()==item['crop224_sha256']
        r=records[i];views=[original.astype(np.float32)]
        for name,alpha in zip(['high','low'],r['alphas']):
            view=original.astype(np.float32).copy();mean=np.array(r['mean'],np.float32)
            for j in r[name]:
                rr,cc=divmod(j,7);block=view[rr*32:(rr+1)*32,cc*32:(cc+1)*32];block[:]=(1-alpha)*block+alpha*mean
            views.append(view)
        for v in views:
            tensor=VF.normalize(torch.from_numpy(v.copy()).permute(2,0,1).contiguous().div(255),MEAN,STD)
            tensors.append(tensor);rgb_hash.append(hashlib.sha256(v.tobytes()).hexdigest());tensor_hash.append(hashlib.sha256(tensor.numpy().tobytes()).hexdigest())
    x=torch.stack(tensors).reshape(100,3,3,224,224)
    return x,dict(rgb=rgb_hash,normalized_tensor=tensor_hash)


def verify(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256']


def prepare():
    started=time.monotonic();timer(120);cfg=read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    parents={name:ROOT/cfg[name] for name in ['probe_run','raw_run','shuffle_run','seed_run']}
    metas={name:read(path/'metadata.json') for name,path in parents.items()}
    pinned=[]
    for name,path in parents.items():
        assert metas[name]['status']=='completed_audited' and read(path/'audit.json')['status']=='passed'
        assert sha(path/'audit.json')==metas[name]['audit_sha256']
        pinned += [path/f for f in ['metadata.json','audit.json','tasks.json']]
    pr=parents['probe_run'];pm=metas['probe_run'];tasks=read(pr/'tasks.json');registry=read(pr/'images.json')
    assert len(tasks)==8 and {t['dataset'] for t in tasks}==set(cfg['datasets'])
    taskmaps={name:{t['task_id']:t for t in read(p/'tasks.json')} for name,p in parents.items()}
    rawrows={(r['task_id'],r['condition']):r for r in rows(parents['raw_run']/'full_conditions.jsonl')}
    shufrows={r['task_id']:r for r in rows(parents['shuffle_run']/'full_conditions.jsonl')}
    seedrows={r['task_id']:r for r in rows(parents['seed_run']/'full_conditions.jsonl') if r['condition']=='new_seed'}
    probe_in={r['task_id']:r for r in read(pr/'inputs.json')};probe_out={r['task_id']:r for r in read(pr/'outputs.json')}
    rawtargets=npdata(parents['raw_run']/'teacher_targets.npz');shuftargets=npdata(parents['shuffle_run']/'teacher_targets.npz')
    pinned += [pr/f for f in ['images.json','inputs.json','outputs.json']]+[parents[n]/f for n in ['raw_run','shuffle_run','seed_run'] for f in ['full_conditions.jsonl']]
    pinned += [parents[n]/'teacher_targets.npz' for n in ['raw_run','shuffle_run']]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_student_evidence_response');run.mkdir();(run/'teacher').mkdir()
    from data.datamgr import TransformLoader
    transform=TransformLoader(224).get_composed_transform(aug=False)
    input_rows=[];max_teacher_error=0.
    for task in tasks:
        tid=task['task_id'];assert task['episode_id'] in cfg['episode_ids']
        for mapping in taskmaps.values():
            for k in ['class_names','image_keys','assignments','initialization_seed','optimizer_seed']:assert task[k]==mapping[tid][k]
        out=probe_out[tid];head=probe_in[tid]
        for k,hkey in [('path','sha256'),('inputs_path','inputs_sha256'),('response_path','response_sha256')]:
            assert sha(pr/out[k])==out[hkey];pinned.append(pr/out[k])
        assert sha(pr/head['head_path'])==head['head_sha256'];pinned.append(pr/head['head_path'])
        records=read(pr/out['inputs_path'])['interventions'];x,input_hashes=image_tensors(task,registry,records)
        for i,key in enumerate(task['image_keys']):
            with Image.open(registry[key]['path']) as im:expected=transform(im.convert('RGB'))
            torch.testing.assert_close(x[i,0],expected,atol=0,rtol=0)
        h=npdata(pr/head['head_path']);z=npdata(pr/out['path'],['changed'])
        changed=[]
        for view in range(2):
            v=z['changed'][:,view].astype(float);v/=np.linalg.norm(v,axis=1,keepdims=True)
            changed.append(np.array([(v-h['mu'][f])/h['scale'][f]@h['w'][f]+.2 for f in range(5)]))
        original=4*h['z'];changed=4*np.stack(changed,axis=2)
        q=np.array([softmax(original[i%5,i]) for i in range(25)])
        max_teacher_error=max(max_teacher_error,float(np.max(abs(q-rawtargets[tid+'__RAW_full']))));assert max_teacher_error<3e-12
        values=dict(original=original,changed=changed,pair=h['pair'],direction=h['direction'])
        own={}
        for c in cfg['conditions']:
            if c in ['native','native_seed']:own[c]=np.eye(5)[np.arange(25)//5]
            else:
                targets=shuftargets[tid+'__RAW_rowshuffle'] if c=='RAW_rowshuffle' else rawtargets[tid+'__'+c]
                own[c]=.5*np.eye(5)[np.arange(25)//5]+.5*targets
        packet=run/'teacher'/(tid+'.npz');np.savez_compressed(packet,**values,**{'own_'+k:v for k,v in own.items()})
        states={}
        for c in cfg['conditions']:
            if c=='native':row=task['cached'];origin=None;key='native_logits';init_seed=task['initialization_seed']
            elif c=='native_seed':row=seedrows[tid];origin=parents['seed_run'];key='logits';init_seed=row['initialization_seed']
            elif c=='RAW_rowshuffle':row=shufrows[tid];origin=parents['shuffle_run'];key='logits';init_seed=row['initialization_seed']
            else:row=rawrows[tid,c];origin=parents['raw_run'];key='logits';init_seed=row['initialization_seed']
            cp=Path(row['adapters']) if origin is None else origin/row['adapters'];pred=Path(row['output']) if origin is None else origin/row['output']
            assert sha(cp)==row['adapters_sha256'] and sha(pred)==row['output_sha256'];pinned += [cp,pred]
            ck=torch.load(cp,map_location='cpu',weights_only=True);names=sorted(ck['trained'])
            assert len(names)==145 and set(names)==set(task['cached']['trainable_names'])
            assert state_hash(ck['initial'],names)==row['initial_adapters_sha256'] and state_hash(ck['trained'],names)==row['trained_adapters_sha256']
            assert init_seed==task['initialization_seed']+(104729 if c=='native_seed' else 0)
            states[c]=dict(checkpoint=str(cp),checkpoint_sha256=row['adapters_sha256'],original_logits=str(pred),original_logits_sha256=row['output_sha256'],key=key,
                           initial_hash=row['initial_adapters_sha256'],trained_hash=row['trained_adapters_sha256'],initialization_seed=init_seed)
        input_rows.append(dict(task_id=tid,teacher_path=str(packet.relative_to(run)),teacher_sha256=sha(packet),probe_input_path=str(pr/out['inputs_path']),probe_input_sha256=out['inputs_sha256'],states=states,input_hashes=input_hashes))
    # Metric smoke: positive global scale/class-constant offsets cannot change response angle.
    rng=np.random.default_rng(84312);original=rng.normal(size=(100,5));changed=rng.normal(size=(100,2,5))
    rr=response(original,changed);scaled=response(3.1*original+7,3.1*changed+np.array([2.,9.])[None,:,None])
    np.testing.assert_allclose(cosines(rr,scaled),1,atol=1e-12,rtol=0);assert np.all(cosines(rr,np.zeros_like(rr))==0)
    toy=dict(original=np.repeat(original[None],5,axis=0),changed=np.repeat(changed[None],5,axis=0),pair=np.tile([0,1],(100,1)))
    identity=metric_arrays(original,changed,toy)
    np.testing.assert_allclose(identity['direction_cosine'],1,atol=1e-12,rtol=0)
    np.testing.assert_allclose(identity['pair_cosine'],1,atol=1e-12,rtol=0)
    np.testing.assert_allclose(identity['response_MSE'],0,atol=1e-12,rtol=0)
    toy['changed'][0]=2*original[:,None]-changed
    mixed=metric_arrays(original,changed,toy)
    np.testing.assert_allclose(mixed['direction_cosine'][25:],.6,atol=1e-12,rtol=0)
    sources=['scripts/student_evidence_response.py','scripts/audit_student_evidence_response.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py',
             'scripts/resolution_information.py','scripts/run_kd_readout_replication.py',str(CONFIG.relative_to(ROOT)),'docs/EXPERIMENT_RULES.md','docs/literature/student_evidence_response_20261021.json']
    for name in sources:
        dest=run/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    for name,value in [('tasks.json',tasks),('images.json',registry),('inputs.json',input_rows),('CPU_smoke.json',dict(status='passed',all_original_input_tensors_bitexact=True,all40checkpoints_verified=True,teacher_target_max_error=max_teacher_error,scale_offset_and_zero_response_checks=True,identity_metric_and_mean_fold_cosine_verified=True))]:write(run/name,value)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    rawmeta=metas['raw_run'];m=dict(status='registered',config=cfg,source_hashes={p:sha(ROOT/p) for p in sources},parent_hashes={str(p):sha(p) for p in pinned},
            artifacts={p:sha(run/p) for p in ['tasks.json','images.json','inputs.json','CPU_smoke.json']},weights=rawmeta['weights'],weights_sha256=rawmeta['weights_sha256'],
            source_provenance=rawmeta['source_provenance'],imported_source_sha256=rawmeta['imported_source_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            python=sys.version,torch=torch.__version__,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv],stages={},failures=[])
    assert m['CPU_prepare_seconds']<=120;write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(dict(run=str(run.relative_to(ROOT)),status='registered',CPU_prepare_seconds=m['CPU_prepare_seconds']),flush=True)


def full_state_hash(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        value=value.detach().contiguous().cpu();digest.update(name.encode());digest.update(str(value.dtype).encode());digest.update(str(tuple(value.shape)).encode());digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def load_model(task,item,state):
    tt=copy.deepcopy(task);tt['initialization_seed']=item['initialization_seed']
    with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):model,params,initial,names=new_model(tt,state)
    assert state_hash(initial,names)==item['initial_hash']
    ck=torch.load(item['checkpoint'],map_location='cpu',weights_only=True)
    assert state_hash(ck['initial'],names)==item['initial_hash'] and state_hash(ck['trained'],names)==item['trained_hash']
    with torch.no_grad():
        for name,value in model.named_parameters():
            if name in ck['trained']:value.copy_(ck['trained'][name])
    assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==item['trained_hash']
    del initial,ck;model.eval();params.aux_container={}
    return model,params


@torch.no_grad()
def predict(model,params,x):
    out=[]
    for batch in x.split(10):
        params.aux_container={};v=model(batch.cuda(),params=params).float().cpu().numpy();assert np.isfinite(v).all();out.append(v)
    params.aux_container={};return np.concatenate(out)


def extract(run):
    m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='registered'
    timer(360);started=time.monotonic();stage=dict(status='running',command=[sys.executable,*sys.argv],completed_states=0,smoke_states=0,model_image_forwards=0,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    m['stages']['GPU']=stage;write(run/'metadata.json',m)
    try:
        verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=3.1*1024**3
        stage.update(initial_free_bytes=free,GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda)
        (run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict();tasks=read(run/'tasks.json');registry=read(run/'images.json');inputs={e['task_id']:e for e in read(run/'inputs.json')}
        (run/'outputs').mkdir();outputs=[]
        for task in [next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]:
            inp=inputs[task['task_id']];records=read(inp['probe_input_path'])['interventions'];xx,hashes=image_tensors(task,registry,records);assert hashes==inp['input_hashes']
            for condition in ['native','RAW_full']:
                item=inp['states'][condition];model,params=load_model(task,item,state)
                original=predict(model,params,xx[:10,0]);expected=npdata(item['original_logits'],[item['key']])[item['key']][:10]
                np.testing.assert_array_equal(original,expected)
                altered=predict(model,params,xx[:5,1:].reshape(10,3,224,224));again=predict(model,params,xx[:5,1:].reshape(10,3,224,224));np.testing.assert_array_equal(altered,again)
                stage['smoke_states']+=1;stage['model_image_forwards']+=30;del model,params;gc.collect();torch.cuda.empty_cache()
        write(run/'GPU_smoke.json',dict(status='passed',restored_states=4,original_logits_bitexact=True,repeated_changed_logits_bitexact=True,query_labels_passed=False));write(run/'metadata.json',m)
        for task in tasks:
            tid=task['task_id'];inp=inputs[tid];records=read(inp['probe_input_path'])['interventions'];xx,hashes=image_tensors(task,registry,records);assert hashes==inp['input_hashes']
            packed=torch.cat([xx[:,0],xx[:,1:].reshape(200,3,224,224)])
            for condition in cfg['conditions']:
                item=inp['states'][condition];model,params=load_model(task,item,state);before=full_state_hash(model)
                logits=predict(model,params,packed);expected=npdata(item['original_logits'],[item['key']])[item['key']]
                np.testing.assert_array_equal(logits[:100],expected)
                after=full_state_hash(model);assert before==after and all(p.grad is None for p in model.parameters())
                path=run/'outputs'/(tid+'_'+condition+'.npz');np.savez_compressed(path,original=logits[:100],changed=logits[100:].reshape(100,2,5))
                outputs.append(dict(task_id=tid,condition=condition,path=str(path.relative_to(run)),sha256=sha(path),evaluation_state_hash_before=before,evaluation_state_hash_after=after,original_logits_bitexact=True,checkpoint_sha256=item['checkpoint_sha256']))
                stage['completed_states']+=1;stage['model_image_forwards']+=300;stage['elapsed_seconds']=time.monotonic()-started;write(run/'outputs.json',outputs);write(run/'metadata.json',m)
                del model,params;gc.collect();torch.cuda.empty_cache()
            print(dict(completed_states=stage['completed_states'],elapsed_seconds=stage['elapsed_seconds']),flush=True)
        stage.update(status='completed',elapsed_seconds=time.monotonic()-started,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        assert stage['elapsed_seconds']<=360 and stage['peak_GPU_reserved_bytes']<=3*1024**3 and stage['completed_states']==40 and stage['smoke_states']==4
        m.update(status='GPU_completed',outputs_sha256=sha(run/'outputs.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(dict(status=m['status'],GPU_seconds=stage['elapsed_seconds'],peak_GPU_reserved_bytes=stage['peak_GPU_reserved_bytes']),flush=True)
    except Exception as error:
        stage.update(status='failed',elapsed_seconds=time.monotonic()-started,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else None)
        m['status']='GPU_failed';m['failures'].append(dict(type=type(error).__name__,message=str(error)));write(run/'metadata.json',m);raise


def statistics(episodes,cfg):
    ds=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def array(c,k):return np.array([[e['metrics'][c][k] for e in episodes if e['dataset']==d] for d in ds])
    def stats(v):
        boot=np.array([v[np.arange(4)[:,None],s].mean() for s in draws]);return dict(mean=float(v.mean()),descriptive_CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(v[i].mean()) for i,d in enumerate(ds)})
    keys=list(episodes[0]['metrics']['native'])
    overall={c:{k:stats(array(c,k)) for k in keys} for c in cfg['conditions']}
    contrasts={}
    for split in ['support','query']:
        for c in ['RAW_rowshuffle','RAW_flat','native','native_seed']:
            contrasts[f'{split}__RAW_full_minus_{c}']=stats(array('RAW_full',split+'_direction_cosine')-array(c,split+'_direction_cosine'))
    return dict(metrics=overall,response_contrasts=contrasts)


def analyze(run):
    started=time.monotonic();timer(90);m=read(run/'metadata.json');assert m['status']=='GPU_completed';verify(run,m)
    inputs={e['task_id']:e for e in read(run/'inputs.json')};outputs={(e['task_id'],e['condition']):e for e in read(run/'outputs.json')};episodes=[];metric_files=[]
    for task in read(run/'tasks.json'):
        tid=task['task_id'];inp=inputs[tid];assert sha(run/inp['teacher_path'])==inp['teacher_sha256'];teacher=npdata(run/inp['teacher_path']);per={};arrays={};predictions={}
        for c in m['config']['conditions']:
            out=outputs[tid,c];assert sha(run/out['path'])==out['sha256'];z=npdata(run/out['path']);p=softmax(z['original']);v=metric_arrays(z['original'].astype(float),z['changed'].astype(float),teacher)
            own=teacher['own_'+c];fit=float(np.mean(np.sum(own*(np.log(np.maximum(own,1e-300))-np.log(p[:25])),axis=1)))
            metrics={split+'_'+key:float(values[sl].mean()) for split,sl in [('support',slice(0,25)),('query',slice(25,100))] for key,values in v.items()}
            metrics.update(own_effective_support_KL=fit,query_accuracy_pp=float(np.mean(z['original'][25:].argmax(1)==np.arange(75)//15)*100))
            per[c]=metrics;arrays[c]=v;predictions[c]=z['original'][25:].argmax(1)
        truth=np.arange(75)//15;allteacher=(teacher['original'][:,25:].argmax(2)==truth).all(0)
        pair=teacher['pair'][25:];preferred=np.where(teacher['direction'][25:]>0,pair[:,0],pair[:,1]);native_correct=predictions['native']==truth;raw_correct=predictions['RAW_full']==truth
        masks={'preferred_correct':preferred==truth,'preferred_wrong':preferred!=truth,'native_and_all_teacher_correct':native_correct&allteacher,'RAW_breaks_native':native_correct&~raw_correct,'RAW_rescues_native':~native_correct&raw_correct}
        strata={name:dict(n=int(mask.sum()),direction_cosine={c:float(arrays[c]['direction_cosine'][25:][mask].mean()) if mask.any() else None for c in m['config']['conditions']}) for name,mask in masks.items()}
        path=run/'outputs'/(tid+'_metrics.npz');np.savez_compressed(path,**{c+'__'+k:v for c,vv in arrays.items() for k,v in vv.items()})
        metric_files.append(dict(task_id=tid,path=str(path.relative_to(run)),sha256=sha(path)))
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],metrics=per,query_strata=strata))
    summary=dict(status='completed_pending_audit',**statistics(episodes,m['config']),episodes=episodes,new_training=False,classification_changed=False,data_role=m['config']['data_role'])
    write(run/'summary.json',summary);write(run/'metric_files.json',metric_files)
    m.update(status='completed_pending_audit',CPU_analysis_seconds=time.monotonic()-started,analysis_command=[sys.executable,*sys.argv],summary_sha256=sha(run/'summary.json'),metric_files_sha256=sha(run/'metric_files.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=m['status'],query_primary={k:v for k,v in summary['response_contrasts'].items() if k.startswith('query')},support={k:v for k,v in summary['response_contrasts'].items() if k.startswith('support')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['GPU','analyze']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='GPU':extract(a.run.resolve())
    else:analyze(a.run.resolve())
