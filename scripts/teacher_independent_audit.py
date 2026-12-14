"""Recover fixed teacher functions and audit them on complete independent pools."""
from datetime import datetime,timezone
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from paired_risk_measurement import ROOT,read,write,norm,count
from teacher_reference_span import head_coefficients
from multiimage_support import geometry

CONFIG=ROOT/'experiments/configs/teacher_independent_audit.json'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def cap(seconds):
    def stop(*_):raise TimeoutError('Registered wall-time cap')
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop)
    signal.setitimer(signal.ITIMER_REAL,seconds)


def unit(x):
    x=np.asarray(x,float)
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def hwm():
    return int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')))*1024


def verify(run,reg):
    assert reg['input_hashes']=={p:sha(ROOT/p) for p in reg['input_hashes']}
    assert reg['source_hashes']=={p:sha(ROOT/p) for p in reg['source_hashes']}
    for name,expected in reg['artifact_hashes'].items():assert sha(run/name)==expected


def prepare():
    start=time.monotonic();cfg=read(CONFIG);cap(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    role,bc,nq,ts,fr=[ROOT/cfg[k] for k in ['role_run','fold_BC_run','fold_query_run','teacher_score_run','feature_run']]
    tasks=read(role/'tasks.json');images=read(role/'images.json');ft=read(fr/'tasks.json');fm=read(fr/'metadata.json')
    assert len(tasks)==8 and len(ft)==80 and read(fr/'audit.json')['status']=='passed'
    wanted=sorted({k for t in tasks for k in t['all_image_keys'][25:75]})
    assert len(wanted)==398
    names=subprocess.check_output(['rg','-l','-g','metadata.json','-g','registration.json',
        'Qwen3-VL-2B-Instruct_89644892e4d8|89644892e4d85e24eaac8bacfd4f463576704203','experiments/runs'],cwd=ROOT,text=True).splitlines()
    inventory=[];union=set();inputs=[CONFIG,ROOT/cfg['literature'],role/'tasks.json',role/'images.json',role/'metadata.json',
        bc/'metadata.json',bc/'independent_audit.json',nq/'records.json',nq/'audit.json',nq/'native_score_bank.npz',nq/'analysis_predictions.npz',
        ts/'registration.json',ts/'profiles_and_scores.npz',fr/'metadata.json',fr/'audit.json',fr/'tasks.json',fr/'images.json',fr/'feature_records.json']
    for name in names:
        p=ROOT/name;inputs.append(p)
        for fname in ['images.json','target_smoke_images.json']:
            q=p.parent/fname
            if not q.exists():continue
            entries=read(q)
            keys=set(entries) if isinstance(entries,dict) else {e.get('image_key') for e in entries if isinstance(e,dict)}
            found=set(wanted)&keys;union|=found
            inputs.append(q)
            inventory.append(dict(registration=name,registry=str(q.relative_to(ROOT)),wanted_keys=sorted(found)))
    feature_hash={r['task_id']:r['sha256'] for r in read(fr/'feature_records.json')}
    values={};locations={};current={};original_images=read(fr/'images.json')
    tids={t['task_id'] for t in tasks}
    for t in ft:
        selected=set(t['image_keys'])&set(wanted)
        if not selected and t['task_id'] not in tids:continue
        p=fr/'features'/f"{t['task_id']}.npz";assert sha(p)==feature_hash[t['task_id']];inputs.append(p)
        with np.load(p) as z:v=z['V'].copy()
        assert v.shape==(100,2048)
        if t['task_id'] in tids:current[t['task_id']]=v
        for i,k in enumerate(t['image_keys']):
            if k not in selected:continue
            if k in values:np.testing.assert_array_equal(values[k],v[i])
            else:values[k]=v[i];locations[k]=dict(path=str(p.relative_to(ROOT)),row=i,sha256=feature_hash[t['task_id']])
    assert set(values)==union and len(values)==64
    missing=[k for k in wanted if k not in values]
    assert len(missing)==334
    wanted_images={}
    for k in wanted:
        rec=dict(images[k]);assert sha(rec['path'])==rec['sha256']
        im=geometry(rec['path']);rec['crop224_sha256']=hashlib.sha256(np.asarray(im).tobytes()).hexdigest()
        if k in values:
            assert rec['sha256']==original_images[k]['sha256'] and rec['crop224_sha256']==original_images[k]['crop224_sha256']
        wanted_images[k]=rec
    smoke=[]
    for dataset in cfg['datasets']:
        t=next(t for t in ft if t['dataset']==dataset and t['episode_id']==0)
        smoke.append(dict(task_id=t['task_id'],keys=t['image_keys'][:5],source=str((fr/'features'/f"{t['task_id']}.npz").relative_to(ROOT))))
        for k in t['image_keys'][:5]:wanted_images[k]=original_images[k]
    coefficients={};maxerror=0.
    with np.load(ts/'profiles_and_scores.npz') as old:
        for t in tasks:
            tid=t['task_id'];v=current[tid]
            assert t['all_image_keys'][:25]+t['all_image_keys'][75:]==next(x['image_keys'] for x in ft if x['task_id']==tid)
            beta,intercept=head_coefficients(v[:25])
            recovered=np.einsum('nd,fdc->fnc',unit(v),beta)+intercept[:,None,:]
            error=float(np.max(np.abs(recovered-old[tid+'__teacher_logits'])))
            assert error<1e-10;maxerror=max(maxerror,error)
            coefficients[tid+'__beta']=beta;coefficients[tid+'__intercept']=intercept
    folder=ROOT/cfg['model_folder'];manifest=read(folder/'download_manifest.json')
    assert manifest['revision']==cfg['model_revision'] and sha(folder/'download_manifest.json')==fm['model_manifest_sha256']
    inputs.append(folder/'download_manifest.json')
    for item in manifest['files']:
        assert sha(folder/item['name'])==item['sha256'];inputs.append(folder/item['name'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_independent_audit')
    run.mkdir();(run/'source').mkdir();(run/'new_batches').mkdir()
    sources=['scripts/teacher_independent_audit.py','scripts/audit_teacher_independent_audit.py','scripts/paired_risk_measurement.py',
        'scripts/teacher_reference_span.py','scripts/run_kd_readout_replication.py','scripts/run_multiimage_support.py','scripts/multiimage_support.py']
    for name in sources+[str(CONFIG.relative_to(ROOT)),cfg['literature'],'docs/EXPERIMENT_RULES.md']:shutil.copy2(ROOT/name,run/'source'/Path(name).name)
    write(run/'tasks.json',tasks);write(run/'images.json',wanted_images)
    write(run/'inventory.json',dict(scanned_registrations=names,registry_coverage=inventory,wanted_keys=wanted,reused=locations,missing=missing,
        assignments=400,unique_keys=398,reused_unique=64,missing_unique=334,scope='Exact model identity registrations across workspace plus declared feature producers; allmatching registry keys covered by verified primarycache.'))
    write(run/'smoke_tasks.json',smoke)
    v=np.zeros((398,2048),np.float32);valid=np.zeros(398,bool)
    for i,k in enumerate(wanted):
        if k in values:v[i]=values[k];valid[i]=True
    np.savez_compressed(run/'reused_features.npz',V=v,valid=valid)
    np.savez_compressed(run/'teacher_coefficients.npz',**coefficients)
    artifacts=['tasks.json','images.json','inventory.json','smoke_tasks.json','reused_features.npz','teacher_coefficients.npz']
    pins={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    reg=dict(UTC=datetime.now(timezone.utc).isoformat(),status='registered_before_new_feature_forward',config=cfg,
        input_hashes=pins,source_hashes={p:sha(ROOT/p) for p in sources},artifact_hashes={p:sha(run/p) for p in artifacts},
        expected_parameter_hash=fm['expected_parameter_hash'],model_files=manifest['files'],model_manifest_sha256=fm['model_manifest_sha256'],
        teacher_A_Q_reconstruction_maxerror=maxerror,command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),CPU_prepare_seconds=time.monotonic()-start,
        old_data_exposed=True,query_labels_passed_to_forward=False,new_neural_fits=0,new_teacher_reference_families=0)
    write(run/'registration.json',reg)
    write(run/'state.json',dict(status='prepared',GPU_seconds=0,new_features_completed=0,new_fits=0))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=ROOT))
    (run/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','--disable-pip-version-check','freeze']))
    print(str(run.relative_to(ROOT)),flush=True)
    print(dict(reused_unique=64,missing_unique=334,scanned_registrations=len(names),teacher_A_Q_max_error=maxerror,CPU_prepare_seconds=reg['CPU_prepare_seconds']),flush=True)


def extract(run):
    start=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];cap(cfg['budget']['GPU_total_wall_seconds_all_attempts'])
    state=read(run/'state.json');assert state['status']=='prepared'
    state.update(status='running',pid=os.getpid(),command=[sys.executable,*sys.argv],GPU_seconds=0)
    write(run/'state.json',state)
    records=[]
    try:
        verify(run,reg)
        import torch
        import bitsandbytes as bnb
        from transformers import Qwen3VLForConditionalGeneration,BitsAndBytesConfig
        from run_multiimage_support import processor,parameter_hash
        torch.set_num_threads(2);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(cfg['budget']['physical_GPU'])
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_allocator_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,total=torch.cuda.mem_get_info();assert free>=cfg['budget']['minimum_free_GiB']*1024**3
        state.update(torch=torch.__version__,CUDA_build=torch.version.cuda,GPU_name=torch.cuda.get_device_name(),initial_free_bytes=free,
            versions={k:importlib.metadata.version(k) for k in ['transformers','accelerate','bitsandbytes','numpy']})
        (run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        folder=ROOT/cfg['model_folder']
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head'])
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,
            quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval().requires_grad_(False)
        assert not any(isinstance(m,bnb.nn.Linear4bit) for m in model.model.visual.modules())
        before=parameter_hash(model);assert before==reg['expected_parameter_hash']
        proc=processor(folder);images=read(run/'images.json');inv=read(run/'inventory.json');process_memory=[]
        def observe():
            output=subprocess.check_output(['nvidia-smi',f'--id={cfg["budget"]["physical_GPU"]}',
                '--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
            own=[int(x.split(',')[1].strip()) for x in output.splitlines() if int(x.split(',')[0])==os.getpid()]
            assert own and max(own)<=cfg['budget']['GPU_process_GiB_cap']*1024
            process_memory.append(max(own))
        observe()
        def forward(keys):
            pictures=[]
            for key in keys:
                rec=images[key];assert sha(rec['path'])==rec['sha256']
                image=geometry(rec['path']);assert hashlib.sha256(np.asarray(image).tobytes()).hexdigest()==rec['crop224_sha256']
                pictures.append(image)
            inputs=proc.image_processor(images=pictures,return_tensors='pt')
            assert inputs['image_grid_thw'].tolist()==[[1,14,14]]*5
            ph=hashlib.sha256(inputs['pixel_values'].float().numpy().tobytes()).hexdigest()
            with torch.inference_mode():
                raw=model.model.visual(inputs['pixel_values'].to('cuda',dtype=model.model.visual.dtype),grid_thw=inputs['image_grid_thw'].to('cuda'))
                value=raw[0].reshape(5,49,2048).float().mean(1).cpu().numpy().copy()
            assert np.isfinite(value).all() and (np.linalg.norm(value,axis=1)>0).all()
            observe();return value,ph
        smoke=[]
        for case in read(run/'smoke_tasks.json'):
            value,ph=forward(case['keys']);repeat,rph=forward(case['keys'])
            with np.load(ROOT/case['source']) as z:np.testing.assert_array_equal(value,z['V'][:5])
            np.testing.assert_array_equal(value,repeat);assert ph==rph
            smoke.append(dict(task_id=case['task_id'],keys=case['keys'],pixel_values_sha256=ph,archived_and_repeat_bitexact=True))
        write(run/'GPU_smoke.json',dict(status='passed',cases=smoke,model_hash_before=before))
        with np.load(run/'reused_features.npz') as z:values=z['V'].copy();valid=z['valid'].copy()
        index={k:i for i,k in enumerate(inv['wanted_keys'])};missing=inv['missing']
        for pos in range(0,len(missing),5):
            actual=missing[pos:pos+5];keys=actual+[actual[0]]*(5-len(actual))
            v,ph=forward(keys)
            if len(actual)<5:np.testing.assert_array_equal(v[len(actual):],np.broadcast_to(v[0],v[len(actual):].shape))
            path=run/'new_batches'/f'{pos//5:03d}.npz';np.savez_compressed(path,V=v)
            records.append(dict(path=str(path.relative_to(run)),sha256=sha(path),keys=keys,retained_count=len(actual),pixel_values_sha256=ph))
            for i,key in enumerate(actual):values[index[key]]=v[i];valid[index[key]]=True
            state.update(new_features_completed=int(valid.sum())-64,GPU_seconds=time.monotonic()-start)
            write(run/'batch_records.json',records);write(run/'state.json',state)
        assert valid.all() and len(records)==67
        np.savez_compressed(run/'complete_features.npz',V=values)
        after=parameter_hash(model);assert before==after
        state.update(status='completed',GPU_seconds=time.monotonic()-start,model_hash_before=before,model_hash_after=after,
            feature_sha256=sha(run/'complete_features.npz'),batch_records_sha256=sha(run/'batch_records.json'),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            observed_process_GPU_max_MiB=max(process_memory),process_memory_observation_count=len(process_memory),process_memory_continuously_sampled=False,
            peak_host_RSS_bytes=hwm(),new_neural_fits=0,new_images_exposed_to_fitting=0)
        assert state['GPU_seconds']<=cfg['budget']['GPU_total_wall_seconds_all_attempts']
        assert state['peak_host_RSS_bytes']<=cfg['budget']['host_memory_GiB']*1024**3
        write(run/'state.json',state);print(dict(status=state['status'],new_features_completed=state['new_features_completed'],GPU_seconds=state['GPU_seconds'],observed_process_GPU_max_MiB=state['observed_process_GPU_max_MiB']),flush=True)
    except BaseException as exc:
        state.update(status='failed',GPU_seconds=time.monotonic()-start,error_type=type(exc).__name__,error=str(exc),new_neural_fits=0)
        write(run/'state.json',state);raise


def analyze(run):
    start=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];cap(cfg['budget']['CPU_analysis_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    verify(run,reg);state=read(run/'state.json');assert state['status']=='completed'
    assert sha(run/'complete_features.npz')==state['feature_sha256']
    tasks=read(run/'tasks.json');inv=read(run/'inventory.json');index={k:i for i,k in enumerate(inv['wanted_keys'])}
    with np.load(run/'complete_features.npz') as z:features=z['V'].copy()
    bc=ROOT/cfg['fold_BC_run'];bm=read(bc/'metadata.json');bcr={(r['task_id'],r['fold']):r for stage in ['smoke','full'] for r in bm['stages'][stage]['outputs']}
    nq=ROOT/cfg['fold_query_run'];ts=ROOT/cfg['teacher_score_run'];bank={};descriptors=[]
    with np.load(run/'teacher_coefficients.npz') as co,np.load(nq/'native_score_bank.npz') as ns,np.load(ts/'profiles_and_scores.npz') as old:
        for t in tasks:
            tid=t['task_id'];beta=co[tid+'__beta'];intercept=co[tid+'__intercept'];v=unit(features[[index[k] for k in t['all_image_keys'][25:75]]])
            tz=np.einsum('nd,fdc->fnc',v,beta)+intercept[:,None,:];nz=[]
            for f in range(5):
                rec=bcr[tid,f];assert sha(bc/rec['path'])==rec['sha256']
                with np.load(bc/rec['path']) as z:nz.append(z['BC_native'].astype(float))
            nz=np.array(nz);pairs={pool:(nz[:,a:b],tz[:,a:b]) for pool,a,b in [('B',0,25),('C',25,50)]}
            pairs['Q']=(ns[tid+'__native4_query'],old[tid+'__teacher_logits'][:,25:])
            si=np.arange(25);pairs['A_OOF']=(ns[tid+'__native4_support'],old[tid+'__teacher_logits'][si%5,si])
            for pool,(n,tt) in pairs.items():
                key=tid+'__'+pool;native=n.argmax(-1).ravel();teacher=tt.argmax(-1).ravel();fused=(norm(n)+norm(tt)).argmax(-1).ravel()
                bank[key+'__native']=native;bank[key+'__teacher']=teacher;bank[key+'__fused']=fused
                bank[key+'__teacher_logits']=tt
                descriptors.append(dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],pool=pool,key=key))
    np.savez_compressed(run/'predictions.npz',**bank);write(run/'prediction_descriptors.json',descriptors)
    write(run/'predictions_frozen_before_truth_join.json',dict(predictions_sha256=sha(run/'predictions.npz'),query_label_fitting=False,old_data_exposed=True,new_reference_families=0))
    rows=[];classrows=[]
    for d in descriptors:
        pool=d['pool'];key=d['key'];y=np.arange(25)//5 if pool=='A_OOF' else np.tile(np.arange(75)//15 if pool=='Q' else np.arange(25)//5,5)
        c=count(bank[key+'__native'],bank[key+'__fused'],bank[key+'__teacher'],y)
        c['fusion_gain_pp']=100*(c['fusion_correct']-c['native_correct'])/c['n']
        rows.append(dict(**d,**c))
        for label in range(5):
            ix=y==label;cc=count(bank[key+'__native'][ix],bank[key+'__fused'][ix],bank[key+'__teacher'][ix],y[ix])
            classrows.append(dict(**d,class_position=label,**cc))
    episodes=[]
    for t in tasks:
        rr={r['pool']:r for r in rows if r['task_id']==t['task_id']}
        episodes.append(dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],pools=rr,
            gain_minus_query_pp={p:rr[p]['fusion_gain_pp']-rr['Q']['fusion_gain_pp'] for p in ['A_OOF','B','C']}))
    with np.load(nq/'analysis_predictions.npz') as previous:
        for t in tasks:
            tid=t['task_id']
            for p,oldkey in [('A_OOF','support_N4_Tsingle'),('Q','query_N4_Tsingle')]:
                for name,suffix in [('native','A'),('fused','B')]:np.testing.assert_array_equal(bank[tid+'__'+p+'__'+name],previous[tid+'__'+oldkey+'__'+suffix])
    write(run/'summary.json',dict(status='completed_pending_independent_audit',episodes=episodes,paths=rows,class_records=classrows,
        resources=dict(GPU=state,CPU_analysis_seconds=time.monotonic()-start,new_neural_fits=0,new_teacher_reference_families=0),
        query_label_fitting=False,independent_confirmation=False,new_method_claim=False,goal_complete=False))
    print(str(run.relative_to(ROOT)),flush=True)
    for e in episodes:print(e['task_id'],{p:dict(native=r['native_correct']/r['n'],teacher=r['teacher_correct']/r['n'],gain_pp=r['fusion_gain_pp'],rescues=r['rescues'],breaks=r['breaks']) for p,r in e['pools'].items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','extract','analyze']);parser.add_argument('run',nargs='?')
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:
        assert args.run
        {'extract':extract,'analyze':analyze}[args.stage](ROOT/args.run)
