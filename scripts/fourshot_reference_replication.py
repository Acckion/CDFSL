"""Replay exact4shot states for independently labelled reference diagnosis only."""
import argparse
import contextlib
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

import within5shot_reference_pairing as paired

ROOT=paired.ROOT
CONFIG=ROOT/'experiments/configs/fourshot_reference_replication.json'
read,write,sha=paired.read,paired.write,paired.sha


def verify(run,m):
    for path,h in m['source_hashes'].items():assert sha(ROOT/path)==sha(run/'source'/path)==h,path
    for path,h in m['parent_hashes'].items():assert sha(path)==h,path
    for path,h in m['artifacts'].items():assert sha(run/path)==h,path
    for path,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/path)==h,path
    assert sha(ROOT/m['weights'])==m['weights_sha256']


def prepare():
    start=time.monotonic();cfg=read(CONFIG);paired.prior.runtime.cap(cfg['budget']['CPU_prepare_seconds'])
    source=ROOT/cfg['pairing_run'];imagesource=ROOT/cfg['image_run'];pm=read(source/'metadata.json');im=read(imagesource/'metadata.json')
    assert read(source/'completion_record.json')['status']=='completed_audited'
    assert read(source/'independent_audit.json')['status']==read(imagesource/'independent_audit.json')['status']=='passed'
    paired.verify(source,pm)
    tasks=read(source/'tasks.json');itasks={t['task_id']:t for t in read(imagesource/'tasks.json')}
    inputs={r['task_id']:r for r in read(imagesource/'inputs.json')}
    pairinputs={r['task_id']:r for r in read(source/'inputs.json')}
    oldoutputs={(r['task_id'],r['fold']):r for r in pm['stages']['full']['outputs']}
    oldreadouts={r['task_id']:r for r in read(source/'results.json')['episodes']}
    image_records=read(imagesource/'images.json')
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_fourshot_reference_replication');run.mkdir()
    parents={}
    def pin(path,expected=None):
        path=Path(path).resolve();h=sha(path)
        if expected is not None:assert h==expected,str(path)
        parents[str(path)]=h;return str(path)
    for parent in [source,imagesource]:
        for name in ['metadata.json','tasks.json','inputs.json','images.json','results.json','completion_record.json','independent_audit.json']:pin(parent/name)
    for task in tasks:
        it=itasks[task['task_id']];assert it['all_image_keys'][:25]+it['all_image_keys'][75:]==task['image_keys']
        assert it['assignments']==task['assignments'] and it['class_names']==task['class_names']
        inp=inputs[task['task_id']];path=imagesource/inp['path'];pin(path,inp['sha256'])
        with np.load(path,allow_pickle=False) as f:pixels=f['pixels'][:75].copy()
        old=source/pairinputs[task['task_id']]['path'];pin(old,pairinputs[task['task_id']]['sha256'])
        with np.load(old,allow_pickle=False) as f:np.testing.assert_array_equal(pixels[:25],f['pixels'][:25])
        keys=it['all_image_keys'][:75];assert len(keys)==len(set(keys))==75 and not set(keys)&set(task['image_keys'][25:])
        for key in keys:pin(image_records[key]['path'],image_records[key]['sha256'])
        task['reference_input']={'path':str(path.resolve()),'sha256':inp['sha256'],'selected_rows':list(range(75))}
        task['reference_image_keys']=keys
        task['reference_images']={key:image_records[key] for key in keys}
        task['paired_readout']=oldreadouts[task['task_id']];task['paired_readout']['path']=pin(source/task['paired_readout']['path'],task['paired_readout']['sha256'])
        task['initial_BC_record']={**it['reference_output'],'path':pin(ROOT/im['config']['reference_feature_run']/it['reference_output']['path'],it['reference_output']['sha256'])}
        for row in task['fold_rows']:
            rec=oldoutputs[task['task_id'],row['fold']];row['source_feature_record']={**rec,'path':pin(source/rec['path'],rec['sha256'])}
            pin(row['adapters'],row['adapters_sha256']);pin(row['output'],row['output_sha256'])
            assert row['options']['n_shot']==5 and row['logit_scale']==4 and row['actual_training_per_class']==4
    files=['scripts/fourshot_reference_replication.py',str(CONFIG.relative_to(ROOT)),
           'docs/literature/fourshot_reference_replication_20261021.json','docs/EXPERIMENT_RULES.md',
           'scripts/within5shot_reference_pairing.py','scripts/independent_reference_readout.py',
           'scripts/far_background_dependence.py','scripts/compare_adaptation.py','scripts/run_support_basis_switch.py']
    for path in files:
        target=run/'source'/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,target)
    write(run/'tasks.json',tasks)
    m={'status':'prepared_before_new4shot_reference_features','config':cfg,'stages':{},'failures':[],
       'source_hashes':{p:sha(ROOT/p) for p in files},'parent_hashes':parents,
       'artifacts':{'tasks.json':sha(run/'tasks.json')},'weights':pm['weights'],'weights_sha256':pm['weights_sha256'],
       'imported_source_sha256':pm['imported_source_sha256'],'source_provenance':pm['source_provenance'],
       'preprocessing':pm['preprocessing'],'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
       'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'prepare_command':sys.argv,
       'CPU_prepare_seconds':time.monotonic()-start,'new_neural_fits':0,'query_images_forwarded':0,'query_labels_used_in_fitting':False}
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT))
    (run/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    m['CPU_prepare_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    print(__import__('json').dumps({'status':m['status'],'run':str(run.relative_to(ROOT)),'CPU_seconds':m['CPU_prepare_seconds']}),flush=True)


def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=cfg['budget']['GPU_total_seconds_including_smoke_and_failures']-sum(r['seconds'] for r in m['stages'].values())
    assert remaining>0;paired.prior.runtime.cap(remaining);start=time.monotonic()
    rec={'status':'running','command':sys.argv,'seconds':0.,'outputs':[]};m['stages'][stage]=rec
    def save():rec['seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
        assert torch.cuda.is_available() and torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==cfg['GPU'].split(';')[0]
        free,total=torch.cuda.mem_get_info();assert free/1024**3>=cfg['budget']['minimum_free_GiB_after_context']
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/total);torch.cuda.reset_peak_memory_stats()
        rec.update(GPU=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],initial_free_GiB=free/1024**3)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        tasks=read(run/'tasks.json');tasks=tasks[:1] if stage=='smoke' else tasks
        done={(r['task_id'],r['fold']) for r in m['stages'].get('smoke',{}).get('outputs',[])} if stage=='full' else set()
        for task in tasks:
            with np.load(task['reference_input']['path'],allow_pickle=False) as f:x=paired.prior.runtime.tensors(f['pixels'][:75])
            rows=task['fold_rows'][:1] if stage=='smoke' else task['fold_rows']
            for row in rows:
                k=row['fold']
                if (task['task_id'],k) in done:continue
                began=time.monotonic();t={**task,'cached':row}
                with (run/(stage+'_'+task['task_id']+'_fold'+str(k)+'_model.log')).open('x') as f,contextlib.redirect_stdout(f):
                    model,params,initial,archive=paired.prior.runtime.new_model(t,state)
                for arm,key in [('initial','initial_adapters_sha256'),('trained','trained_adapters_sha256')]:
                    assert paired.state_hash(archive[arm],list(archive[arm]))==row[key]
                paired.base.restore(model,{**initial,**archive['trained']});model.requires_grad_(False)
                held=row['held_support_indices'];native,z=paired.prior.capture(model,params,x[held],5)
                with np.load(row['source_feature_record']['path'],allow_pickle=False) as f:
                    np.testing.assert_array_equal(native,f['support_native'][held]);np.testing.assert_array_equal(z,f['support_F'][held])
                features=np.empty((50,512),np.float32);logits=np.empty((50,5),np.float32)
                for group in range(2):
                    for l in range(5):
                        ids=[group*25+c*5+l for c in range(5)]
                        n,v=paired.prior.capture(model,params,x[np.asarray(ids)+25],5);features[ids]=v;logits[ids]=n
                path=run/'features'/(task['task_id']+'_fold'+str(k)+'.npz');path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path,BC_F=features,BC_native=logits,held_F=z,held_native=native)
                paired.base.restore(model,initial)
                for name,value in model.state_dict().items():torch.testing.assert_close(value.cpu(),initial[name],atol=0,rtol=0)
                rec['outputs'].append({'task_id':task['task_id'],'fold':k,'path':str(path.relative_to(run)),'sha256':sha(path),
                    'initial_parameter_hash':row['initial_adapters_sha256'],'trained_parameter_hash':row['trained_adapters_sha256'],
                    'held_native_and_features_bitexact':True,'initial_restore_bitexact':True,'query_images_forwarded':0,
                    'seconds':time.monotonic()-began,'new_neural_fits':0});save()
                del model,initial,archive;torch.cuda.empty_cache()
            del x;torch.cuda.empty_cache()
            print(__import__('json').dumps({'stage':stage,'task_id':task['task_id'],'new_models_extracted':len(rec['outputs'])}),flush=True)
        torch.cuda.synchronize();rec.update(status='completed',peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3,
                                          peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3)
        assert rec['peak_reserved_GiB']<=cfg['budget']['GPU_memory_GiB']
        assert stage!='full' or len(done)+len(rec['outputs'])==40
        m['status']='smoke_passed' if stage=='smoke' else 'all40_exact4shot_reference_features_extracted';save()
        print(__import__('json').dumps({'status':m['status'],'seconds':rec['seconds'],'peak_reserved_GiB':rec['peak_reserved_GiB']}),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='technical_failure';m['failures'].append({'stage':stage,'error':repr(e)});save();raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','smoke','full']);p.add_argument('--run',type=Path);args=p.parse_args()
    if args.stage=='prepare':prepare()
    else:execute(args.run.resolve(),args.stage)
