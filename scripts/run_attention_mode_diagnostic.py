"""Freeze and execute a bounded read-only attention-mode diagnostic on cached adapters."""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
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
import compare_adaptation as base
from run_atha_specificity import new_model, state_hash
from attention_mode_diagnostic import capture

ROOT=base.ROOT
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]


def prepare():
    started=time.monotonic();cfg=read(ROOT/'experiments/configs/attention_mode_diagnostic.json');source=ROOT/cfg['source_run']
    old=read(source/'metadata.json');assert read(source/'audit.json')['status']=='passed'
    tasks=[t for t in read(source/'tasks.json') if t['episode_id'] in cfg['episode_ids']]
    oldrows={r['task_id']:r for r in rows(source/'full_conditions.jsonl')}
    images=read(source/'images.json');selected={}
    for t in tasks:
        t['cached']=oldrows[t['task_id']]
        for name in ('adapters','output'):assert base.sha256(t['cached'][name])==t['cached'][name+'_sha256']
        for key in t['image_keys']:
            im=images[key];assert base.sha256(im['path'])==im['sha256']
            with Image.open(im['path']) as image:image.verify()
            selected[key]=im
    assert len(tasks)==8
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_attention_mode_diagnostic');run.mkdir(exist_ok=False)
    files=['scripts/attention_mode_diagnostic.py','scripts/run_attention_mode_diagnostic.py','scripts/summarize_attention_mode_diagnostic.py','scripts/audit_attention_mode_diagnostic.py',
           'scripts/compare_adaptation.py','scripts/run_atha_specificity.py','tests/test_attention_mode_diagnostic.py','experiments/configs/attention_mode_diagnostic.json','docs/literature/attention_mode_diagnostic_20261019.json']
    hashes={}
    for name in files:hashes[name]=base.sha256(ROOT/name);shutil.copy2(ROOT/name,run/Path(name).name)
    write(run/'tasks.json',tasks);write(run/'images.json',selected)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    m=dict(status='frozen',config=cfg,source_hashes=hashes,tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),source_metadata_sha256=base.sha256(source/'metadata.json'),
           weights=old['config']['weights'],weights_sha256=old['config']['weights_sha256'],source_provenance=old['sources'],imported_source_sha256=old['imported_source_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,stages={},failures=[],
           CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv])
    prior=[]
    for path in cfg.get('prior_attempts',[]):
        pm=read(ROOT/path/'metadata.json')
        prior.append(dict(run=path,metadata_sha256=base.sha256(ROOT/path/'metadata.json'),stages=pm['stages'],failures=pm['failures']))
    m['prior_attempts']=prior;m['prior_GPU_seconds']=sum(stage['elapsed_seconds'] for pm in prior for stage in pm['stages'].values())
    write(run/'metadata.json',m);print(str(run),flush=True)


def full_parameter_hash(model):
    state={n:p.detach().cpu() for n,p in model.named_parameters()}
    return state_hash(state,list(state))


@torch.no_grad()
def original_train_attention_only(model,params,images):
    """Independent native reference: only flip the MHA flag during its own forward."""
    model.eval();module=model.image_encoder.transformer.resblocks[0].attn
    def before(m,args):m.training=True
    def after(m,args,out):m.training=False
    h1=module.register_forward_pre_hook(before);h2=module.register_forward_hook(after,always_call=True)
    try:
        params.aux_container={};z=model(images.cuda(),params=params).float().cpu().numpy()
    finally:
        h1.remove();h2.remove();module.training=False;params.aux_container={}
    assert all(not c.training for c in model.modules())
    return z


def execute(run,stage):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=cfg['budget']['GPU_total_seconds']-m['prior_GPU_seconds']-sum(s['elapsed_seconds'] for s in m['stages'].values());assert remaining>0
    def timeout(*_):raise TimeoutError('Fixed600second GPU budget including smoke')
    signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==h
        for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        assert base.sha256(ROOT/cfg['source_run']/'metadata.json')==m['source_metadata_sha256']
        assert base.sha256(ROOT/m['weights'])==m['weights_sha256']
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free)
        (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json');imeta=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in cfg['datasets']]
        out=run/f'{stage}_outputs';out.mkdir(exist_ok=False)
        with (run/f'{stage}_conditions.jsonl').open('x') as stream:
            for t in tasks:
                begin=time.monotonic();torch.cuda.reset_peak_memory_stats();keys=t['image_keys'][:10] if stage=='smoke' else t['image_keys'];xs=[]
                for key in keys:
                    im=imeta[key];assert base.sha256(im['path'])==im['sha256']
                    with Image.open(im['path']) as image:xs.append(transform(image.convert('RGB')))
                images=torch.stack(xs).cuda();r=t['cached'];assert base.sha256(r['adapters'])==r['adapters_sha256']
                adapters=torch.load(r['adapters'],map_location='cpu',weights_only=True);outputs={};notes={}
                for kind in cfg['models']:
                    with (run/f'{stage}_{t["task_id"]}_{kind}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        model,params,initial,names=new_model(t,state)
                    assert state_hash(initial,names)==r['initial_adapters_sha256'] and set(names)==set(adapters[kind])
                    for name,p in model.named_parameters():
                        if name in names:
                            torch.testing.assert_close(p.detach().cpu(),adapters['initial'][name],atol=0,rtol=0)
                            with torch.no_grad():p.copy_(adapters[kind][name])
                    assert params.dropout_rate==.25 and params.visual_attn_drop_rate==params.text_attn_drop_rate==0 and not params.use_sdr
                    model.requires_grad_(False);model.eval();before=full_parameter_hash(model)
                    native=base.predict(model,params,images,cfg['budget']['batch']).numpy()
                    with np.load(r['output']) as cached:
                        np.testing.assert_array_equal(native,cached['native_logits' if kind=='trained' else 'initial_logits'][:len(keys)])
                    for condition in cfg['conditions']:
                        observed=capture(model,params,images,keys,condition,cfg['budget']['batch'])
                        if condition=='native':np.testing.assert_array_equal(native,observed['logits'])
                        for field,value in observed.items():outputs[f'{kind}_{condition}_{field}']=value
                    if stage=='smoke':
                        expected=original_train_attention_only(model,params,images)
                        np.testing.assert_array_equal(expected,outputs[f'{kind}_high_logits'])
                        repeated=capture(model,params,images,keys,'high',cfg['budget']['batch'])
                        for field,value in repeated.items():np.testing.assert_array_equal(value,outputs[f'{kind}_high_{field}'])
                    np.testing.assert_array_equal(native,base.predict(model,params,images,cfg['budget']['batch']).numpy())
                    after=full_parameter_hash(model);assert before==after
                    notes[kind]=dict(native_replay_exact=True,all_parameter_hash_before=before,all_parameter_hash_after=after,all_modules_eval=True,reference_training_attention_parity=stage=='smoke')
                    del model,params,initial;gc.collect();torch.cuda.empty_cache()
                np.testing.assert_array_equal(outputs['initial_high_scales'],outputs['trained_high_scales'])
                p=out/(t['task_id']+'.npz');np.savez_compressed(p,**outputs);torch.cuda.synchronize()
                row=dict(task_id=t['task_id'],dataset=t['dataset'],output=str(p.relative_to(run)),output_sha256=base.sha256(p),source_adapters_sha256=r['adapters_sha256'],notes=notes,
                         query_labels_passed_to_model=False,new_fits=0,seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_tasks']+=1;save()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=rec['completed_tasks'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full']);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve(),a.stage)
