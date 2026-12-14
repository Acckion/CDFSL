"""Existing KD checkpoints: common ridge and exact native visual/text state swaps."""
import argparse
import contextlib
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
import torch
from PIL import Image
import compare_adaptation as base
from run_atha_specificity import new_model,state_hash
from run_observer_readout_match import processed,ridge,smoke

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/support_kd_branch_diagnostic.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def timer(seconds):
    def stop(*_):raise TimeoutError(f'Fixed stage cap{seconds}s')
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)
def parameter_hash(model):
    h=hashlib.sha256()
    for n,p in model.named_parameters():h.update(n.encode());h.update(str(p.dtype).encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def prepare():
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_max_seconds']);checks=smoke();source=ROOT/cfg['source_run'];old=read(source/'metadata.json');assert old['status']=='completed_audited' and read(source/'audit.json')['status']=='passed'
    tasks=read(source/'tasks.json');images=read(source/'images.json');lookup={(r['task_id'],r['condition']):r for r in lines(source/'full_conditions.jsonl')};inputs=[];parents=[source/p for p in ['metadata.json','audit.json','tasks.json','images.json','summary.json','full_conditions.jsonl']]
    for t in tasks:
        for key in t['image_keys']:
            im=images[key];assert base.sha256(im['path'])==im['sha256']
            with Image.open(im['path']) as f:f.verify()
        for kind in ['joint','Qwen','Qwen_flat','Qwen_permuted','CLIP']:
            row=t['cached'] if kind=='joint' else lookup[t['task_id'],kind];output=Path(row['output']) if kind=='joint' else source/row['output'];adapters=Path(row['adapters']) if kind=='joint' else source/row['adapters']
            assert base.sha256(output)==row['output_sha256'] and base.sha256(adapters)==row['adapters_sha256'];parents += [output,adapters]
            inputs.append(dict(task_id=t['task_id'],kind=kind,output=str(output),output_sha256=base.sha256(output),feature_key='adapted_F' if kind=='joint' else 'F',logit_key='native_logits' if kind=='joint' else 'logits',adapters=str(adapters),adapters_sha256=base.sha256(adapters)))
    if 'technical_continuation' in cfg:
        failed=ROOT/cfg['technical_continuation']['failed_run'];fm=read(failed/'metadata.json');assert fm['status']=='technical_failure' and fm['stages']['smoke']['completed_states']==0 and fm['stages']['smoke']['elapsed_seconds']==cfg['technical_continuation']['GPU_seconds_already_used'];parents += [failed/p for p in ['metadata.json','run_support_kd_branch_diagnostic.py','audit_support_kd_branch_diagnostic.py','support_kd_branch_diagnostic.json']]
    paths=['scripts/run_support_kd_branch_diagnostic.py','scripts/audit_support_kd_branch_diagnostic.py','scripts/run_observer_readout_match.py','scripts/compare_adaptation.py','scripts/run_atha_specificity.py',str(CONFIG.relative_to(ROOT)),'docs/literature/support_kd_branch_diagnostic_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_kd_branch_diagnostic');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    for p,obj in [('tasks.json',tasks),('images.json',images),('inputs.json',inputs),('smoke.json',checks)]:write(run/p,obj)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    write(run/'metadata.json',dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json','inputs.json','smoke.json']},weights=old['weights'],weights_sha256=old['weights_sha256'],source_provenance=old['source_provenance'],imported_source_sha256=old['imported_source_sha256'],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,torch=torch.__version__,CUDA_build=torch.version.cuda,numpy=np.__version__,prepare_command=[sys.executable,*sys.argv],CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)

def check(run,m):
    for p,h in m['source_hashes'].items():assert base.sha256(ROOT/p)==base.sha256(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert base.sha256(p)==h
    for p,h in m['artifact_hashes'].items():assert base.sha256(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/p)==h
    assert base.sha256(ROOT/m['weights'])==m['weights_sha256']

def extract(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=300-cfg.get('technical_continuation',{}).get('GPU_seconds_already_used',0)-sum(v['elapsed_seconds'] for k,v in m['stages'].items() if k in ['smoke','full']);timer(remaining);start=time.monotonic();rec=dict(status='running',completed_states=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3;rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict();images=read(run/'images.json');tasks=read(run/'tasks.json');inputs={(r['task_id'],r['kind']):r for r in read(run/'inputs.json')}
        if stage=='smoke':tasks=[next(t for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);rec['preprocessing']=repr(transform);out=run/f'{stage}_outputs';out.mkdir()
        with (run/f'{stage}_records.jsonl').open('x') as stream:
            for task in tasks:
                keys=task['image_keys'] if stage=='full' else task['image_keys'][:10];xx=[]
                for key in keys:
                    row=images[key];assert base.sha256(row['path'])==row['sha256']
                    with Image.open(row['path']) as im:xx.append(transform(im.convert('RGB')))
                x=torch.stack(xx).cuda();banks={}
                for kind in ['joint','Qwen']:
                    torch.cuda.reset_peak_memory_stats();entry=inputs[task['task_id'],kind];archive=torch.load(entry['adapters'],map_location='cpu',weights_only=True)
                    with (run/f'{stage}_{task["task_id"]}_{kind}.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):model,params,initial,names=new_model(task,state)
                    assert state_hash(initial,names)==task['cached']['initial_adapters_sha256']
                    with torch.no_grad():
                        for n,p in model.named_parameters():
                            if n in names:p.copy_(archive['trained'][n].to(p.device))
                    assert all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                    assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==state_hash(archive['trained'],names)
                    model.eval();model.requires_grad_(False);before=parameter_hash(model);vs=[];fs=[];ts=[];zs=[];raw=[]
                    def hook(_m,_a,z):raw.append(z.detach())
                    h=model.image_encoder.register_forward_hook(hook)
                    try:
                        with torch.no_grad():
                            for b in x.split(10):
                                params.aux_container={};z=model(b,params=params);assert not torch.is_autocast_enabled('cuda');v=raw.pop();assert not raw and v.dtype==torch.float16;vs.append((v/v.norm(dim=-1,keepdim=True)).cpu().numpy().copy());fs.append(torch.nn.functional.normalize(v.float(),dim=-1).cpu().numpy().copy());t=params.aux_container['txt_feat'].detach();t=t/t.norm(dim=-1,keepdim=True);np_t=t.cpu().numpy().copy();ts.append(np_t)
                                rebuilt=(4*torch.as_tensor(vs[-1],device='cuda'))@t.t();torch.testing.assert_close(rebuilt,z,atol=0,rtol=0);zs.append(z.float().cpu().numpy().copy())
                    finally:h.remove();params.aux_container={}
                    value=dict(Vnative=np.concatenate(vs),F=np.concatenate(fs),Tnative=ts[0],logits=np.concatenate(zs));assert all(np.array_equal(t,ts[0]) for t in ts)
                    with np.load(entry['output']) as old:np.testing.assert_array_equal(value['logits'],old[entry['logit_key']][:len(x)]);np.testing.assert_array_equal(value['F'],old[entry['feature_key']][:len(x)])
                    if stage=='smoke':
                        with torch.no_grad():again=model(x,params=params).float().cpu().numpy();np.testing.assert_array_equal(value['logits'],again)
                    after=parameter_hash(model);assert before==after;path=out/f"{task['task_id']}_{kind}.npz";np.savez_compressed(path,**value);banks[kind]=value
                    row=dict(task_id=task['task_id'],dataset=task['dataset'],kind=kind,path=str(path.relative_to(run)),sha256=base.sha256(path),parameter_hash_before=before,parameter_hash_after=after,original_logits_and_F_bitexact=True,query_labels_used=False,training_performed=False,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved());assert row['peak_GPU_reserved_bytes']<=5*1024**3;stream.write(json.dumps(row)+'\n');stream.flush();rec['completed_states']+=1;save();del model,params,initial,archive;gc.collect();torch.cuda.empty_cache()
                if stage=='full':
                    scores={}
                    for a,va in [('B','joint'),('Q','Qwen')]:
                        for b,tb in [('B','joint'),('Q','Qwen')]:
                            v=torch.as_tensor(banks[va]['Vnative'],device='cuda');t=torch.as_tensor(banks[tb]['Tnative'],device='cuda');scores[a+b]=torch.cat([(4*c)@t.t() for c in v.split(10)]).float().cpu().numpy();del v,t
                    np.testing.assert_array_equal(scores['BB'],banks['joint']['logits']);np.testing.assert_array_equal(scores['QQ'],banks['Qwen']['logits']);path=out/f"{task['task_id']}_factorial.npz";np.savez_compressed(path,**scores)
                    stream.write(json.dumps(dict(task_id=task['task_id'],kind='factorial',path=str(path.relative_to(run)),sha256=base.sha256(path)))+'\n');stream.flush()
                del x
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,states=rec['completed_states'],seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)

def statistics(rows,cfg):
    draws=np.random.default_rng(83721).integers(0,2,(4000,4,2))
    def stat(fn):
        a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in cfg['datasets']],np.int64);boot=sum(a[j][draws[:,j]].sum(1) for j in range(4))*100/600
        return dict(mean_pp=float(a.sum()*100/600),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(a[j].sum()*100/150) for j,d in enumerate(cfg['datasets'])})
    accuracy={k:stat(lambda r:r['correct'][k]) for k in rows[0]['correct']};deltas={}
    for c in ['joint','Qwen_flat','Qwen_permuted','CLIP']:deltas['Qwen_ridge_minus_'+c]=stat(lambda r:r['correct']['Qwen_ridge']-r['correct'][c+'_ridge'])
    for c in ['BQ','QB','QQ']:deltas[c+'_minus_BB']=stat(lambda r:r['correct'][c]-r['correct']['BB'])
    gates={}
    for c in ['joint','Qwen_permuted']:
        v=deltas['Qwen_ridge_minus_'+c];gates[c+'_gain']=v['mean_pp']+1e-10>=.5;gates[c+'_CI']=v['CI95_pp'][0]>1e-10
    gates['self_corner_and_F_parity']=True
    return dict(accuracy=accuracy,deltas=deltas,gates=gates,visual_mechanism_gate_passed=all(gates.values()))

def analyze(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='full_completed';timer(60);check(run,m);lookup={(r['task_id'],r['kind']):r for r in read(run/'inputs.json')};rows=[];records=[];(run/'scores').mkdir();truth=np.repeat(np.arange(5),15)
    for task in read(run/'tasks.json'):
        scores={};counts={}
        for kind in ['joint','Qwen','Qwen_flat','Qwen_permuted','CLIP']:
            e=lookup[task['task_id'],kind]
            with np.load(e['output']) as z:s=ridge(processed(z[e['feature_key']]))
            scores[kind+'_ridge']=s;counts[kind+'_ridge']=int((s[25:].argmax(1)==truth).sum())
        with np.load(run/'full_outputs'/f"{task['task_id']}_factorial.npz") as z:
            for k in z.files:scores[k]=z[k].copy();counts[k]=int((z[k][25:].argmax(1)==truth).sum())
        p=run/'scores'/f"{task['task_id']}.npz";np.savez_compressed(p,**scores);records.append(dict(task_id=task['task_id'],path=str(p.relative_to(run)),sha256=base.sha256(p)));rows.append(dict(task_id=task['task_id'],dataset=task['dataset'],episode_id=task['episode_id'],correct=counts))
    result=statistics(rows,cfg);result.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),config=cfg,episodes=rows);write(run/'summary.json',result);write(run/'score_records.json',records);m['status']='completed_pending_audit';m['CPU_analysis_seconds']=time.monotonic()-start;m['analysis_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps({k:v for k,v in result.items() if k not in ['config','episodes']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','analysis']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='analysis':analyze(a.run.resolve())
    else:extract(a.run.resolve(),a.stage)
