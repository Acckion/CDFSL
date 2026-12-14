"""Freeze and execute the fixed activation-locus derivative prerequisite."""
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
from activation_locus_transfer import probe, metric, aggregate

ROOT = base.ROOT
CONFIG = ROOT/'experiments/configs/activation_locus_transfer.json'
def read(p): return json.loads(Path(p).read_text())
def write(p, v): Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n')
def rows(p): return [json.loads(s) for s in Path(p).read_text().splitlines()]
def timer(seconds):
    def stop(*_): raise TimeoutError('Registered stage resource limit')
    signal.signal(signal.SIGALRM, stop); signal.signal(signal.SIGTERM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def check(run, m):
    for p, h in m['source_hashes'].items(): assert base.sha256(ROOT/p) == base.sha256(run/Path(p).name) == h
    for p, h in m['parent_hashes'].items(): assert base.sha256(p) == h
    for p, h in m['artifact_hashes'].items(): assert base.sha256(run/p) == h
    for p, h in m['imported_source_sha256'].items(): assert base.sha256(ROOT/'clip_baseline'/p) == h
    assert base.sha256(ROOT/m['weights']) == m['weights_sha256']


def prepare():
    begin=time.monotonic(); timer(90); cfg=read(CONFIG)
    sp, qp = ROOT/cfg['support_run'], ROOT/cfg['query_run']
    sm, qm = read(sp/'metadata.json'), read(qp/'metadata.json')
    for p, m in [(sp, sm), (qp, qm)]: assert m['status'] == 'completed_audited' and read(p/'audit.json')['status'] == 'passed'
    tasks=read(qp/'tasks.json'); sr={r['task_id']:r for r in rows(sp/'full_records.jsonl')}; qr={r['task_id']:r for r in rows(qp/'full_records.jsonl')}
    tasks=sorted(tasks, key=lambda t:(cfg['datasets'].index(t['dataset']),t['episode_id']))
    assert len(tasks)==8 and {t['dataset'] for t in tasks}==set(cfg['datasets'])
    images=read(qp/'images.json'); values={}; parents=[p/name for p in [sp, qp] for name in ['metadata.json','audit.json','tasks.json','full_records.jsonl']]
    parents.append(qp/'images.json')
    for t in tasks:
        tid=t['task_id']; ps, pq=sp/sr[tid]['path'], qp/qr[tid]['path']
        assert base.sha256(ps)==sr[tid]['sha256'] and base.sha256(pq)==qr[tid]['sha256']
        parents.extend([ps,pq,Path(t['cached']['adapters'])]); assert base.sha256(t['cached']['adapters'])==t['cached']['adapters_sha256']
        t['locus_control'] = dict(support_path=str(ps),support_sha256=sr[tid]['sha256'],query_path=str(pq),query_sha256=qr[tid]['sha256'])
        with np.load(ps) as s,np.load(pq) as q:
            np.testing.assert_array_equal(s['text'],q['text']);np.testing.assert_array_equal(s['raw'],q['raw_support_batch5'])
            assert s['parameter_support_gradient'].shape==q['parameter_query_gradient'].shape==(884736,)
            for name,v in [('support_raw',s['raw']),('query_raw',q['raw']),('text',s['text']),
                           ('support_raw_gradient',s['support_raw_gradient']),('query_raw_gradient',q['query_raw_gradient'])]:
                values[tid+'__'+name]=v.copy()
    for row in images.values():
        assert base.sha256(row['path'])==row['sha256']
        with Image.open(row['path']) as im:im.verify()
    paths=['scripts/activation_locus_transfer.py','scripts/run_activation_locus_transfer.py','scripts/audit_activation_locus_transfer.py',
           'scripts/compare_adaptation.py','scripts/run_atha_specificity.py','scripts/atha_specificity.py',
           'scripts/relation_interaction_vjp_exact.py','scripts/relation_head_visibility.py','scripts/train_eval_gradient.py',
           'experiments/configs/activation_locus_transfer.json','docs/literature/activation_locus_transfer_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_activation_locus_transfer');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    write(run/'tasks.json',tasks);write(run/'images.json',images);np.savez(run/'inputs.npz',**values)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                     ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=30))
    m=dict(status='registered',config=cfg,source_hashes={p:base.sha256(ROOT/p) for p in paths},parent_hashes={str(p):base.sha256(p) for p in parents},
           artifact_hashes={p:base.sha256(run/p) for p in ['tasks.json','images.json','inputs.npz']},source_provenance=qm['source_provenance'],
           imported_source_sha256=qm['imported_source_sha256'],weights=qm['weights'],weights_sha256=qm['weights_sha256'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,
           CUDA_build=torch.version.cuda,CPU_prepare_seconds=time.monotonic()-begin,prepare_command=[sys.executable,*sys.argv],stages={},failures=[])
    write(run/'metadata.json',m);print(json.dumps(dict(run=str(run),CPU_prepare_seconds=m['CPU_prepare_seconds'])),flush=True)


def execute(run,stage):
    begin=time.monotonic();m=read(run/'metadata.json');assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=600-sum(r['elapsed_seconds'] for r in m['stages'].values());assert remaining>0;timer(min(120,remaining) if stage=='smoke' else remaining)
    rec=dict(status='running',command=[sys.executable,*sys.argv],new_tasks=0,completed_tasks=0);m['stages'][stage]=rec
    def save():rec['elapsed_seconds']=time.monotonic()-begin;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),initial_free_bytes=free,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state=torch.jit.load(str(ROOT/m['weights']),map_location='cpu').state_dict();tasks=read(run/'tasks.json');images=read(run/'images.json')
        if stage=='smoke':tasks=tasks[:1]
        old={r['task_id']:r for r in rows(run/'smoke_records.jsonl')} if stage=='full' else {}
        out=run/(stage+'_outputs');out.mkdir();inputs=np.load(run/'inputs.npz')
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False)
        with (run/(stage+'_records.jsonl')).open('x') as stream:
            for t in tasks:
                tid=t['task_id']
                if tid in old:
                    r=dict(old[tid],reused_smoke=True);assert base.sha256(run/r['path'])==r['sha256']
                    stream.write(json.dumps(r)+'\n');stream.flush();rec['completed_tasks']+=1;save();continue
                started=time.monotonic();xx=[];torch.cuda.reset_peak_memory_stats()
                for key in t['image_keys']:
                    row=images[key];assert base.sha256(row['path'])==row['sha256']
                    with Image.open(row['path']) as im:im.load();xx.append(transform(im.convert('RGB')))
                x=torch.stack(xx).cuda()
                with (run/(stage+'_'+tid+'.log')).open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    model,params,initial,names=new_model(t,state)
                assert state_hash(initial,names)==t['cached']['initial_adapters_sha256'];del initial
                archive=torch.load(t['cached']['adapters'],map_location='cpu',weights_only=True);trained=archive['trained']
                assert state_hash(trained,names)==t['cached']['trained_adapters_sha256']
                with torch.no_grad():
                    for name,p in model.named_parameters():
                        if name in trained:p.copy_(trained[name])
                assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==t['cached']['trained_adapters_sha256']
                inp={key:inputs[tid+'__'+key] for key in ['support_raw','query_raw','text','support_raw_gradient','query_raw_gradient']}
                arrays,info=probe(model,params,x,inp,stage=='smoke');p=out/(tid+'.npz');np.savez(p,**arrays);torch.cuda.synchronize()
                r=dict(task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],path=str(p.relative_to(run)),sha256=base.sha256(p),
                       checkpoint_state_sha256=t['cached']['trained_adapters_sha256'],seconds=time.monotonic()-started,
                       peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),**info)
                assert r['peak_GPU_reserved_bytes']<=5*1024**3
                stream.write(json.dumps(r)+'\n');stream.flush();rec['completed_tasks']+=1;rec['new_tasks']+=1;save()
                print(json.dumps(dict(stage=stage,task_id=tid,seconds=r['seconds'])),flush=True)
                del arrays,model,params,x,archive;gc.collect();torch.cuda.empty_cache()
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,status='completed',seconds=rec['elapsed_seconds'])),flush=True)
    except BaseException as e:
        rec['status']='failed';m['status']='technical_failure';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def summary(run):
    started=time.monotonic();timer(45);m=read(run/'metadata.json');assert m['status']=='full_completed';check(run,m)
    tasks=read(run/'tasks.json');records={r['task_id']:r for r in rows(run/'full_records.jsonl')};episodes=[]
    for t in tasks:
        with np.load(t['locus_control']['support_path']) as s,np.load(t['locus_control']['query_path']) as q:
            metrics=dict(native_QKV=metric(s['parameter_support_gradient'],q['parameter_query_gradient']))
        with np.load(run/records[t['task_id']]['path']) as z:
            for kind in ['post_MLP','post_block']:metrics[kind]=metric(z[kind+'__support_gradient'],z[kind+'__query_gradient'])
        episodes.append(dict(task_id=t['task_id'],dataset=t['dataset'],episode_id=t['episode_id'],metrics=metrics))
    result=aggregate(tasks,episodes,m['config']['datasets']);write(run/'summary.json',result)
    m['artifact_hashes']['summary.json']=base.sha256(run/'summary.json');m['status']='computed_pending_audit';m['CPU_summary_seconds']=time.monotonic()-started
    m['summary_command']=[sys.executable,*sys.argv];write(run/'metadata.json',m);print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path)
    p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summary(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
