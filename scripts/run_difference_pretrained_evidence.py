"""One bounded80-task frozen comparison-pretrained evidence diagnosis."""
import argparse
import contextlib
from datetime import datetime,timezone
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
from PIL import Image,ImageFile
import torch
import compare_adaptation as base
from difference_pretrained_evidence import models,pack,original_pack_reference,observe,readouts,summarize

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/difference_pretrained_evidence.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def model_hash(model):
    h=hashlib.sha256()
    for name,t in model.named_parameters():
        h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def prepare():
    start=time.monotonic();cfg=read(CONFIG);parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert read(parent/'audit.json')['status']=='passed'
    assert base.sha256(ROOT/cfg['weights'])==cfg['weights_sha256'] and (ROOT/cfg['weights']).stat().st_size==cfg['weights_bytes']
    assert base.sha256(ROOT/cfg['original_weights'])==cfg['original_weights_sha256']
    tasks=read(parent/'tasks.json');old={r['task_id']:r for r in map(json.loads,(parent/'full_conditions.jsonl').read_text().splitlines())}
    for t in tasks:
        r=old[t['task_id']];assert base.sha256(r['output'])==r['output_sha256'];t['cached']={k:r[k] for k in ['output','output_sha256']}
    for d,disk in cfg['datasets'].items():
        ip=ROOT/'datasets'/disk/'novel.json';mp=ip.with_name(pm['config']['manifest']);index,manifest=base.load_manifest(ip,mp)
        assert base.sha256(ip)==pm['sources'][d]['index_sha256'] and base.sha256(mp)==pm['sources'][d]['manifest_sha256']
        for t in [t for t in tasks if t['dataset']==d]:assert t['assignments']==manifest['episodes'][t['episode_id']]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_difference_pretrained_evidence');run.mkdir();write(run/'tasks.json',tasks);shutil.copy2(parent/'images.json',run/'images.json')
    ref=ROOT/cfg['reference_directory'];records=read(ref/'FGAesQ_reference.json')['files']+[read(ref/'OpenAI_model_reference.json')];references={}
    for r in records:
        path=Path(r['local_path']);b=path.read_bytes();assert base.sha256(path)==r['sha256'];assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==r['git_blob_sha']
        relative=path.relative_to(ref/'reference');dest=run/'reference'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest);references[str(relative)]=r
    hashes={}
    for f in ['scripts/run_difference_pretrained_evidence.py','scripts/difference_pretrained_evidence.py','scripts/audit_difference_pretrained_evidence.py','scripts/compare_adaptation.py','scripts/layer_information.py','experiments/configs/difference_pretrained_evidence.json','docs/literature/difference_pretrained_evidence_20261019.json']:
        hashes[f]=base.sha256(ROOT/f);shutil.copy2(ROOT/f,run/Path(f).name)
    for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:(run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=40))
    for f,h in pm['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/f)==h
    meta=dict(status='frozen',config=cfg,command=[sys.executable,*sys.argv],source_hashes=hashes,references=references,imported_source_sha256=pm['imported_source_sha256'],parent_metadata_sha256=base.sha256(parent/'metadata.json'),parent_audit_sha256=base.sha256(parent/'audit.json'),sources=pm['sources'],tasks_sha256=base.sha256(run/'tasks.json'),images_sha256=base.sha256(run/'images.json'),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,torch=torch.__version__,numpy=np.__version__,CPU_prepare_seconds=time.monotonic()-start,stages={},failures=[],target_unlabeled_adaptation=False,query_label_tuning=False,new_neural_training_fits=0)
    assert meta['CPU_prepare_seconds']<cfg['budget']['CPU_prepare_seconds_max'];write(run/'metadata.json',meta);print(json.dumps(dict(run=str(run),seconds=meta['CPU_prepare_seconds'])),flush=True)

def execute(run,stage):
    m=read(run/'metadata.json');cfg=m['config'];assert stage not in m['stages']
    if stage=='full':assert m['stages']['smoke']['status']=='completed'
    remaining=cfg['budget']['GPU_total_seconds_max']-sum(s['seconds'] for s in m['stages'].values());assert remaining>0
    start=time.monotonic();rec=dict(status='running',completed_tasks=0,command=[sys.executable,*sys.argv]);m['stages'][stage]=rec
    def save():rec['seconds']=time.monotonic()-start;write(run/'metadata.json',m)
    def timeout(*_):raise TimeoutError('Registered GPU wall-time cap')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(int(remaining));save()
    try:
        for f,h in m['source_hashes'].items():assert base.sha256(ROOT/f)==h==base.sha256(run/Path(f).name)
        for f,h in m['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/f)==h
        for f,r in m['references'].items():assert base.sha256(run/'reference'/f)==r['sha256']
        assert base.sha256(run/'tasks.json')==m['tasks_sha256'] and base.sha256(run/'images.json')==m['images_sha256']
        torch.set_num_threads(2);torch.manual_seed(2211);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        b=cfg['budget'];torch.cuda.set_per_process_memory_fraction(b['gpu_memory_limit_gib']*1024**3/torch.cuda.get_device_properties(0).total_memory);free,_=torch.cuda.mem_get_info();assert free>=b['minimum_free_memory_gib']*1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),CUDA_build=torch.version.cuda,initial_free_bytes=free)
        (run/(stage+'_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        assert base.sha256(ROOT/cfg['weights'])==cfg['weights_sha256'];checkpoint=torch.load(ROOT/cfg['weights'],map_location='cpu',weights_only=True)
        cs=torch.jit.load(str(ROOT/cfg['original_weights']),map_location='cpu').state_dict()
        with (run/(stage+'_model.log')).open('w') as log,contextlib.redirect_stdout(log):observers=models(run/'reference',cs,checkpoint)
        before={k:model_hash(v) for k,v in observers.items()};position=observers['Fine'].clip_model.visual.positional_embedding.detach().cpu().clone();write(run/(stage+'_position.json'),dict(shape=list(position.shape),sha256=hashlib.sha256(position.numpy().tobytes()).hexdigest()))
        for v in observers.values():v.cuda()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);ImageFile.LOAD_TRUNCATED_IMAGES=False;rec['preprocessing']=repr(transform)
        tasks=read(run/'tasks.json');images=read(run/'images.json')
        if stage=='smoke':tasks=[next(t for t in tasks if t['task_id']==tid) for tid in b['smoke_support_tasks']]
        out=run/(stage+'_outputs');out.mkdir();torch.cuda.reset_peak_memory_stats()
        with (run/(stage+'_tasks.jsonl')).open('x') as stream:
            for task in tasks:
                tick=time.monotonic();keys=task['image_keys'][:25] if stage=='smoke' else task['image_keys'];xs=[]
                for key in keys:
                    item=images[key];assert base.sha256(item['path'])==item['sha256']
                    with Image.open(item['path']) as im:im.verify()
                    with Image.open(item['path']) as im:xs.append(transform(im.convert('RGB')))
                xs=torch.stack(xs);features={k:[] for k in ['Fine','OriginalPath','IQA']};checks=dict(query_labels_passed_to_observer=False,same_input_for_both_observers=True,masks_cloned_per_forward=True)
                if stage=='smoke':
                    a=pack(xs[:1],position);z=original_pack_reference(run/'reference',xs[0],position)
                    for actual,expected in zip(a,z):torch.testing.assert_close(actual[0],expected,atol=0,rtol=0)
                    checks['official_small_image_packing_bitexact']=True
                    control=observers['OriginalPath'];scale=control.scale_embedding.detach().clone()
                    with torch.no_grad():
                        control.scale_embedding.zero_();packed=tuple(v.cuda() for v in pack(xs[:8],cs['visual.positional_embedding'].float(),unpad=True));feat,_=observe(control,packed);ref=control.clip_model.encode_image(xs[:8].cuda()).float();ref=torch.nn.functional.normalize(ref,dim=-1).cpu().numpy();np.testing.assert_allclose(feat,ref,atol=5e-5,rtol=0);control.scale_embedding.copy_(scale)
                    checks['original_unpadded_forward_parity_max_error']=float(np.abs(feat-ref).max())
                for batch in xs.split(b['batch_size']):
                    packed=tuple(v.cuda() for v in pack(batch,position));mask=packed[2].clone()
                    for name,model in observers.items():
                        feat,quality=observe(model,packed);features[name].append(feat)
                        if name=='Fine':features['IQA'].append(quality)
                    torch.testing.assert_close(mask,packed[2],rtol=0,atol=0)
                features={k:np.concatenate(v) for k,v in features.items()}
                for k,v in features.items():assert v.shape==(len(keys),10 if k=='IQA' else 512) and np.isfinite(v).all();np.testing.assert_allclose(np.linalg.norm(v,axis=1),1,atol=2e-6,rtol=0)
                if stage=='smoke':
                    one,_=observe(observers['Fine'],tuple(v.cuda() for v in pack(xs[:1],position)));np.testing.assert_allclose(one,features['Fine'][:1],atol=5e-5,rtol=0);checks['per_image_batch_parity_max_error']=float(np.abs(one-features['Fine'][:1]).max())
                result=dict(task_id=task['task_id'],dataset=task['dataset'],checks=checks,seconds=time.monotonic()-tick)
                if stage=='full':
                    old=task['cached'];assert base.sha256(old['output'])==old['output_sha256']
                    with np.load(old['output']) as z:scores=readouts(z['adapted_F'],z['frozen_F'],features['Fine'],features['OriginalPath'],features['IQA']);scores['native']=z['native_logits']
                    for name,data in [('features',features),('scores',scores)]:p=out/(task['task_id']+'_'+name+'.npz');np.savez(p,**data);result[name]=str(p);result[name+'_sha256']=base.sha256(p)
                stream.write(json.dumps(result)+'\n');stream.flush();rec['completed_tasks']+=1;save()
        after={k:model_hash(v) for k,v in observers.items()};assert before==after
        rec.update(observer_hashes_before=before,observer_hashes_after=after,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved());assert rec['peak_GPU_reserved_bytes']<=b['gpu_memory_limit_gib']*1024**3
        rec['status']='completed';m['status']=stage+'_completed';save();print(json.dumps(dict(stage=stage,tasks=rec['completed_tasks'],seconds=rec['seconds'],peak_GPU_bytes=rec['peak_GPU_bytes'])),flush=True)
    except BaseException as e:rec['status']='failed';m['status']='failed';m['failures'].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.alarm(0)

def summary(run):
    start=time.monotonic();m=read(run/'metadata.json');assert m['stages']['full']['status']=='completed';rows=[];records=list(map(json.loads,(run/'full_tasks.jsonl').read_text().splitlines()));assert len(records)==80
    for r in records:
        assert base.sha256(r['scores'])==r['scores_sha256']
        with np.load(r['scores']) as z:acc={k:float((z[k][25:].argmax(1)==np.repeat(np.arange(5),15)).mean()) for k in z.files}
        rows.append(dict(task_id=r['task_id'],dataset=r['dataset'],accuracy=acc))
    write(run/'per_episode.json',rows);s=summarize(rows,m['config']);s['CPU_summary_seconds']=time.monotonic()-start;write(run/'summary.json',s);print(json.dumps(dict(primary=s['primary_deltas'],continue_gate=s['continue_gate_passed'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--stage',choices=['smoke','full','summary']);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=='summary':summary(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)
