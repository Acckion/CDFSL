"""CPU provenance/parity and missing-control screen for existing source pairs."""
import argparse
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
from PIL import Image
import torch
from paired_information_control import cosine_scores,summarize

ROOT=Path(__file__).resolve().parents[1];CONFIG=ROOT/'experiments/configs/paired_information_control.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def timer(seconds):
    def stop(*_):raise TimeoutError('Cumulative CPU180second cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)
def thash(t):return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def check(run,m):
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifact_hashes'].items():assert sha(run/p)==h


def prepare():
    begin=time.monotonic();timer(150);torch.set_num_threads(2);cfg=read(CONFIG)
    pair,visual,feature=[ROOT/cfg[k] for k in ['pair_run','visual_run','feature_run']]
    pm,vm,fm=[read(p/'metadata.json') for p in [pair,visual,feature]]
    for p,m in [(pair,pm),(visual,vm),(feature,fm)]:assert m['status']=='completed_audited' and read(p/'audit.json')['status']=='passed'
    for name,h in pm['artifact_hashes'].items():assert sha(pair/name)==h
    assert sha(visual/'source_qwen_features.npz')==vm['feature_sha256']
    assert sha(visual/'batch_records.json')==vm['batch_records_sha256']
    assert sha(feature/'source_features.npz')==fm['feature_sha256']
    assert not read(pair/'summary.json')['source_capability_gate_passed']
    assert pm['models']['Instruct']['manifest_sha256']==vm['model_manifest_sha256']
    assert pm['models']['Instruct']['revision']==vm['config']['model_revision']=='89644892e4d85e24eaac8bacfd4f463576704203'
    specs=read(feature/'source_images.json');vspecs=read(visual/'source_images.json');assert specs==vspecs
    spec=specs['validation'];images=read(pair/'source_images.json');anchors=read(pair/'anchors.json');pairs=read(pair/'pairs.json')
    assert len(anchors)==128 and len(pairs)==len(images['images'])==256
    assert [row['array_id'] for row in images['images']]==spec['array_ids']
    assert images['array_path']==spec['array_path'] and images['index']==spec['index']
    assert sha(spec['array_path'])==spec['array_sha256'] and sha(spec['index'])==spec['index_sha256']
    parents=[p/n for p,names in [(pair,['metadata.json','audit.json','summary.json','source_images.json','anchors.json','pairs.json','source_inputs.npz','model_records.json']),
                                (visual,['metadata.json','audit.json','source_images.json','source_qwen_features.npz','batch_records.json']),
                                (feature,['metadata.json','audit.json','source_images.json','source_features.npz'])] for n in names]
    parents.extend([Path(spec['array_path']),Path(spec['index'])])
    record=next(r for r in read(pair/'model_records.json') if r['model']=='Instruct')
    assert sha(pair/record['path'])==record['sha256'];parents.append(pair/record['path'])
    with np.load(pair/'source_inputs.npz') as z:clip=z['CLIP'].copy();labels=z['source_labels'].copy()
    with np.load(pair/record['path']) as z:logits=z['logits'].copy()
    with np.load(visual/'source_qwen_features.npz') as z:qwen=z['validation_V'].astype(np.float64)
    with np.load(feature/'source_features.npz') as z:dino=z['validation_T'].astype(np.float64)
    for a in [qwen,dino]:
        assert np.isfinite(a).all() and np.all(np.linalg.norm(a,axis=1)>0)
        a/=np.linalg.norm(a,axis=1,keepdims=True)
    assert qwen.shape==(256,2048) and dino.shape==(256,768) and clip.shape==(256,512) and logits.shape==(256,)
    paths=['scripts/paired_information_control.py','scripts/run_paired_information_control.py','scripts/audit_paired_information_control.py',
           'scripts/run_qwen_source_comparison.py','scripts/run_multiimage_support.py','scripts/pretrained_pair_comparator.py',
           'experiments/configs/paired_information_control.json','docs/literature/paired_information_control_20261020.json','docs/EXPERIMENT_RULES.md']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_paired_information_control');run.mkdir()
    for p in paths:shutil.copy2(ROOT/p,run/Path(p).name)
    m=dict(status='preparing',config=cfg,source_hashes={p:sha(ROOT/p) for p in paths},parent_hashes={},artifact_hashes={},
           source_provenance=pm['source_provenance'],same_model_revision=vm['config']['model_revision'],same_model_manifest_sha256=vm['model_manifest_sha256'],
           visual_runtime=vm['config']['observer'],pair_runtime=pm['config']['model_protocol'],
           git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,torch=torch.__version__,
           CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),prepare_command=[sys.executable,*sys.argv],failures=[])
    write(run/'metadata.json',m)
    try:
        # Only local preprocessing assets are loaded; no model weights/forward.
        from transformers import AutoProcessor,__version__ as transformers_version
        processors={}
        for name in ['Instruct','Reranker']:
            folder=Path(pm['models'][name]['folder']);manifest=folder/'download_manifest.json'
            assert sha(manifest)==pm['models'][name]['manifest_sha256'];parents.append(manifest)
            for item in pm['models'][name]['files']:
                if item['name'].endswith(('.json','.txt','.jinja')):
                    p=folder/item['name'];assert sha(p)==item['sha256'];parents.append(p)
            processors[name]=AutoProcessor.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,min_pixels=50176,max_pixels=50176)
        raw=np.load(spec['array_path'],mmap_mode='r');crops=[];pixels=[];checks=[]
        for i,row in enumerate(images['images']):
            arr=raw[row['array_id']];assert arr.shape==(84,84,3) and arr.dtype==np.uint8
            assert hashlib.sha256(arr.tobytes()).hexdigest()==row['raw_sha256']==spec['image_sha256'][i]
            crop=Image.fromarray(arr).convert('RGB').resize((257,257),Image.Resampling.BILINEAR).crop((16,16,240,240))
            assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()==row['crop224_sha256']
            a=processors['Reranker'].image_processor(images=[crop],do_resize=False,return_tensors='pt')
            b=processors['Instruct'].image_processor(images=[crop],return_tensors='pt')
            assert a['image_grid_thw'].tolist()==b['image_grid_thw'].tolist()==[[1,14,14]]
            torch.testing.assert_close(a['pixel_values'],b['pixel_values'],atol=0,rtol=0)
            pixels.append(a['pixel_values']);crops.append(crop)
            checks.append(dict(position=i,array_id=row['array_id'],raw_sha256=row['raw_sha256'],crop224_sha256=row['crop224_sha256'],single_image_pixel_sha256=thash(a['pixel_values'])))
        batches=[b for b in read(visual/'batch_records.json') if b['image_keys'][0].startswith('miniImageNet:validation:')];assert len(batches)==53
        positions={f'miniImageNet:validation:{i}':j for j,i in enumerate(spec['array_ids'])}
        for batch in batches:
            ids=[positions[k] for k in batch['image_keys']]
            v=processors['Instruct'].image_processor(images=[crops[i] for i in ids],return_tensors='pt')['pixel_values']
            assert hashlib.sha256(v.float().numpy().tobytes()).hexdigest()==batch['pixel_values_sha256']
            torch.testing.assert_close(v,torch.cat([pixels[i] for i in ids]),atol=0,rtol=0)
        for i,p in enumerate(pairs):
            assert p['pair_id']==i
            assert thash(torch.cat([pixels[p['query']],pixels[p['document']]],0))==record['input_hashes'][str(i)]['pixel_values']
        write(run/'input_parity.json',dict(status='passed',source_images=256,old_validation_batches=53,pair_pixel_hashes=256,
                                         same_model_manifest=True,Instruct_Reranker_pixels_equal=True,image_checks=checks))
        write(run/'anchors.json',anchors);write(run/'pairs.json',pairs)
        np.savez(run/'inputs.npz',CLIP=clip,DINO=dino,Qwen_visual=qwen,Instruct_pair=logits.reshape(128,2),source_labels=labels)
        for name,cmd in [('git-status.txt',['git','status','--short']),('git.diff',['git','diff','--no-ext-diff']),
                         ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
            (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT,timeout=25))
        m.update(status='registered',transformers=transformers_version,parent_hashes={str(p):sha(p) for p in parents},
                 artifact_hashes={p:sha(run/p) for p in ['input_parity.json','anchors.json','pairs.json','inputs.npz']},CPU_prepare_seconds=time.monotonic()-begin)
        write(run/'metadata.json',m);print(json.dumps(dict(run=str(run),status=m['status'],CPU_prepare_seconds=m['CPU_prepare_seconds'])),flush=True)
    except BaseException as e:
        m['status']='technical_failure';m['CPU_prepare_seconds']=time.monotonic()-begin;m['failures'].append(dict(type=type(e).__name__,message=str(e)));write(run/'metadata.json',m);raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def compute(run):
    begin=time.monotonic();m=read(run/'metadata.json');assert m['status']=='registered';timer(180-m['CPU_prepare_seconds']);check(run,m)
    anchors=read(run/'anchors.json');z=np.load(run/'inputs.npz');scores=dict(Instruct_pair=z['Instruct_pair'].copy())
    for name in ['Qwen_visual','CLIP','DINO']:scores[name]=cosine_scores(z[name],anchors)
    np.savez(run/'scores.npz',**scores);write(run/'summary.json',summarize(scores,anchors))
    for p in ['scores.npz','summary.json']:m['artifact_hashes'][p]=sha(run/p)
    m.update(status='computed_pending_audit',CPU_compute_seconds=time.monotonic()-begin,compute_command=[sys.executable,*sys.argv]);write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(status=m['status'],CPU_compute_seconds=m['CPU_compute_seconds'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:compute(a.run.resolve())
