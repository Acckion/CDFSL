"""Register a fixed source-only pair task, then score two frozen2Bcheckpoints."""
import argparse
from datetime import datetime, timezone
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
from pretrained_pair_comparator import reference_formatter, tokenize, parameter_hash, ranking_summary

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/pretrained_pair_comparator_source.json'
REFERENCE = Path('/tmp/cdfsl_reranker_review_20261020/qwen3_vl_reranker.py')


def read(p):return json.loads(Path(p).read_text())
def write(p, x):Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f, 'sha256').hexdigest()
def limit(seconds):
    def stop(*_):raise TimeoutError('Fixed stage cap')
    signal.signal(signal.SIGALRM, stop);signal.signal(signal.SIGTERM, stop);signal.setitimer(signal.ITIMER_REAL, seconds)
def check(run, m):
    for p, h in m['source_hashes'].items():assert sha(ROOT / p) == sha(run / Path(p).name) == h
    for p, h in m['parent_hashes'].items():assert sha(p) == h
    for p, h in m['artifact_hashes'].items():assert sha(run / p) == h


def prepare():
    started = time.monotonic();limit(60);cfg = read(CONFIG);source = ROOT / cfg['source_run'];pm = read(source / 'metadata.json')
    assert pm['status'] == 'completed_audited' and read(source / 'audit.json')['status'] == 'passed'
    spec = read(source / 'source_images.json')['validation'];index = read(spec['index']);assert len(spec['array_ids']) == 256
    assert sha(spec['index']) == spec['index_sha256'] and sha(spec['array_path']) == spec['array_sha256']
    with np.load(source / 'source_features.npz') as z:clip = z['validation_X'].astype(np.float64)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True);similarity = clip @ clip.T
    label_by_array_id = {int(i): c for c, name in enumerate(index['class_names']) for i in index['class_indices'][name]}
    labels = np.array([label_by_array_id[int(i)] for i in spec['array_ids']]);classes = sorted(set(labels.tolist()));assert len(classes) == 16
    assert all(np.sum(labels == c) == 16 for c in classes)
    rng = np.random.default_rng(83861);anchors = [];pairs = []
    for c in classes:
        ids = np.flatnonzero(labels == c)
        for anchor in rng.choice(ids, size=8, replace=False):
            positive = int(rng.choice(ids[ids != anchor]));other = np.flatnonzero(labels != c);negative = int(other[np.argmax(similarity[anchor, other])]);i = len(anchors)
            anchors.append(dict(anchor_id=i, source_class=int(c), anchor=int(anchor), positive=positive, negative=negative))
            for kind, doc in [('positive', positive), ('negative', negative)]:pairs.append(dict(pair_id=len(pairs), anchor_id=i, kind=kind, query=int(anchor), document=doc))
    array = np.load(spec['array_path'], mmap_mode='r');images = []
    from torchvision.transforms import functional as vf, InterpolationMode
    for pos, sid in enumerate(spec['array_ids']):
        arr = array[sid];assert arr.shape == (84, 84, 3) and arr.dtype == np.uint8
        h = hashlib.sha256(arr.tobytes()).hexdigest();assert h == spec['image_sha256'][pos] == index['image_sha256'][sid]
        crop = vf.center_crop(vf.resize(Image.fromarray(arr).convert('RGB'), [257, 257], InterpolationMode.BILINEAR), [224, 224])
        images.append(dict(position=pos, array_id=sid, raw_sha256=h, crop224_sha256=hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()))
    models = {};verified = {};parents = [source / f for f in ['metadata.json', 'audit.json', 'source_images.json', 'source_features.npz']] + [Path(spec['index']), Path(spec['array_path'])]
    for name in cfg['model_order']:
        folder = ROOT / cfg[name]['folder'];manifest = read(folder / 'download_manifest.json');assert manifest['revision'] == cfg[name]['revision']
        parents.append(folder / 'download_manifest.json')
        for f in manifest['files']:
            actual = sha(folder / f['name']);assert actual == f['sha256'];parents.append(folder / f['name']);verified[str(folder / f['name'])] = actual
        models[name] = dict(folder=str(folder), revision=manifest['revision'], manifest_sha256=sha(folder / 'download_manifest.json'), files=manifest['files'])
    assert verified[str(ROOT / cfg['Reranker']['folder'] / 'model.safetensors')] == cfg['Reranker']['expected_safetensors_sha256']
    failure_path = ROOT / cfg['Reranker']['folder'] / 'first_download_failure.json'
    download_recovery = read(failure_path) if failure_path.exists() else None
    if failure_path.exists():parents.append(failure_path)
    preflight = ROOT / 'experiments/runs/20261019T224415_560249Z_pretrained_pair_comparator_preflight/metadata.json'
    assert read(preflight)['GPU_seconds'] == 0
    parents.append(preflight)
    parents.append(ROOT / cfg['technical_continuation']['failed_prepare'] / 'metadata.json')
    old_gpu = ROOT / cfg['technical_continuation']['failed_GPU_run'] / 'metadata.json'
    prior = read(old_gpu)
    assert prior['status'] == 'technical_failure' and prior['GPU_stage']['completed_models'] == 0
    assert prior['GPU_stage']['elapsed_seconds'] == cfg['technical_continuation']['failed_GPU_seconds']
    parents.append(old_gpu)
    assert sha(REFERENCE) == '7f55d5598d0e93585dcd9de7cad522756bb9eed7b1e783a66f8d53a1f7f47e6c'
    paths = ['scripts/run_pretrained_pair_comparator_source.py', 'scripts/pretrained_pair_comparator.py', 'scripts/audit_pretrained_pair_comparator_source.py', 'scripts/fetch_qwen_reranker.py', str(CONFIG.relative_to(ROOT)), 'docs/literature/pretrained_comparator_scope_20261020.json', 'docs/EXPERIMENT_RULES.md']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_pretrained_pair_comparator_source');run.mkdir()
    for p in paths:shutil.copy2(ROOT / p, run / Path(p).name)
    shutil.copy2(REFERENCE, run / 'official_qwen3_vl_reranker.py')
    write(run / 'source_images.json', dict(array_path=spec['array_path'], index=spec['index'], images=images))
    write(run / 'anchors.json', anchors);write(run / 'pairs.json', pairs);np.savez(run / 'source_inputs.npz', CLIP=clip, source_labels=labels)
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']), ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:(run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    write(run / 'metadata.json', dict(status='registered', config=cfg, source_hashes={p:sha(ROOT / p) for p in paths}, parent_hashes={str(p):verified.get(str(p)) or sha(p) for p in parents},
          artifact_hashes={p:sha(run / p) for p in ['official_qwen3_vl_reranker.py','source_images.json','anchors.json','pairs.json','source_inputs.npz']}, models=models,
          imported_source_sha256=pm['imported_source_sha256'], source_provenance=pm['source_provenance'], source_index_sha256=spec['index_sha256'], source_array_sha256=spec['array_sha256'],
          git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(), python=sys.version, numpy=np.__version__, torch=torch.__version__, CUDA_build=torch.version.cuda,
          CPU_prepare_seconds=time.monotonic()-started, prepare_command=[sys.executable,*sys.argv], download_recovery=download_recovery,
          pre_registration_failure=str(preflight), prior_CPU_prepare_upper_bound_seconds=120+prior['CPU_prepare_seconds'], failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0);print(run,flush=True)


def execute(run):
    started=time.monotonic();m=read(run/'metadata.json');limit(300-m['config']['technical_continuation']['failed_GPU_seconds']);assert m['status']=='registered';m['status']='running';stage=dict(command=[sys.executable,*sys.argv],status='running',completed_models=0);m['GPU_stage']=stage
    def save():stage['elapsed_seconds']=time.monotonic()-started;write(run/'metadata.json',m)
    save()
    try:
        check(run,m);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=5.5*1024**3;stage.update(GPU_name=torch.cuda.get_device_name(),CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),initial_free_bytes=free);(run/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        from transformers import Qwen3VLForConditionalGeneration,AutoProcessor
        import transformers
        assert transformers.__version__=='4.57.1'
        stage.update(python=sys.version,executable=sys.executable,torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__)
        (run/'GPU-pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','--disable-pip-version-check','freeze']))
        cfg=m['config'];spec=read(run/'source_images.json');array=np.load(spec['array_path'],mmap_mode='r');pairs=read(run/'pairs.json');anchors=read(run/'anchors.json');ref=reference_formatter(run/'official_qwen3_vl_reranker.py')
        from torchvision.transforms import functional as vf,InterpolationMode
        images=[]
        for row in spec['images']:
            arr=array[row['array_id']];assert hashlib.sha256(arr.tobytes()).hexdigest()==row['raw_sha256'];im=vf.center_crop(vf.resize(Image.fromarray(arr).convert('RGB'),[257,257],InterpolationMode.BILINEAR),[224,224]);assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==row['crop224_sha256'];images.append(im)
        processor=AutoProcessor.from_pretrained(m['models']['Reranker']['folder'],trust_remote_code=False,local_files_only=True,min_pixels=50176,max_pixels=50176,padding_side='left')
        vocab=processor.tokenizer.get_vocab();yes,no=vocab['yes'],vocab['no'];smoke_ids=[0,1,16,17];records=[];scores={};(run/'outputs').mkdir()
        for name in cfg['model_order']:
            begin=time.monotonic();torch.cuda.reset_peak_memory_stats();folder=m['models'][name]['folder'];ownp=AutoProcessor.from_pretrained(folder,trust_remote_code=False,local_files_only=True);assert ownp.tokenizer.get_vocab()==vocab
            lm=Qwen3VLForConditionalGeneration.from_pretrained(folder,trust_remote_code=False,local_files_only=True,dtype=torch.bfloat16,device_map={'':'cpu'},attn_implementation='sdpa').eval().requires_grad_(False)
            assert lm.config.tie_word_embeddings and all(p.dtype==torch.bfloat16 for p in lm.parameters())
            projection=(lm.lm_head.weight[yes]-lm.lm_head.weight[no]).detach().clone()[None];model=lm.model;del lm;gc.collect();model=model.cuda();projection=projection.cuda();before=parameter_hash(model,projection)
            logits=np.empty(256,np.float32);hidden=np.empty((256,2048),np.float32);input_records={};repeat=[]
            def score(i,parity=False):
                pair=pairs[i];inp=tokenize(processor,images[pair['query']],images[pair['document']],cfg['instruction'],ref if parity else None)
                digest={k:hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for k,v in inp.items()}
                inp=inp.to('cuda');inp['pixel_values']=inp['pixel_values'].to(torch.bfloat16)
                with torch.inference_mode():
                    h=model(**inp,use_cache=False).last_hidden_state[:,-1];z=torch.nn.functional.linear(h,projection).flatten()
                return h.float().cpu().numpy()[0].copy(),float(z.float().cpu()[0]),digest
            for i in smoke_ids:
                h,z,digest=score(i,True);assert np.isfinite(h).all() and np.isfinite(z);reference=float(h.astype(np.float64)@projection.float().cpu().numpy()[0].astype(np.float64));assert abs(reference-z)<=.01+.005*abs(reference)
                hidden[i],logits[i],input_records[i]=h,z,digest
                if i in [0,16]:
                    hh,zz,dd=score(i,True);np.testing.assert_array_equal(h,hh);assert z==zz and digest==dd;repeat.append(i)
            # No full source scoring starts until both-class real-image checks pass.
            for i in range(256):
                if i in smoke_ids:continue
                h,z,digest=score(i);assert np.isfinite(h).all() and np.isfinite(z);hidden[i],logits[i],input_records[i]=h,z,digest
            after=parameter_hash(model,projection);assert before==after and all(p.grad is None for p in model.parameters())
            path=run/'outputs'/(name+'.npz');np.savez(path,logits=logits,hidden=hidden,projection=projection.float().cpu().numpy(),official_sigmoid_BF16=torch.sigmoid(torch.tensor(logits,dtype=torch.bfloat16)).float().numpy())
            rec=dict(model=name,path=str(path.relative_to(run)),sha256=sha(path),parameter_hash_before=before,parameter_hash_after=after,parameters_unchanged=True,steps=0,quantized=False,dtype='torch.bfloat16',smoke_pair_ids=smoke_ids,repeated_pair_ids=repeat,official_formatter_parity=True,input_hashes={str(k):v for k,v in input_records.items()},seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
            assert rec['peak_GPU_reserved_bytes']<=5*1024**3;records.append(rec);write(run/'model_records.json',records);scores[name]=logits.reshape(128,2);stage['completed_models']+=1;save();del model,projection,ownp,hidden;gc.collect();torch.cuda.empty_cache()
        assert records[0]['input_hashes']==records[1]['input_hashes']
        with np.load(run/'source_inputs.npz') as z:x=z['CLIP']
        clip=np.array([[x[a['anchor']]@x[a[k]] for k in ['positive','negative']] for a in anchors]);result=ranking_summary(scores,clip,np.array([a['source_class'] for a in anchors]));result.update(status='pending_independent_audit',run=str(run.relative_to(ROOT)),target_data_used=False,new_training=0)
        write(run/'summary.json',result);stage['status']='completed';m['status']='completed_pending_audit';save();print(json.dumps(result),flush=True)
    except BaseException as e:
        stage['status']='failed';m['status']='technical_failure';m['failures'].append(dict(type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path);a=p.parse_args()
    if a.prepare:prepare()
    else:execute(a.run.resolve())
