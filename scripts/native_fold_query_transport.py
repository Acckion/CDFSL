"""Restore archived native adapters and score query images without training."""
import copy,json,os,resource,shutil,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import compare_adaptation as base
from run_frozen_evidence_audit import parameter_hash

ROOT=base.ROOT;CONFIG=ROOT/'experiments/configs/native_fold_query_transport.json';RUN=None;GPU_STARTED=None;STARTED=None


def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def read(p):return json.loads(p.read_text())


def own_gpu_mib():
    out=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    for line in out.splitlines():
        fields=[x.strip() for x in line.split(',')]
        if len(fields)==2 and fields[0]==str(os.getpid()):return int(fields[1])
    return None


def main():
    global RUN,GPU_STARTED,STARTED
    started=time.monotonic();cfg=read(CONFIG);parent=ROOT/cfg['native_fold_run'];meta=read(parent/'metadata.json')
    STARTED=started
    def terminated(_signum,_frame):raise TimeoutError('External fixed wall-time limit reached')
    signal.signal(signal.SIGTERM,terminated)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(cfg['budget']['physical_GPU'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_native_fold_query_transport');run.mkdir();RUN=run;(run/'source').mkdir();(run/'outputs').mkdir()
    sources=[Path(__file__),CONFIG,ROOT/'scripts/compare_adaptation.py',ROOT/'scripts/run_frozen_evidence_audit.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    pins={str(parent/f):base.sha256(parent/f) for f in ['metadata.json','tasks.json','images.json','full_conditions.jsonl','audit.json']}
    assert read(parent/'audit.json')['status']=='passed'
    for f,h in meta['imported_source_sha256'].items():assert base.sha256(ROOT/'clip_baseline'/f)==h
    assert base.sha256(ROOT/cfg['weights'])==cfg['weights_sha256']
    tasks=read(parent/'tasks.json');images=read(parent/'images.json');folds=[json.loads(v) for v in (parent/'full_conditions.jsonl').read_text().splitlines()]
    assert len(tasks)==8 and len(folds)==40
    for f in folds:
        for name,h in [('adapters','adapters_sha256'),('output','output_sha256')]:
            p=parent/f[name];assert base.sha256(p)==f[h];pins[str(p)]=f[h]
    for im in images.values():assert base.sha256(Path(im['path']))==im['sha256']
    checked={}
    for t in tasks:
        disk=t['disk']
        if disk not in checked:
            folder=ROOT/'datasets'/disk;_,checked[disk]=base.load_manifest(folder/'novel.json',folder/'episodes_5shot_seed0.json')
        assert checked[disk]['episodes'][t['episode_id']]==t['assignments']
    reg=dict(UTC=datetime.now(timezone.utc).isoformat(),status='registered_before_forward',config=cfg,input_hashes=pins,source_hashes={str(p):base.sha256(p) for p in sources},
        imported_source_sha256=meta['imported_source_sha256'],command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,torch=torch.__version__,CUDA_build=torch.version.cuda,query_labels_passed_to_forward=False,new_training_steps=0)
    write(run/'registration.json',reg);(run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    write(run/'state.json',dict(status='preparing',completed=0,planned=40))
    torch.set_num_threads(cfg['budget']['CPU_threads']);torch.backends.cudnn.benchmark=False;torch.set_grad_enabled(False)
    gpu_start=time.monotonic();GPU_STARTED=gpu_start
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    free,total=torch.cuda.mem_get_info();assert free>=cfg['budget']['minimum_free_GiB']*1024**3
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['torch_allocator_GiB']*1024**3/total)
    deadline=gpu_start+cfg['budget']['GPU_total_wall_seconds_all_attempts'];maximum_process=0;records=[]
    clip_state=torch.jit.load(str(ROOT/cfg['weights']),map_location='cpu').state_dict()
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    from data.datamgr import TransformLoader
    transform=TransformLoader(224).get_composed_transform(aug=False)
    write(run/'gpu_registration.json',dict(name=torch.cuda.get_device_name(),initial_free_bytes=free,total_bytes=total,CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),preprocessing=repr(transform),batch_size=10,PID=os.getpid(),new_training_steps=0))
    # Fold0 in each domain is the forward smoke; those outputs are retained.
    order=[(t,f) for fold in range(5) for t in tasks for f in folds if f['task_id']==t['task_id'] and f['fold']==fold]
    models={};initials={};tensors={};smoke_domains=set()
    for task,fold in order:
        if time.monotonic()>deadline-5:raise TimeoutError('Fixed all-attempt GPU wall budget exhausted')
        tid=task['task_id'];f=fold['fold']
        if tid not in models:
            base.set_seed(task['initialization_seed']);params=base.baseline_options(5)
            for k,v in fold['options'].items():setattr(params,k,v)
            params.aux_container={};assert not params.use_sdr and params.n_shot==5
            backbone=build_model(copy.deepcopy(clip_state));apply_lora(params,backbone)
            model=CustomCLIP(params,task['class_names'],backbone,params).cuda().train();initial=base.snapshot(model)
            names=fold['trainable_names'];assert parameter_hash(initial,names)==task['initial_adapters_sha256']
            model.requires_grad_(False)
            cpu=[]
            for key in task['image_keys']:
                im=images[key]
                with Image.open(im['path']) as image:cpu.append(transform(image.convert('RGB')))
            tensors[tid]=torch.stack(cpu)
            models[tid]=(model,params);initials[tid]=initial
            # Only one GPU model at a time; other tasks are rebuilt from identical initialization.
        model,params=models[tid];initial=initials[tid];adapter=parent/fold['adapters'];payload=torch.load(adapter,map_location='cpu',weights_only=True)
        assert set(payload['trained'])==set(fold['trainable_names']);assert parameter_hash(payload['trained'],fold['trainable_names'])==fold['trained_adapters_sha256']
        state=dict(initial);state.update(payload['trained']);base.restore(model,state)
        actual={k:model.state_dict()[k].detach().cpu() for k in fold['trainable_names']};assert parameter_hash(actual,fold['trainable_names'])==fold['trained_adapters_sha256']
        held=fold['held_support_indices'];assert len(held)==5 and not set(held)&set(fold['training_support_indices'])
        ht=tensors[tid][held].cuda();scores=base.predict(model,params,ht,cfg['budget']['evaluation_batch_size']).numpy()
        with np.load(parent/fold['output']) as saved:old=saved['J4_held_scores']
        err=float(np.abs(scores-old).max());np.testing.assert_allclose(scores,old,atol=1e-6,rtol=1e-6);np.testing.assert_array_equal(scores.argmax(1),old.argmax(1))
        smoke_domains.add(task['dataset'])
        if f>0:assert len(smoke_domains)==4
        qt=tensors[tid][25:].cuda();query=base.predict(model,params,qt,cfg['budget']['evaluation_batch_size']).numpy()
        path=run/'outputs'/(tid+f'_fold{f}.npz');np.savez_compressed(path,held_logits=scores,query_logits=query)
        rec=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],fold=f,output=str(path.relative_to(run)),output_sha256=base.sha256(path),
            parent_adapters_sha256=fold['adapters_sha256'],trained_parameters_hash=fold['trained_adapters_sha256'],held_score_max_error=err,held_scores_bitexact=bool(np.array_equal(scores,old)),query_shape=list(query.shape),new_training_steps=0)
        records.append(rec);write(run/'records.json',records)
        process=own_gpu_mib()
        if process is not None:maximum_process=max(maximum_process,process);assert process<cfg['budget']['process_GPU_GiB_cap']*1024
        assert torch.cuda.max_memory_reserved()<cfg['budget']['torch_allocator_GiB']*1024**3
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<cfg['budget']['host_memory_GiB']*1024**3
        write(run/'state.json',dict(status='running',completed=len(records),planned=40,GPU_wall_seconds=time.monotonic()-gpu_start,peak_reserved_bytes=torch.cuda.max_memory_reserved(),maximum_process_GPU_MiB=maximum_process))
        # Release the model after each fold to avoid retaining eight GPU backbones.
        del models[tid],initials[tid],tensors[tid],model,backbone,initial,state,actual,payload,ht,qt,scores,query
        torch.cuda.empty_cache()
        if len(records)%8==0:print(json.dumps(dict(completed=len(records),planned=40,smoke_domains=len(smoke_domains))),flush=True)
    assert len(records)==40;torch.cuda.synchronize()
    assert pins=={p:base.sha256(Path(p)) for p in pins}
    write(run/'state.json',dict(status='completed',completed=40,planned=40,GPU_wall_seconds=time.monotonic()-gpu_start,total_wall_seconds=time.monotonic()-started,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),maximum_process_GPU_MiB=maximum_process,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        held_score_max_error=max(r['held_score_max_error'] for r in records),all_held_scores_bitexact=all(r['held_scores_bitexact'] for r in records),new_training_steps=0,new_checkpoints=0))
    print(str(run.relative_to(ROOT)),flush=True);print(read(run/'state.json'),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        if RUN is not None:
            state=read(RUN/'state.json') if (RUN/'state.json').exists() else {};state.update(status='failed',error_type=type(e).__name__,error=str(e),
                total_wall_seconds=time.monotonic()-STARTED if STARTED is not None else None,GPU_wall_seconds=time.monotonic()-GPU_STARTED if GPU_STARTED is not None else 0);write(RUN/'state.json',state)
        raise
