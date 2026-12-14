"""Actual source joint adaptation with fixed archived teacher and risk controls."""
import argparse
import contextlib
import copy
from datetime import datetime, timezone
import gc
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import probability, unit, unit_logit
from reference_conditional_value import roles, sigmoid

CONFIG = ROOT / 'experiments/configs/source_native_receiver_state.json'


def source_paths(cfg):
    return {k: ROOT / cfg[k] for k in ['source_run', 'qwen_run', 'task_run', 'factorial_run', 'risk_run']}


def prepare():
    start = time.monotonic(); cfg = read(CONFIG); timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    paths = source_paths(cfg)
    for k, p in paths.items():
        assert read(p/'audit.json')['status'] == 'passed', k
    old = read(paths['task_run']/'tasks.json'); chosen = {}
    for t in sorted(old, key=lambda z: z['episode_id']):
        if t['split'] == 'validation': chosen.setdefault(t['focal_class'], t)
    assert set(chosen) == set(range(16))
    specs = read(paths['source_run']/'source_images.json'); spec = specs['validation']
    mapping = dict(line.split('\t', 1) for line in (ROOT/cfg['lemma_file']).read_text().splitlines())
    prompts = {s: mapping[s].split(',')[0].strip().replace('_', ' ') for s in spec['class_names']}
    assert all(prompts.values())
    index = read(spec['index']); array = np.load(spec['array_path'], mmap_mode='r')
    assert sha(spec['index']) == spec['index_sha256']; assert sha(spec['array_path']) == spec['array_sha256']
    tasks = []; images = {}
    for focal in sorted(chosen):
        t = chosen[focal]
        for mode in ['uniform', 'similar']:
            part = t[mode]; rows = part['rows']; assert len(set(rows)) == 50
            assert rows == sum(part['support'], []) + sum(part['query'], [])
            synsets = [spec['class_names'][c] for c in part['classes']]
            record = dict(task_id=t['task_id']+'__'+mode, source_task_id=t['task_id'], mode=mode,
                split='validation', episode_id=t['episode_id'], focal_class=focal, focal_local=part['focal_local'],
                rows=rows, synsets=synsets, class_names=[prompts[s] for s in synsets],
                initialization_seed=t['episode_id'], optimizer_seed=100000000+t['episode_id'],
                array_ids=[spec['array_ids'][r] for r in rows])
            for i, row in enumerate(rows):
                aid = spec['array_ids'][row]; key = str(aid); raw = array[aid]
                assert aid in index['class_indices'][synsets[(i if i < 25 else i-25)//5]]
                h = hashlib.sha256(raw.tobytes()).hexdigest()
                assert h == spec['image_sha256'][row] == index['image_sha256'][aid]
                images[key] = dict(array_id=aid, raw_sha256=h)
            tasks.append(record)
    assert len(tasks) == 32 and sha(ROOT/cfg['weights']) == cfg['weights_sha256']
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_native_receiver_state')
    run.mkdir(); (run/'source').mkdir(); (run/'outputs').mkdir(); (run/'adapters').mkdir()
    files = [Path(__file__), CONFIG, ROOT/cfg['literature'], ROOT/'scripts/compare_adaptation.py',
             ROOT/'scripts/reference_conditional_value.py', ROOT/'scripts/teacher_reference_span.py',
             ROOT/'scripts/run_kd_readout_replication.py', ROOT/'docs/EXPERIMENT_RULES.md', ROOT/cfg['lemma_file']]
    imported = ['coop_lora_trainer.py','clip/model.py','loralib/layers.py','loralib/utils.py',
                'data/datamgr.py','options/options_coop_lora.py','sdr/__init__.py','sdr/sdr_module.py']
    files += [ROOT/'clip_baseline'/p for p in imported]
    for i,p in enumerate(files): shutil.copy2(p, run/'source'/f'{i:02d}_{p.name}')
    inputs = [paths['source_run']/p for p in ['source_features.npz','source_images.json','metadata.json','audit.json']]
    inputs += [paths['qwen_run']/p for p in ['source_qwen_features.npz','metadata.json','audit.json']]
    inputs += [paths['task_run']/p for p in ['tasks.json','audit.json']]
    inputs += [paths['factorial_run']/p for p in ['scores_and_predictions.npz','audit.json','registration.json']]
    inputs += [paths['risk_run']/p for p in ['models.npz','audit.json','registration.json']]
    inputs += [Path(spec['index']),Path(spec['array_path']),ROOT/cfg['weights']]
    write(run/'tasks.json', tasks); write(run/'images.json',images)
    reg = dict(status='registered_before_new_model_outputs',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        source_hashes={str(p):sha(p) for p in files},input_hashes={str(p):sha(p) for p in inputs},
        tasks_sha256=sha(run/'tasks.json'),images_sha256=sha(run/'images.json'),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,
        original_source_spec=spec,wordnet_prompts=prompts,CPU_prepare_seconds=time.monotonic()-start,
        source_query_labels_for_fitting=False,target_outcomes_read=False,old_source_development=True)
    write(run/'registration.json',reg)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    write(run/'state.json',dict(status='registered',completed_fits=0,failures=[]))
    signal.setitimer(signal.ITIMER_REAL,0); print(str(run.relative_to(ROOT)),flush=True)


def check(run):
    reg=read(run/'registration.json')
    assert reg['tasks_sha256']==sha(run/'tasks.json') and reg['images_sha256']==sha(run/'images.json')
    for k,h in reg['source_hashes'].items(): assert sha(k)==h,k
    for k,h in reg['input_hashes'].items(): assert sha(k)==h,k
    return reg


def execute(run, smoke):
    import torch
    import compare_adaptation as base
    from PIL import Image
    from data.datamgr import TransformLoader
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    from run_support_seed_diagnostic import parameter_hash
    reg=check(run); cfg=reg['config']; stage='smoke' if smoke else 'formal'
    state=read(run/'state.json'); assert state['status']==('registered' if smoke else 'smoke_passed')
    start=time.monotonic(); seconds=cfg['budget']['GPU_smoke_seconds' if smoke else 'GPU_formal_seconds']; timer(seconds)
    state.update(status=stage+'_running'); write(run/'state.json',state)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=True
    assert torch.cuda.is_available() and os.environ.get('CUDA_VISIBLE_DEVICES')==str(cfg['budget']['GPU_physical_index'])
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free,_=torch.cuda.mem_get_info(); assert free>=cfg['budget']['minimum_free_GiB']*1024**3
    (run/f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    (run/f'{stage}_pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    write(run/f'{stage}_environment.json',dict(command=[sys.executable,*sys.argv],python=sys.version,
        torch=torch.__version__,CUDA=torch.version.cuda,gpu=torch.cuda.get_device_name(),visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
        free_memory_before=free,matmul_tf32=False,cudnn_tf32=True))
    weights=torch.jit.load(str(ROOT/cfg['weights']),map_location='cpu').state_dict()
    spec=reg['original_source_spec']; array=np.load(spec['array_path'],mmap_mode='r'); images=read(run/'images.json')
    transform=TransformLoader(224).get_composed_transform(aug=False)
    tasks=read(run/'tasks.json'); tasks=tasks[:1] if smoke else tasks
    with np.load(ROOT/cfg['source_run']/'source_features.npz') as z: frozen=z['validation_X'].copy()
    records=[]
    for task in tasks:
        begin=time.monotonic(); torch.cuda.reset_peak_memory_stats(); base.set_seed(task['initialization_seed'])
        pixels=[]; crops=[]
        for aid in task['array_ids']:
            raw=array[aid]; assert hashlib.sha256(raw.tobytes()).hexdigest()==images[str(aid)]['raw_sha256']
            x=transform(Image.fromarray(raw).convert('RGB')); pixels.append(x)
            crops.append(hashlib.sha256(x.numpy().tobytes()).hexdigest())
        pixels=torch.stack(pixels).cuda(); params=base.baseline_options(5);params.total_epoch=3 if smoke else 100
        log=run/f'{stage}_{task["task_id"]}.log'
        with log.open('x') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
            backbone=build_model(copy.deepcopy(weights));apply_lora(params,backbone)
            model=CustomCLIP(params,task['class_names'],backbone,params).cuda().train(); initial=base.snapshot(model)
            initial_logits=base.predict(model,params,pixels,10)
            if smoke:
                torch.testing.assert_close(base.predict(model,params,pixels,10),initial_logits,rtol=0,atol=0)
                with torch.inference_mode(),torch.amp.autocast(device_type='cuda',dtype=torch.float16):
                    params.aux_container={};feat=model.image_encoder(pixels[:10],params)
                    feat=torch.nn.functional.normalize(feat.float(),dim=-1).cpu().numpy()
                np.testing.assert_array_equal(feat,frozen[task['rows'][:10]])
            info=base.train_support(model,params,pixels[:25],torch.arange(5,device='cuda').repeat_interleave(5),
                                    'joint',params.total_epoch,task['optimizer_seed'])
            trained=base.snapshot(model); names=[n for n,p in model.named_parameters() if p.requires_grad]
            for n in initial:
                if base.adaptation_group(n) is None:torch.testing.assert_close(trained[n],initial[n],rtol=0,atol=0)
            changed=[n for n in names if not torch.equal(initial[n],trained[n])]
            assert 'prompt_learner.ctx' in changed
            for part in ['image_encoder','text_encoder']:assert any(part in n and 'lora_' in n for n in changed)
            adapted=base.predict(model,params,pixels,10)
            torch.testing.assert_close(base.predict(model,params,pixels,10),adapted,rtol=0,atol=0)
            if smoke:
                base.restore(model,initial);torch.testing.assert_close(base.predict(model,params,pixels,10),initial_logits,rtol=0,atol=0)
            out=run/'outputs'/f'{stage}_{task["task_id"]}.npz'
            np.savez_compressed(out,initial=initial_logits.numpy(),adapted=adapted.numpy())
            adapter=run/'adapters'/f'{stage}_{task["task_id"]}.pt'
            torch.save({n:trained[n] for n in names},adapter)
            torch.cuda.synchronize()
            info.update(task_id=task['task_id'],initialization_seed=task['initialization_seed'],optimizer_seed=task['optimizer_seed'],
                output=str(out.relative_to(run)),output_sha256=sha(out),adapters=str(adapter.relative_to(run)),adapters_sha256=sha(adapter),
                initial_adaptive_hash=parameter_hash(initial,names),trained_adaptive_hash=parameter_hash(trained,names),
                adaptive_names=names,changed_names=changed,frozen_parameters_exact=True,SDR=False,query_labels_passed=False,
                actual_options={k:v for k,v in vars(params).items() if k!='aux_container'},pixel_hashes=crops,
                runtime_seconds=time.monotonic()-begin,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),archived_feature_bitexact=smoke)
        records.append(info);write(run/f'{stage}_records.json',records)
        state.update(completed_fits=len(records),elapsed_seconds=time.monotonic()-start);write(run/'state.json',state)
        del model,backbone,initial,trained,pixels,initial_logits,adapted
        gc.collect();torch.cuda.empty_cache()
        print(dict(stage=stage,completed=len(records),planned=len(tasks),task=task['task_id']),flush=True)
    check(run);signal.setitimer(signal.ITIMER_REAL,0)
    state.update(status='smoke_passed' if smoke else 'formal_complete',no_active_GPU_job=True,
                 **{stage+'_seconds':time.monotonic()-start})
    write(run/'state.json',state); print(dict(status=state['status'],seconds=state[stage+'_seconds']),flush=True)


def predictions(run):
    reg=check(run);cfg=reg['config'];assert read(run/'state.json')['status']=='formal_complete'
    timer(cfg['budget']['CPU_analysis_seconds']);start=time.monotonic(); paths=source_paths(cfg)
    records=read(run/'formal_records.json');assert len(records)==32
    with np.load(paths['factorial_run']/'scores_and_predictions.npz') as z: old={k:z[k] for k in z.files}
    with np.load(paths['risk_run']/'models.npz') as z: models={k:z[k] for k in z.files}
    bank={};rows=[]
    for task, record in zip(read(run/'tasks.json'),records):
        key=task['task_id'];assert record['task_id']==key and sha(run/record['output'])==record['output_sha256']
        t=old[key+'__T4'];tp=probability(t).mean(0);j=np.arange(25)
        support_hit=t[j%5,j].argmax(-1)==j//5;skill=support_hit.reshape(5,5).sum(1);g=support_hit.mean()
        with np.load(run/record['output']) as z: scores={'initial':z['initial'].copy(),'joint':z['adapted'].copy()}
        scores['ridge']=old[key+'__fullR'];bank[key+'__teacher']=tp
        for receiver,logits in scores.items():
            x,a,b=roles(logits,tp);x=np.column_stack([x,np.full(50,g),np.log((skill[b]+.5)/(5-skill[a]+.5))])
            bank[key+'__'+receiver+'__logits']=logits;bank[key+'__'+receiver+'__A']=a;bank[key+'__'+receiver+'__B']=b
            for name in ['C_class','X_class']:
                cols=models[name+'__columns'];z=np.column_stack([np.ones(50),(x[:,cols]-models['mean'][cols])/models['std'][cols]])
                r=sigmoid(z@models[name+'__beta0']);c=sigmoid(z@models[name+'__beta1'])
                pred=np.column_stack([1-r,r*c,r*(1-c)])
                gain=r*c-(1-r);decision=np.where((gain>0)&(a!=b),b,a)
                bank[key+'__'+receiver+'__'+name+'__risk']=pred;bank[key+'__'+receiver+'__'+name+'__decision']=decision
            rows.append(dict(task_id=key,receiver=receiver,focal_class=task['focal_class'],mode=task['mode'],
                teacher_OOF_correct=int(support_hit.sum()),source_task_id=task['source_task_id']))
    np.savez_compressed(run/'predictions.npz',**bank);write(run/'prediction_rows.json',rows)
    write(run/'predictions_frozen_before_source_query_recount.json',dict(status='frozen',UTC=datetime.now(timezone.utc).isoformat(),
        predictions_sha256=sha(run/'predictions.npz'),rows_sha256=sha(run/'prediction_rows.json'),risk_model_sha256=sha(paths['risk_run']/'models.npz'),
        source_query_labels_for_fitting=False,target_query_outcomes_read=False,new_risk_fits=0,CPU_seconds=time.monotonic()-start))
    signal.setitimer(signal.ITIMER_REAL,0);print('predictions frozen',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','smoke','formal','predictions']);parser.add_argument('--run');args=parser.parse_args()
    if args.stage=='prepare':prepare();return
    run=ROOT/args.run
    try:
        if args.stage in ['smoke','formal']:execute(run,args.stage=='smoke')
        else:predictions(run)
    except BaseException as error:
        p=run/'state.json';state=read(p);state['status']=args.stage+'_failed'
        state.setdefault('failures',[]).append(dict(stage=args.stage,type=type(error).__name__,message=str(error),UTC=datetime.now(timezone.utc).isoformat()))
        write(p,state);raise


if __name__=='__main__':main()
